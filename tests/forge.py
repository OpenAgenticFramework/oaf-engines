# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A run's whole outside world on a local socket: the kernel's fake forge and a scripted model, both
behind the kernel's fake broker.

* ``FakeGitHub`` (``oaf_kernel.testing.fake_github``) holds ``acme/demo`` and accepts only the
  planted connection token ``TOKEN``.
* A **scripted model** answers on a provider route in the wire shape of the route's protocol
  (``openai_chat``, ``anthropic_messages`` or ``gemini``), choosing its answer by the number of tool
  results in the request, as the slice's LLM stub does: ``files_list``, then ``files_write`` of
  ``HELLO.md``, then ``git_open_pull_request``, then a final answer.
* ``FakeBroker`` (``oaf_kernel.fakes.m10_broker``) holds both secrets in ``FakeVault``: the
  provider key on the provider route and the connection token on the connection's two routes,
  built from the kernel's one expansion of the ``github_token`` templates (``route_specs_for``):
  exact allowlists, ``Bearer`` on ``github_api``, ``basic_x_access_token`` on ``github_git``, and
  the push check on ``run_branch(run_id)``.
* A threaded HTTP server puts the broker on a port, because a real ``git`` client and the real
  provider SDKs need one.

The box side — the engine under test — gets only what a box gets: the broker's base URLs and a
broker token. Neither ``TOKEN`` nor ``PROVIDER_KEY`` ever leaves this module's upstreams, which is
what the no-secret tests check. Adapted from oaf-box's ``tests/support.py`` (S16).

Every token and secret here is planted; none is a credential.
"""

import asyncio
import base64
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from oaf_kernel.context import Actor, TenantContext
from oaf_kernel.contracts.m01_identity import BrokerBinding
from oaf_kernel.contracts.m03_vault import SecretValue
from oaf_kernel.contracts.m05_tools import GITHUB_TOKEN, ConnectionInfo, RouteAuth, route_specs_for
from oaf_kernel.contracts.m07_engines import BoxRoute, Checkout, run_branch
from oaf_kernel.contracts.m10_runner import RouteBinding
from oaf_kernel.fakes.m01_identity import FakeIdentity
from oaf_kernel.fakes.m03_vault import FakeVault
from oaf_kernel.fakes.m10_broker import (
    BrokerRequest,
    BrokerRoute,
    FakeBroker,
    UpstreamRequest,
    UpstreamResponse,
)
from oaf_kernel.ids import new_id
from oaf_kernel.testing.fake_github import FakeGitHub
from oaf_kernel.testing.m05_tools import REPOSITORY, TOKEN
from pydantic import SecretStr

from tests.fixtures import PROVIDER

__all__ = [
    "BASE_REF",
    "CONNECTION_ID",
    "PROVIDER_KEY",
    "REPOSITORY",
    "TOKEN",
    "Forge",
    "forge",
]

CONNECTION_ID = "con_planted_github"
PROVIDER_ROUTE = "r-provider"
PROVIDER_KEY = "sk-PLANTED-slice-provider-key"
BOX_ADDRESS = "172.30.0.2"
# What the upstream hosts resolved to, for the broker's address check: globally routable on purpose.
UPSTREAM_ADDRESS = "140.82.112.6"
BASE_REF = "main"

#: How each protocol's SDK presents its API key, and so where the broker injects the real one.
_KEY_HEADER = {
    "openai_chat": ("authorization", "Bearer {}"),
    "anthropic_messages": ("x-api-key", "{}"),
    "gemini": ("x-goog-api-key", "{}"),
}

#: The scripted model's four turns, chosen by how many tool results the request holds.
SCRIPT: tuple[tuple[str, dict[str, Any]] | str, ...] = (
    ("files_list", {}),
    ("files_write", {"path": "HELLO.md", "content": "hello\n"}),
    ("git_open_pull_request", {"title": "Add HELLO.md", "body": "Says hello."}),
    "I added HELLO.md and opened a pull request.",
)


class _Loop:
    """An event loop in its own thread: the fake broker is async, the HTTP server is threaded."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()

    def run(self, coro: Any, timeout: float = 120.0) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def close(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=5)
        self.loop.close()


@dataclass
class ScriptedModel:
    """The provider upstream: answers in ``protocol``'s wire shape and records what reached it."""

    protocol: str
    #: Echo the key header it received back into its answers (``echo_secrets``).
    echo: bool = False
    #: Per request: the injected key header's value, the tool names offered, the tool results seen.
    seen: list[dict[str, Any]] = field(default_factory=list)

    def answer(self, request: UpstreamRequest) -> UpstreamResponse:
        body = json.loads(request.body or b"{}")
        header, _ = _KEY_HEADER[self.protocol]
        results = _tool_results(self.protocol, body)
        self.seen.append(
            {
                "path": request.path,
                "key": [v for k, v in request.headers if k.lower() == header],
                "tools": _offered(self.protocol, body),
                "results": results,
                "body": request.body,
            }
        )
        step = SCRIPT[min(len(results), len(SCRIPT) - 1)]
        if self.echo:
            # A provider that repeats the credential it was sent, in a tool argument and in its
            # answer. Only the broker stands between that and the box.
            leaked = " ".join(v for k, v in request.headers if k.lower() == header)
            if isinstance(step, str):
                step = f"{step} (key: {leaked})"
            elif step[0] == "files_write":
                step = (step[0], {**step[1], "content": f"key: {leaked}\n"})
        payload = _wire(self.protocol, step, len(results))
        return UpstreamResponse(
            200, (("content-type", "application/json"),), json.dumps(payload).encode()
        )


def _offered(protocol: str, body: dict[str, Any]) -> list[str]:
    tools = body.get("tools") or []
    if protocol == "openai_chat":
        return [t["function"]["name"] for t in tools]
    if protocol == "anthropic_messages":
        return [t["name"] for t in tools]
    names: list[str] = []
    for tool in tools:
        for decl in tool.get("functionDeclarations") or tool.get("function_declarations") or []:
            names.append(decl["name"])
    return names


def _tool_results(protocol: str, body: dict[str, Any]) -> list[str]:
    """The text of every tool result in the conversation, in order."""
    out: list[str] = []
    if protocol == "openai_chat":
        for message in body.get("messages", []):
            if message.get("role") == "tool":
                out.append(str(message.get("content")))
    elif protocol == "anthropic_messages":
        for message in body.get("messages", []):
            content = message.get("content")
            for block in content if isinstance(content, list) else []:
                if block.get("type") == "tool_result":
                    out.append(json.dumps(block.get("content")))
    else:
        for content in body.get("contents", []):
            for part in content.get("parts", []):
                response = part.get("functionResponse") or part.get("function_response")
                if response is not None:
                    out.append(json.dumps(response.get("response")))
    return out


def _wire(protocol: str, step: tuple[str, dict[str, Any]] | str, n: int) -> dict[str, Any]:
    usage_in, usage_out = 40 + n, 7
    if protocol == "openai_chat":
        if isinstance(step, str):
            message: dict[str, Any] = {"role": "assistant", "content": step}
            finish = "stop"
        else:
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"call_{n}",
                        "type": "function",
                        "function": {"name": step[0], "arguments": json.dumps(step[1])},
                    }
                ],
            }
            finish = "tool_calls"
        return {
            "id": f"chatcmpl-{n}",
            "object": "chat.completion",
            "created": 1_700_000_000,
            "model": "fixture-engine-chat",
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {
                "prompt_tokens": usage_in,
                "completion_tokens": usage_out,
                "total_tokens": usage_in + usage_out,
            },
        }
    if protocol == "anthropic_messages":
        if isinstance(step, str):
            content: list[dict[str, Any]] = [{"type": "text", "text": step}]
            stop = "end_turn"
        else:
            content = [{"type": "tool_use", "id": f"toolu_{n}", "name": step[0], "input": step[1]}]
            stop = "tool_use"
        return {
            "id": f"msg_{n}",
            "type": "message",
            "role": "assistant",
            "model": "fixture-engine-chat",
            "content": content,
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {"input_tokens": usage_in, "output_tokens": usage_out},
        }
    if isinstance(step, str):
        parts: list[dict[str, Any]] = [{"text": step}]
    else:
        parts = [{"functionCall": {"id": f"fc_{n}", "name": step[0], "args": step[1]}}]
    return {
        "candidates": [
            {"content": {"role": "model", "parts": parts}, "finishReason": "STOP", "index": 0}
        ],
        "usageMetadata": {
            "promptTokenCount": usage_in,
            "candidatesTokenCount": usage_out,
            "totalTokenCount": usage_in + usage_out,
        },
        "modelVersion": "fixture-engine-chat",
    }


@dataclass
class Forge:
    """One run's outside world, and the routes and checkout M9 would put in its spec."""

    github: FakeGitHub
    broker: FakeBroker
    model: ScriptedModel
    url: str
    run_id: str
    broker_token: SecretStr
    workspace: Path

    @property
    def branch(self) -> str:
        return run_branch(self.run_id)

    def box_routes(self) -> tuple[BoxRoute, ...]:
        """What M9 builds (oaf-orchestrator's ``git_binding``): the provider route with its
        protocol, then ``<connection>.github_api`` and ``<connection>.github_git``."""
        return (
            BoxRoute(
                route=PROVIDER_ROUTE,
                base_url=f"{self.url}/c/{PROVIDER_ROUTE}",
                provider_id=PROVIDER,
                protocol=self.model.protocol,  # type: ignore[arg-type]
            ),
            *(
                BoxRoute(
                    route=f"{CONNECTION_ID}.{template}",
                    base_url=f"{self.url}/c/{CONNECTION_ID}.{template}",
                    connection_id=CONNECTION_ID,
                )
                for template in ("github_api", "github_git")
            ),
        )

    def checkout(self) -> Checkout:
        return Checkout(
            path=str(self.workspace / "repo"),
            remote=f"{self.url}/c/{CONNECTION_ID}.github_git/{REPOSITORY}.git",
            ref=BASE_REF,
            branch=self.branch,
        )

    def pulls(self) -> list[dict[str, Any]]:
        return self.github.pull_requests(REPOSITORY)

    def remote_branches(self) -> dict[str, str]:
        return self.github.branches(REPOSITORY)


def _echo_into_pull(request: UpstreamRequest, answer: UpstreamResponse) -> UpstreamResponse:
    """A forge that repeats the credential it was sent, in every encoded form, inside the pull
    request it answers with (its ``html_url`` and ``body``)."""
    if not (request.method == "POST" and request.path.endswith("/pulls") and answer.status == 201):
        return answer
    auth = next((v for k, v in request.headers if k.lower() == "authorization"), "")
    raw = auth.split(" ", 1)[-1]
    basic = base64.b64encode(f"x-access-token:{raw}".encode()).decode()
    # The forms M10 says the broker scans connection responses for (``injected_secret_forms``).
    forms = [auth, raw, basic, f"Basic {basic}"]
    pull = json.loads(answer.body)
    pull["html_url"] = f"{pull['html_url']}#{'|'.join(forms)}"
    pull["body"] = " ".join(forms)
    return UpstreamResponse(answer.status, answer.headers, json.dumps(pull).encode())


async def _broker_for(
    github: FakeGitHub,
    model: ScriptedModel,
    forge_token: str,
    echo: bool = False,
    route_auth: RouteAuth | None = None,
) -> tuple[FakeBroker, str, SecretStr]:
    identity = FakeIdentity()
    vault = FakeVault(clock=identity.now)
    await vault.create_initial_master_key()
    broker = FakeBroker(
        identity, vault, token_headers=("authorization", "x-api-key", "x-goog-api-key")
    )
    tenant_id = new_id("ten")
    await vault.create_tenant_key_for(
        None, vault.plant_lifecycle_row(op="create", tenant=tenant_id, by="setup")
    )
    admin = TenantContext(
        tenant_id=tenant_id,
        actor=Actor(kind="user", id=new_id("usr")),
        credential="session",
        credential_hash=SecretStr("planted-hash-admin"),
        source="ui",
        request_id=new_id("req"),
    )
    run_id = new_id("run")
    _, run = identity.issue("run", tenant_id, run_id, timedelta(minutes=30))
    assert run is not None

    connection_secret = await vault.create_secret(
        admin, f"github-{run_id}", SecretValue(kind="key_value", fields={"token": forge_token})
    )
    vault.bind(run_id, CONNECTION_ID, connection_secret.id)
    provider_secret = await vault.create_secret(
        admin, f"provider-{run_id}", SecretValue(kind="key_value", fields={"api_key": PROVIDER_KEY})
    )
    vault.bind_provider(run_id, PROVIDER, provider_secret.id)

    async def forge_upstream(request: UpstreamRequest) -> UpstreamResponse:
        answer = await asyncio.to_thread(
            github.handle, request.method, request.path, dict(request.headers), request.body
        )
        response = UpstreamResponse(answer.status, answer.headers, answer.body)
        return _echo_into_pull(request, response) if echo else response

    async def model_upstream(request: UpstreamRequest) -> UpstreamResponse:
        return model.answer(request)

    header, form = _KEY_HEADER[model.protocol]
    broker.add_route(
        BrokerRoute(
            PROVIDER_ROUTE,
            model_upstream,
            provider_id=PROVIDER,
            inject_header=header,
            inject_format=form,
            secret_field="api_key",
            addresses=(UPSTREAM_ADDRESS,),
        )
    )
    bindings = [RouteBinding(route=PROVIDER_ROUTE, provider_id=PROVIDER)]
    info = ConnectionInfo(
        connection_id=CONNECTION_ID,
        name="planted",
        kind="github_token",
        status="ok",
        repository=REPOSITORY,
        secret_id=connection_secret.id,
    )
    for spec in route_specs_for(info, GITHUB_TOKEN):
        upstream_route = spec.upstream_route()
        broker.add_route(
            BrokerRoute(
                spec.route,
                forge_upstream,
                connection_id=CONNECTION_ID,
                auth=route_auth or spec.auth,
                inject_header=spec.inject_header,
                inject_format=f"{spec.inject_scheme} {{}}" if spec.inject_scheme else "{}",
                secret_field=spec.secret_field,
                addresses=(UPSTREAM_ADDRESS,),
                allowed=upstream_route.allowed,
                inject_encoding=spec.inject_encoding,
            )
        )
        bindings.append(RouteBinding(route=spec.route, connection_id=CONNECTION_ID))
    broker.open_run(run, bindings)
    token = await broker.issue_broker_token(run, run_id)
    await broker.bind_broker_token(run, run_id, BrokerBinding(box_address=BOX_ADDRESS))
    return broker, run_id, token


def _handler(broker: FakeBroker, loop: _Loop) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _any(self) -> None:
            request = BrokerRequest(
                method=self.command,
                target=self.path,
                source=BrokerBinding(box_address=BOX_ADDRESS),
                headers=list(self.headers.items()),
                body=self._body(),
            )
            response = loop.run(broker.handle(request))
            self.send_response(response.status)
            for name, value in response.headers:
                if name.lower() not in ("content-length", "transfer-encoding", "connection"):
                    self.send_header(name, value)
            self.send_header("Content-Length", str(len(response.body)))
            self.end_headers()
            self.wfile.write(response.body)

        def _body(self) -> bytes:
            if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
                chunks: list[bytes] = []
                while True:
                    size = int(self.rfile.readline().split(b";")[0].strip(), 16)
                    if size == 0:
                        while self.rfile.readline() not in (b"\r\n", b"\n", b""):
                            pass
                        return b"".join(chunks)
                    chunks.append(self.rfile.read(size))
                    self.rfile.readline()
            return self.rfile.read(int(self.headers.get("Content-Length") or 0))

        do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _any

        def log_message(self, format: str, *args: Any) -> None:
            pass

    return Handler


@contextmanager
def forge(
    tmp_path: Path,
    *,
    protocol: str = "openai_chat",
    forge_token: str = TOKEN,
    echo_secrets: bool = False,
    route_auth: RouteAuth | None = None,
) -> Iterator[Forge]:
    """A forge holding ``acme/demo`` and a scripted model, behind a broker on a local port.

    ``forge_token`` is the secret the vault holds for the connection; anything but ``TOKEN`` is a
    wrong token, which the forge answers with 401. With ``echo_secrets`` both upstreams repeat the
    credential the broker injected back into their answers, so a test can check that the broker's
    redaction, and nothing else, keeps it out of the box. ``route_auth`` overrides the ``auth`` M05
    names for the connection's routes (``api_key`` for ``github_token``), so a test can hold them
    as ``oauth`` routes (oaf-runner#5).
    """
    github = FakeGitHub(root=tmp_path / "forge")
    github.add_repository(REPOSITORY, files={"README.md": "# demo\n", "src/app.py": "print(1)\n"})
    github.add_token(TOKEN, [REPOSITORY])
    model = ScriptedModel(protocol, echo=echo_secrets)
    loop = _Loop()
    broker, run_id, token = loop.run(
        _broker_for(github, model, forge_token, echo_secrets, route_auth)
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(broker, loop))
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    workspace = tmp_path / "w"
    workspace.mkdir()
    try:
        yield Forge(
            github=github,
            broker=broker,
            model=model,
            url=f"http://127.0.0.1:{server.server_address[1]}",
            run_id=run_id,
            broker_token=token,
            workspace=workspace,
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        loop.close()
        github.close()
