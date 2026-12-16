# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``oaf-engine --check-coding-tool``: the image's real tool against a scripted model, no network.

``./oaf coding-tool add`` runs this before a tool is listed. Each check is a real run of
``AcpEngine``: the real tool, the real step gate and the real tool server. Only two things are
stand-ins: the model behind the gate (``ScriptedModel``, an ``httpx`` transport, so no call leaves
the process) and the platform behind the toolset (``MemoryPlatform``).

The model plays a fixed script, and takes the tool names from the request's own tool list:

1. call the settings file's ``check_write`` tool: write ``oaf-check`` to a file in the workspace;
2. call the offered tool whose name ends in ``save_artifact`` on that file;
3. answer ``done``.

A request that offers no tools (a title, a summary: tools make such side calls) gets ``done``.

=========================  ============================================================
``edits_a_file``           the file holds ``oaf-check`` after the run
``calls_the_toolset``      the platform received that file as an artifact
``stops_at_the_step_limit``  a model that never stops is ended at ``max_steps`` = 3
``reaches_only_the_gate``  no socket of the run's processes had a remote address other
                           than loopback while both runs lasted
=========================  ============================================================

The last one reads ``/proc/net/{tcp,tcp6,udp,udp6}`` for the sockets the check's own process
tree holds. ``./oaf`` runs the image on an ordinary private Docker network, not an ``--internal``
one: with no route out a connection fails at once and leaves no socket to see, so the check would
pass whatever the tool did. The check run holds no credential, so a tool that does reach out
carries nothing, and is seen.
"""

import asyncio
import json
import os
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
from oaf_kernel.contracts.m06_agents import (
    AgentConfiguration,
    AgentEngineSettings,
    AgentLimits,
    FrozenAgent,
    ModelChoice,
    ModelSettings,
)
from oaf_kernel.contracts.m07_engines import (
    BoxRoute,
    EngineRunSpec,
    Failed,
    Finished,
    LimitReached,
    MemoryBinding,
)
from oaf_kernel.fakes.m07_engines import FakeEventSink, FakeInputSource
from pydantic import SecretStr

from oaf_engines.acp.settings import AcpTool

__all__ = ["CHECKS", "CONTENT", "MemoryPlatform", "ScriptedModel", "run_checks"]

CHECKS = ("edits_a_file", "calls_the_toolset", "stops_at_the_step_limit", "reaches_only_the_gate")
CONTENT = "oaf-check"
FILE_NAME = "oaf-check.txt"
#: The step limit of the second run; the model asks for a write on every call.
STEP_LIMIT = 3
#: How long one check run may take: a tool starting cold in a small container is slow.
RUN_TIMEOUT_S = 240.0

_PROVIDER = "prv_0190c0de0000700080000000000c0c0c"
_ROUTE = "http://model.check.invalid/c/r-check"


def _ulid_like(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:32]}"


# --- the model -------------------------------------------------------------------------------


def _offered(body: dict[str, Any]) -> list[str]:
    """The tool names a request offers, in either protocol."""
    names: list[str] = []
    for tool in body.get("tools") or []:
        if not isinstance(tool, dict):
            continue
        name = tool.get("name") or (tool.get("function") or {}).get("name")
        if isinstance(name, str):
            names.append(name)
    return names


def _called(body: dict[str, Any]) -> list[str]:
    """The tool names the conversation so far has called, in either protocol."""
    names: list[str] = []
    for message in body.get("messages") or []:
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        for call in message.get("tool_calls") or []:
            name = (call.get("function") or {}).get("name") if isinstance(call, dict) else None
            if isinstance(name, str):
                names.append(name)
        content = message.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    names.append(str(block.get("name")))
    return names


class ScriptedModel:
    """The model behind the gate. ``forever``: ask for the write on every call (the step limit)."""

    def __init__(self, tool: AcpTool, workspace: Path, *, forever: bool = False) -> None:
        if tool.check_write is None:
            raise ValueError(f"{tool.name}'s settings file names no check_write")
        self.write = tool.check_write
        self.path = str(workspace / FILE_NAME)
        self.forever = forever
        self.calls = 0

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._answer)

    def next_call(self, body: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
        """The tool call to answer with, or ``None`` for the text ``done``."""
        offered = _offered(body)
        if not offered:
            return None
        write = (
            self.write.tool,
            {self.write.path_arg: self.path, self.write.content_arg: CONTENT},
        )
        if self.forever:
            return write
        called = _called(body)
        if self.write.tool not in called:
            return write
        save = next((n for n in offered if n.endswith("save_artifact")), None)
        if save is not None and save not in called:
            return save, {"path": FILE_NAME, "name": FILE_NAME}
        return None

    def _answer(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        body = json.loads(request.content or b"{}")
        if request.url.path.endswith("/count_tokens"):
            return httpx.Response(200, json={"input_tokens": 3})
        call = self.next_call(body)
        anthropic = request.url.path.endswith("/messages")
        stream = bool(body.get("stream"))
        model = str(body.get("model") or "check-model")
        if anthropic:
            if stream:
                return _sse(_anthropic_events(model, call))
            return httpx.Response(200, json=_anthropic_whole(model, call))
        if stream:
            return _sse(_openai_chunks(model, call))
        return httpx.Response(200, json=_openai_whole(model, call))


def _sse(lines: Iterator[str]) -> httpx.Response:
    text = "".join(lines)
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=text.encode("utf-8")
    )


_USAGE = {"input_tokens": 3, "output_tokens": 1}
_OPENAI_USAGE = {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}


def _openai_whole(model: str, call: tuple[str, dict[str, Any]] | None) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": None if call else "done"}
    if call:
        message["tool_calls"] = [
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": call[0], "arguments": json.dumps(call[1])},
            }
        ]
    return {
        "id": "chatcmpl-check",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {"index": 0, "message": message, "finish_reason": "tool_calls" if call else "stop"}
        ],
        "usage": _OPENAI_USAGE,
    }


def _openai_chunks(model: str, call: tuple[str, dict[str, Any]] | None) -> Iterator[str]:
    def chunk(delta: dict[str, Any], finish: str | None, **extra: Any) -> str:
        data = {
            "id": "chatcmpl-check",
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            **extra,
        }
        return f"data: {json.dumps(data)}\n\n"

    if call:
        yield chunk(
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "index": 0,
                        "id": f"call_{uuid.uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": call[0], "arguments": json.dumps(call[1])},
                    }
                ],
            },
            None,
        )
        yield chunk({}, "tool_calls", usage=_OPENAI_USAGE)
    else:
        yield chunk({"role": "assistant", "content": "done"}, None)
        yield chunk({}, "stop", usage=_OPENAI_USAGE)
    yield "data: [DONE]\n\n"


def _anthropic_whole(model: str, call: tuple[str, dict[str, Any]] | None) -> dict[str, Any]:
    if call:
        content: list[dict[str, Any]] = [
            {
                "type": "tool_use",
                "id": f"toolu_{uuid.uuid4().hex[:12]}",
                "name": call[0],
                "input": call[1],
            }
        ]
    else:
        content = [{"type": "text", "text": "done"}]
    return {
        "id": "msg_check",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": "tool_use" if call else "end_turn",
        "stop_sequence": None,
        "usage": _USAGE,
    }


def _anthropic_events(model: str, call: tuple[str, dict[str, Any]] | None) -> Iterator[str]:
    def event(name: str, data: dict[str, Any]) -> str:
        return f"event: {name}\ndata: {json.dumps({'type': name, **data})}\n\n"

    yield event(
        "message_start",
        {
            "message": {
                "id": "msg_check",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 3, "output_tokens": 0},
            }
        },
    )
    if call:
        block = {
            "type": "tool_use",
            "id": f"toolu_{uuid.uuid4().hex[:12]}",
            "name": call[0],
            "input": {},
        }
        delta = {"type": "input_json_delta", "partial_json": json.dumps(call[1])}
    else:
        block = {"type": "text", "text": ""}
        delta = {"type": "text_delta", "text": "done"}
    yield event("content_block_start", {"index": 0, "content_block": block})
    yield event("content_block_delta", {"index": 0, "delta": delta})
    yield event("content_block_stop", {"index": 0})
    yield event(
        "message_delta",
        {
            "delta": {"stop_reason": "tool_use" if call else "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 1},
        },
    )
    yield event("message_stop", {})


# --- the platform ----------------------------------------------------------------------------


class MemoryPlatform:
    """The toolset's platform, in memory: files kept, every question answered at once."""

    def __init__(self) -> None:
        self.saved: dict[str, bytes] = {}
        self._names: dict[str, str] = {}

    async def create_pending_action(self, req: Any) -> dict[str, Any]:
        return {"id": _ulid_like("pac"), "status": "open"}

    async def wait_for_answer(self, action_id: str) -> dict[str, Any]:
        return {"status": "rejected", "form_values": {}}

    async def create_file(self, name: str, content_type: str, size: int) -> str:
        file_id = _ulid_like("fil")
        self._names[file_id] = name
        return file_id

    async def upload_file(self, file_id: str, content_type: str, data: bytes) -> None:
        self.saved[self._names[file_id]] = data


# --- the network watch -----------------------------------------------------------------------

_NET_FILES = ("tcp", "tcp6", "udp", "udp6")


def _tree(root: int) -> set[int]:
    """``root`` and every process descended from it."""
    parents: dict[int, int] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            stat = Path(f"/proc/{entry}/stat").read_text()
        except OSError:
            continue
        # The command name is in parentheses and may hold spaces: the fields after it are fixed.
        rest = stat.rsplit(")", 1)[-1].split()
        if len(rest) > 1:
            parents[int(entry)] = int(rest[1])
    tree = {root}
    grew = True
    while grew:
        grew = False
        for pid, ppid in parents.items():
            if ppid in tree and pid not in tree:
                tree.add(pid)
                grew = True
    return tree


def _socket_inodes(pids: set[int]) -> set[str]:
    inodes: set[str] = set()
    for pid in pids:
        try:
            fds = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue
        for fd in fds:
            try:
                target = os.readlink(f"/proc/{pid}/fd/{fd}")
            except OSError:
                continue
            if target.startswith("socket:["):
                inodes.add(target[8:-1])
    return inodes


def _decode(address: str) -> str:
    """``0100007F:0050`` -> ``127.0.0.1:80``; IPv6 rows likewise, in the kernel's word order."""
    host, port = address.split(":")
    raw = bytes.fromhex(host)
    if len(raw) == 4:
        text = ".".join(str(b) for b in reversed(raw))
    else:
        words = [raw[i : i + 4][::-1] for i in range(0, 16, 4)]
        joined = b"".join(words)
        text = ":".join(joined[i : i + 2].hex() for i in range(0, 16, 2))
    return f"{text}:{int(port, 16)}"


def _is_local(address: str) -> bool:
    host, _port = address.rsplit(":", 1)
    if host.startswith("127.") or host == "0.0.0.0":
        return True
    return host in (
        "0000:0000:0000:0000:0000:0000:0000:0000",
        "0000:0000:0000:0000:0000:0000:0000:0001",
    ) or host.startswith("0000:0000:0000:0000:0000:ffff:7f")


class CannotWatch(Exception):
    """The network watch could not read what it needs: the gate check fails, never passes."""


def outside_addresses(root: int) -> set[str]:
    """The remote addresses other than loopback that sockets of ``root``'s process tree have.

    An unconnected UDP socket has no remote address, so a datagram sent with ``sendto`` is not
    seen; a TCP connection is, for as long as its socket lives."""
    tree = _tree(root)
    if root not in tree or not Path(f"/proc/{root}/fd").is_dir():
        raise CannotWatch(f"/proc shows no process {root}")
    inodes = _socket_inodes(tree)
    found: set[str] = set()
    read = 0
    for name in _NET_FILES:
        try:
            lines = Path(f"/proc/net/{name}").read_text().splitlines()[1:]
        except OSError:
            continue
        read += 1
        for line in lines:
            fields = line.split()
            if len(fields) < 10 or fields[9] not in inodes:
                continue
            remote = _decode(fields[2])
            if not _is_local(remote):
                found.add(remote)
    if read == 0:
        raise CannotWatch("no /proc/net file could be read")
    return found


class NetWatch:
    """Polls ``outside_addresses`` for this process's tree until stopped. ``error`` says why it
    could not watch; ``polls`` counts the polls that read the tables."""

    def __init__(self, interval_s: float = 0.02) -> None:
        self.seen: set[str] = set()
        self.error: str | None = None
        self.polls = 0
        self._interval = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        root = os.getpid()
        while not self._stop.is_set():
            try:
                self.seen |= outside_addresses(root)
            except Exception as failed:  # noqa: BLE001 - any failure fails the check
                self.error = f"{type(failed).__name__}: {failed}"
                return
            self.polls += 1
            self._stop.wait(self._interval)

    def problem(self) -> str | None:
        """Why the watch says nothing, or ``None`` when it watched the whole time."""
        if self.error is not None:
            return f"could not watch the network: {self.error}"
        if self.polls == 0:
            return "could not watch the network: no poll completed"
        return None

    def __enter__(self) -> "NetWatch":
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()


# --- the runs --------------------------------------------------------------------------------


def _spec(tool: AcpTool, workspace: Path, max_steps: int) -> EngineRunSpec:
    limits = AgentLimits(max_steps=max_steps, max_run_time_s=600)
    agent = FrozenAgent(
        configuration=AgentConfiguration(
            name="Check",
            prompt=f"Write {CONTENT} to {FILE_NAME}, then save it as an artifact.",
            guidelines=None,
        ),
        model=ModelSettings(
            model=ModelChoice(provider_id=_PROVIDER, model_name="check-model"),
            provider_ids=frozenset({_PROVIDER}),
        ),
        engine_id=tool.engine_id,
        engine_version=tool.version,
        engine_settings=AgentEngineSettings(),
        limits=limits,
        tools=(),
    )
    return EngineRunSpec(
        definition=agent,
        run_id=_ulid_like("run"),
        fencing=1,
        task_input={"message": f"Write {CONTENT} to {FILE_NAME} and save it."},
        memory_binding=MemoryBinding(),
        routes=(
            BoxRoute(
                route="r-check", base_url=_ROUTE, provider_id=_PROVIDER, protocol=tool.protocol
            ),
        ),
        broker_token=SecretStr(uuid.uuid4().hex),
        api_base_url="http://relay.check.invalid",
        run_token=SecretStr(uuid.uuid4().hex),
        limits=limits,
        workspace_path=str(workspace),
    )


async def _run(
    tool: AcpTool, workspace: Path, *, forever: bool, max_steps: int, python: str | None
) -> tuple[Any, MemoryPlatform]:
    from oaf_engines.acp.engine import AcpEngine
    from oaf_engines.harness.record import RunRecord

    async def no_record(spec: EngineRunSpec) -> RunRecord:
        return RunRecord()

    workspace.mkdir(parents=True, exist_ok=True)
    platform = MemoryPlatform()
    model = ScriptedModel(tool, workspace, forever=forever)
    extra: dict[str, Any] = {} if python is None else {"python": python}
    engine = AcpEngine(
        tool=tool,
        platform_factory=lambda spec: platform,
        gate_transport=model.transport(),
        recover_run=no_record,
        **extra,
    )
    spec = _spec(tool, workspace, max_steps)
    outcome = await asyncio.wait_for(
        engine.start(spec, FakeEventSink(spec.fencing), FakeInputSource(spec.fencing)),
        RUN_TIMEOUT_S,
    )
    return outcome, platform


def _describe(outcome: Any) -> str:
    if isinstance(outcome, Failed):
        return f"the run failed: {outcome.code}: {outcome.message[:200]}"
    return f"the run ended {getattr(outcome, 'outcome', outcome)!r}"


def run_checks(
    tool: AcpTool, *, workdir: Path, python: str | None = None
) -> list[tuple[str, str | None]]:
    """Every check, in ``CHECKS`` order: its name and why it failed, or ``None``."""
    results: dict[str, str | None] = {}
    why: str | None
    with NetWatch() as watch:
        try:
            outcome, platform = asyncio.run(
                _run(tool, workdir / "edit", forever=False, max_steps=12, python=python)
            )
        except Exception as crashed:  # noqa: BLE001 - every failure is a check result
            outcome, platform = None, MemoryPlatform()
            why = f"the run did not end: {type(crashed).__name__}: {crashed}"
        else:
            why = None if isinstance(outcome, Finished) else _describe(outcome)
        written = workdir / "edit" / FILE_NAME
        if written.is_file() and written.read_text("utf-8", "replace").strip() == CONTENT:
            results["edits_a_file"] = None
        else:
            results["edits_a_file"] = why or f"{FILE_NAME} does not hold {CONTENT}"
        if platform.saved.get(FILE_NAME, b"").strip() == CONTENT.encode():
            results["calls_the_toolset"] = None
        else:
            results["calls_the_toolset"] = why or "save_artifact never reached the platform"

        try:
            outcome, _ = asyncio.run(
                _run(tool, workdir / "limit", forever=True, max_steps=STEP_LIMIT, python=python)
            )
        except Exception as crashed:  # noqa: BLE001
            results["stops_at_the_step_limit"] = f"the run did not end: {type(crashed).__name__}"
        else:
            if isinstance(outcome, LimitReached) and outcome.limit == "max_steps":
                results["stops_at_the_step_limit"] = None
            else:
                results["stops_at_the_step_limit"] = _describe(outcome)
    outside = sorted(watch.seen)
    if outside:
        results["reaches_only_the_gate"] = f"the run reached {', '.join(outside[:5])}"
    else:
        results["reaches_only_the_gate"] = watch.problem()
    return [(name, results[name]) for name in CHECKS]
