# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The engine's side of oaf-box's tool library (P3-1b): the runner it builds and the packages it
prepares at box start. The library's own verification and isolation are oaf-box's to test."""

import json
from collections.abc import Sequence
from typing import Any

import httpx
import pytest
from oaf_box.builtin import build
from oaf_box.library import BoxPlatform, BoxToolRunner
from oaf_box.library.runner import _PackageTool
from oaf_kernel.contracts.m05_tools import PackageMount, ToolDescriptor
from oaf_kernel.contracts.m06_agents import PinnedAgentTool
from oaf_kernel.contracts.m07_engines import BoxRoute, Checkout, run_branch
from oaf_kernel.contracts.m09_orchestrator import ToolPin
from oaf_kernel.errors import ApiError
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.providers.fake import FakeLLMProvider

from oaf_engines.harness import ledger
from oaf_engines.minimal import MinimalEngine, tools
from oaf_engines.minimal.tools import ToolsUnavailable, box_runner, package_mounts
from tests.fixtures import (
    API_BASE_URL,
    BROKER_BASE_URL,
    PROVIDER,
    RUN_ID,
    frozen_agent,
    run_spec,
)
from tests.minimal.conftest import (
    NoInputs,
    ProceedingLedger,
    ProviderFactory,
    RecordingSink,
    answer,
)
from tests.minimal.planted import calls, descriptor, pin


def _spec_with_routes(*pins: ToolPin) -> Any:
    routes = (
        BoxRoute(route="r-provider", base_url=BROKER_BASE_URL, provider_id=PROVIDER),
        BoxRoute(
            route="con_1.github_api",
            base_url="http://broker.test:8080/c/con_1.github_api",
            connection_id="con_0190c0de00007000800000000000002c",
        ),
        BoxRoute(
            route="con_2.http",
            base_url="http://broker.test:8080/c/con_2.http",
            connection_id="con_0190c0de00007000800000000000002d",
        ),
    )
    definition = frozen_agent(tools=tuple(PinnedAgentTool(pin=p) for p in pins))
    return run_spec(definition=definition, routes=routes)


def test_package_tools_are_offered_every_route_but_the_providers_and_builtins_none() -> None:
    """The binding is the widest the library may narrow: every route except the provider's. The
    library then gives a tool only the bound routes its descriptor declares (oaf-box#24), which is
    the boundary; the provider route is never a tool's, and a built-in gets nothing from here."""
    runner = box_runner(_spec_with_routes(pin("tool.fetch")))
    assert isinstance(runner, BoxToolRunner)
    # The library keeps both maps private; read here because they are this function's output.
    assert runner._tool_routes == {"tool.fetch": ("con_1.github_api", "con_2.http")}
    assert set(runner._routes) == {"r-provider", "con_1.github_api", "con_2.http"}


def test_one_mount_per_package_version_and_a_pin_with_no_identity_is_refused() -> None:
    mounts = package_mounts([pin("tool.a"), pin("tool.b")])
    assert len(mounts) == 1
    assert isinstance(mounts[0], PackageMount)
    assert (mounts[0].package, mounts[0].identity_digest) == (
        "oaf.planted",
        pin("x").identity_digest,
    )
    bare = pin("tool.c").model_copy(update={"identity_digest": None})
    with pytest.raises(ToolsUnavailable):
        package_mounts([bare])


async def test_prepare_packages_verifies_against_the_runner_supplied_trust_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every box start: ``prepare_box`` with the pins' mounts and the trust root read from the
    runner's read-only directory, never one the package or the spec could supply."""
    planted_root = object()
    seen: list[tuple[list[PackageMount], Any]] = []
    monkeypatch.setattr(tools, "read_trust_root", lambda trust_dir: planted_root)

    class Runner(FakeToolRunner):
        @property
        def descriptors(self) -> tuple[ToolDescriptor, ...]:
            return (descriptor("tool.a"),)

        async def prepare_box(self, mounts: list[PackageMount], trust: Any) -> None:
            seen.append((mounts, trust))

    runner = Runner([descriptor("tool.a")])
    answered = await tools.prepare_packages(runner, [pin("tool.a")])
    assert [d.tool_id for d in answered] == ["tool.a"]
    assert seen and seen[0][1] is planted_root
    assert [m.identity_digest for m in seen[0][0]] == [pin("tool.a").identity_digest]


async def test_a_package_refused_at_box_start_fails_the_run_before_any_model_call() -> None:
    """ADR 0002 rules 4-5: a signature, ABI or manifest refusal at this box start means no tool of
    the package runs, so the run cannot do what was published: ``engine.setting_unsupported``,
    naming the library's code, and no model call."""

    async def refuse(runner: Any, pins: Sequence[ToolPin]) -> Sequence[ToolDescriptor]:
        raise ApiError("package.signature_invalid", status=422)

    provider = FakeLLMProvider([])
    engine = MinimalEngine(
        provider_factory=ProviderFactory(providers=[provider]),  # type: ignore[list-item]
        protocol_for=lambda spec: "openai_chat",
        tool_runner_factory=lambda spec: FakeToolRunner([]),
        prepare_packages=refuse,
        ledger_factory=lambda spec: ProceedingLedger(),
    )
    spec = run_spec(definition=frozen_agent(tools=(PinnedAgentTool(pin=pin("tool.a")),)))
    sink = RecordingSink(spec)
    outcome = await engine.start(spec, sink, NoInputs(spec))
    assert outcome.outcome == "failed"
    assert outcome.code == "engine.setting_unsupported"  # type: ignore[union-attr]
    assert "package.signature_invalid" in sink.payload_of("run.engine.failed")["message"]
    assert provider.requests == []


def test_each_allowed_host_reaches_the_package_tools_as_its_credential_free_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """glue#76: the RSS agent's test run answered "feeds.example.org is not a host the agent is
    allowed to reach" with ``allowed_hosts`` on its frozen definition and the route open on the
    broker, because nothing put ``free.<host>`` in the box. The runner opens the route; the box
    must form its address from the broker it was given."""
    monkeypatch.setenv(tools.BROKER_URL_ENV, "http://broker.test:8080/")
    spec = _spec_with_routes(pin("rss.read"))
    spec = spec.model_copy(
        update={
            "definition": spec.definition.model_copy(
                update={"allowed_hosts": ["feeds.example.org"]}
            )
        }
    )
    runner = box_runner(spec)
    assert isinstance(runner, BoxToolRunner)
    assert runner._routes["free.feeds.example.org"] == (
        "http://broker.test:8080/c/free.feeds.example.org"
    )
    assert runner._tool_routes["rss.read"] == (
        "con_1.github_api",
        "con_2.http",
        "free.feeds.example.org",
    )


def test_no_allowed_hosts_adds_no_route(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(tools.BROKER_URL_ENV, "http://broker.test:8080")
    runner = box_runner(_spec_with_routes(pin("rss.read")))
    assert isinstance(runner, BoxToolRunner)
    assert not [r for r in runner._routes if r.startswith("free.")]


def test_allowed_hosts_without_a_broker_url_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(tools.BROKER_URL_ENV, raising=False)
    spec = _spec_with_routes(pin("rss.read"))
    spec = spec.model_copy(
        update={
            "definition": spec.definition.model_copy(
                update={"allowed_hosts": ["feeds.example.org"]}
            )
        }
    )
    with pytest.raises(ToolsUnavailable):
        box_runner(spec)


async def test_save_artifact_stores_through_the_runs_own_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenAgenticFramework#740: ``files.save_artifact`` runs in this process and uploads through
    the ``artifacts`` store the runner is given; built with none it answered
    ``platform.unavailable`` on every call, on every run of this engine. The store is the run's
    own ``BoxClient``: M18 ``createFile`` owned by the run, then the upload on the link it
    returned, both to the run's API with the run's credential. Measured at the HTTP layer, on a
    run with no checkout (the case the ticket is about)."""
    seen: list[tuple[str, str, bytes]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url), request.content))
        if request.method == "POST":
            return httpx.Response(
                201,
                json={
                    "file": {"id": "fil_" + "1" * 32},
                    "upload": {
                        "url": f"https://elsewhere.test/v1/files/fil_{'1' * 32}/content?s=x"
                    },
                },
            )
        return httpx.Response(204)

    monkeypatch.setattr(
        ledger, "new_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(answer))
    )
    spec = _spec_with_routes(pin("tool.fetch"))
    assert spec.checkout is None
    runner = box_runner(spec)
    store = runner._artifacts  # the library keeps it private; it is this function's output
    assert store is not None
    file_id = await store.save_file("table.csv", "text/csv", b"a,b\n1,2\n")
    assert file_id == "fil_" + "1" * 32
    created, uploaded = seen
    assert created[:2] == ("POST", f"{API_BASE_URL}/v1/files")
    assert json.loads(created[2]) == {
        "owner": {"kind": "run", "id": spec.run_id},
        "name": "table.csv",
        "content_type": "text/csv",
        "size": 8,
    }
    # The upload goes to the run's API, never to the host in the link.
    assert uploaded == ("PUT", f"{API_BASE_URL}/v1/files/fil_{'1' * 32}/content?s=x", b"a,b\n1,2\n")


async def test_the_memory_tools_use_the_runs_own_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """oaf-engines#43: ``memory.read`` and ``memory.save`` run in this process through the
    ``memory`` store; built with none, every call was ``platform.unavailable``."""
    seen: list[tuple[str, str]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url)))
        return httpx.Response(200, json={"key": "page", "saved_at": "2026-12-12T09:00:00Z"})

    monkeypatch.setattr(
        ledger, "new_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(answer))
    )
    store = box_runner(_spec_with_routes(pin("tool.fetch")))._memory
    assert store is not None
    await store.read_memory("page")
    await store.save_memory("page", "text")
    assert seen == [
        ("GET", f"{API_BASE_URL}/v1/memory?key=page"),
        ("PUT", f"{API_BASE_URL}/v1/memory"),
    ]


async def test_read_text_downloads_through_the_runs_own_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """oaf-box#16: ``files.read_text`` downloads a run file in this process through the ``files``
    store; built with none, every call is ``platform.unavailable``."""
    file_id = f"fil_{'2' * 32}"
    seen: list[tuple[str, str]] = []

    def answer(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.url.path.endswith("/download-link"):
            return httpx.Response(200, json={"url": f"/v1/files/{file_id}/content?s=x"})
        return httpx.Response(200, content=b"plain words")

    monkeypatch.setattr(
        ledger, "new_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(answer))
    )
    store = box_runner(_spec_with_routes(pin("tool.fetch")))._files
    assert store is not None
    assert await store.read_file(file_id, 100) == b"plain words"
    assert seen == [
        ("POST", f"/v1/files/{file_id}/download-link"),
        ("GET", f"/v1/files/{file_id}/content"),
    ]


def test_save_artifact_reads_a_path_from_the_checkout_when_there_is_one() -> None:
    """``path`` is relative to the run's checkout, the directory ``files.write`` writes. Not the
    library's default (``/w/repo``), so the test cannot pass on the default."""
    checkout = Checkout(
        path="/w/project",
        remote="http://broker.test:8080/c/con_1.github_git/acme/demo.git",
        ref="main",
        branch=run_branch(RUN_ID),
    )
    spec = run_spec(
        definition=frozen_agent(tools=(PinnedAgentTool(pin=pin("tool.fetch")),)),
        routes=(
            *_spec_with_routes().routes,
            BoxRoute(
                route="con_1.github_git",
                base_url="http://broker.test:8080/c/con_1.github_git",
                connection_id="con_0190c0de00007000800000000000002c",
            ),
        ),
        workspace_path="/w",
        checkout=checkout,
    )
    runner = box_runner(spec)
    assert str(runner._workspace) == "/w/project"


def _save_artifact_descriptor() -> ToolDescriptor:
    """``files.save_artifact`` exactly as the pinned oaf-box's ``oaf/builtin`` manifest declares it
    (schema version 2, ``content``), not a planted copy, so a schema change there reaches this
    test. The signature is oaf-box's to verify; only the identity digest is planted."""
    manifest = build.manifest(arch=BoxPlatform.current().arch)
    (entry,) = [t for t in manifest["tools"] if t["name"] == "files.save_artifact"]
    return ToolDescriptor(
        tool_id=entry["name"],
        name=entry["name"],
        description=entry["description"],
        schema_version=entry["schema_version"],
        input_schema=entry["input_schema"],
        output_schema=entry["output_schema"],
        effect=entry["effect"],
        source="extension",
        package=manifest["name"],
        package_version=manifest["version"],
        identity_digest="sha256:" + "c3" * 32,
    )


async def test_an_agent_with_no_checkout_saves_a_csv_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OpenAgenticFramework#740 through the engine: the model calls ``files_save_artifact`` with
    the CSV as ``content``; the engine's own runner (``box_runner``, not a fake) stores it through
    M18 under the run, the model is shown the file id, and the run finishes. Only the package's
    signature check and the HTTP peer are stood in for."""
    csv = "Rank,Company\n1,Amazon\n2,Apple\n"
    file_id = "fil_" + "2" * 32
    seen: list[tuple[str, str, bytes]] = []

    def answer_http(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.content))
        if request.method == "POST" and request.url.path == "/v1/files":
            return httpx.Response(
                201,
                json={"file": {"id": file_id}, "upload": {"url": f"/v1/files/{file_id}/content"}},
            )
        if request.method == "PUT":
            return httpx.Response(204)
        return httpx.Response(404, json={"error": {"code": "platform.not_found"}})

    monkeypatch.setattr(
        ledger,
        "new_http_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(answer_http)),
    )
    save = _save_artifact_descriptor()
    assert save.schema_version == 2 and "content" in save.input_schema["properties"]

    async def register(runner: Any, pins: Sequence[ToolPin]) -> Sequence[ToolDescriptor]:
        # What ``prepare_box`` registers once the signed archive verifies (oaf-box's to test).
        runner._tools[(save.tool_id, save.schema_version)] = _PackageTool(save, None)  # type: ignore[arg-type]
        return (save,)

    arguments = {"content": csv, "name": "table.csv", "content_type": "text/csv"}
    provider = FakeLLMProvider([calls("files.save_artifact", arguments), answer("saved")])
    engine = MinimalEngine(
        provider_factory=ProviderFactory(providers=[provider]),  # type: ignore[list-item]
        protocol_for=lambda spec: "openai_chat",
        prepare_packages=register,
        ledger_factory=lambda spec: ProceedingLedger(),
    )
    pinned = ToolPin(
        package=save.package,
        package_version=save.package_version,
        tool_id=save.tool_id,
        schema_version=save.schema_version,
        identity_digest=save.identity_digest,
    )
    spec = run_spec(definition=frozen_agent(tools=(PinnedAgentTool(pin=pinned),)))
    assert spec.checkout is None
    outcome = await engine.start(spec, RecordingSink(spec), NoInputs(spec))

    assert outcome.outcome == "finished", outcome
    stored = [s for s in seen if s[1].startswith("/v1/files")]
    assert [(m, p) for m, p, _ in stored] == [
        ("POST", "/v1/files"),
        ("PUT", f"/v1/files/{file_id}/content"),
    ]
    assert json.loads(stored[0][2]) == {
        "owner": {"kind": "run", "id": spec.run_id},
        "name": "table.csv",
        "content_type": "text/csv",
        "size": len(csv.encode()),
    }
    assert stored[1][2] == csv.encode()
    # The model's second turn carries the receipt, not an error.
    second = provider.requests[1].chat
    assert second is not None
    shown = json.dumps([m.model_dump() for m in second.messages])
    assert file_id in shown and "platform.unavailable" not in shown


def _platform_pin(tool_id: str) -> ToolPin:
    """A pin of the platform's own package (publisher ``oaf``), as the four web tools are."""
    return ToolPin(
        package="oaf/builtin",
        package_version="0.1.9",
        tool_id=tool_id,
        schema_version=1,
        identity_digest="b" * 64,
    )


WEB_TOOLS = ("http.get", "http.request", "rss.read", "web.fetch")


@pytest.mark.parametrize("mode", ["ask", "any_public"])
def test_a_new_site_route_reaches_only_the_platform_web_tools(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """OpenAgenticFramework#55: under ``ask`` and ``any_public`` the web tools send a site the run
    has not listed through ``free.*``, even for an agent that lists no site at all. Only the four
    platform web tools get it: the library gives a tool that declares ``hosts`` its whole bound
    list, so a third-party tool bound to it could reach any site."""
    monkeypatch.setenv(tools.BROKER_URL_ENV, "http://broker.test:8080/")
    monkeypatch.setenv(tools.WEB_ACCESS_ENV, mode)
    runner = box_runner(_spec_with_routes(*(_platform_pin(t) for t in WEB_TOOLS), pin("tool.x")))
    assert isinstance(runner, BoxToolRunner)
    assert runner._routes["free.*"] == "http://broker.test:8080/c/free.*"
    for tool_id in WEB_TOOLS:
        assert "free.*" in runner._tool_routes[tool_id]
    assert "free.*" not in runner._tool_routes["tool.x"]


def test_a_third_party_tool_named_like_a_web_tool_gets_no_new_site_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(tools.BROKER_URL_ENV, "http://broker.test:8080")
    monkeypatch.setenv(tools.WEB_ACCESS_ENV, "ask")
    runner = box_runner(_spec_with_routes(pin("web.fetch")))
    assert isinstance(runner, BoxToolRunner)
    assert "free.*" not in runner._routes
    assert "free.*" not in runner._tool_routes["web.fetch"]


@pytest.mark.parametrize("mode", [None, "listed_only", "none", "something_new"])
def test_other_modes_add_no_new_site_route(
    monkeypatch: pytest.MonkeyPatch, mode: str | None
) -> None:
    monkeypatch.setenv(tools.BROKER_URL_ENV, "http://broker.test:8080")
    if mode is None:
        monkeypatch.delenv(tools.WEB_ACCESS_ENV, raising=False)
    else:
        monkeypatch.setenv(tools.WEB_ACCESS_ENV, mode)
    runner = box_runner(_spec_with_routes(_platform_pin("web.fetch")))
    assert isinstance(runner, BoxToolRunner)
    assert "free.*" not in runner._routes
    assert "free.*" not in runner._tool_routes["web.fetch"]


def test_a_new_site_route_with_listed_sites_keeps_them(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(tools.BROKER_URL_ENV, "http://broker.test:8080")
    monkeypatch.setenv(tools.WEB_ACCESS_ENV, "ask")
    spec = _spec_with_routes(_platform_pin("rss.read"))
    spec = spec.model_copy(
        update={
            "definition": spec.definition.model_copy(
                update={"allowed_hosts": ["feeds.example.org"]}
            )
        }
    )
    runner = box_runner(spec)
    assert isinstance(runner, BoxToolRunner)
    assert runner._tool_routes["rss.read"] == (
        "con_1.github_api",
        "con_2.http",
        "free.feeds.example.org",
        "free.*",
    )


def test_a_new_site_route_without_a_broker_url_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(tools.BROKER_URL_ENV, raising=False)
    monkeypatch.setenv(tools.WEB_ACCESS_ENV, "ask")
    with pytest.raises(ToolsUnavailable):
        box_runner(_spec_with_routes(_platform_pin("web.fetch")))
