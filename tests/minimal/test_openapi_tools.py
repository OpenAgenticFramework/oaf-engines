# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""An agent's imported API operations in the minimal engine (oaf-box ``openapi_client``; M05 B5,
OpenAgenticFramework#598).

An imported operation's pin has no package, like a built-in's or an MCP tool's, so without its
own branch the engine would look for it among the built-ins and refuse the run. These hold the
engine to what such a pin needs: its pinned descriptor (with its ``http_call``) read from M05, its
import route from the spec or its public host's credential-free route, no checkout, and its
results treated as outside content.
"""

from typing import Any

import pytest
from oaf_box.library import BoxToolRunner
from oaf_kernel.contracts.m05_tools import HttpCall, ToolDescriptor, ToolRunner
from oaf_kernel.contracts.m06_agents import PinnedAgentTool
from oaf_kernel.contracts.m09_orchestrator import ToolPin
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.providers.fake import FakeLLMProvider

from oaf_engines.harness import ledger as harness_ledger
from oaf_engines.minimal import MinimalEngine, tools
from oaf_engines.minimal.ledger import _from_outside
from oaf_engines.minimal.tools import (
    ToolsUnavailable,
    box_runner,
    fetch_openapi_descriptors,
    is_mcp_pin,
    is_openapi_pin,
    openapi_free_routes,
    wire_name,
)
from tests.fixtures import frozen_agent, run_spec
from tests.minimal.conftest import (
    NoInputs,
    ProceedingLedger,
    ProviderFactory,
    RecordingSink,
    answer,
)

OPI = "opi_" + "cd" * 16
TOOL_ID = f"{OPI}.repos_list_for_org"
HOST = "api.example.com"
BROKER = "http://broker.test:8080"


def api_descriptor(
    tool_id: str = TOOL_ID,
    version: int = 1,
    source: str = "openapi",
    connection_kind: str | None = None,
    with_call: bool = True,
) -> ToolDescriptor:
    return ToolDescriptor(
        tool_id=tool_id,
        name="repos_list_for_org",
        schema_version=version,
        input_schema={"type": "object"},
        output_schema={"type": "object"},
        effect="read",
        source=source,  # type: ignore[arg-type]
        connection_kind=connection_kind,
        hosts=(HOST,),
        http_call=(
            HttpCall.model_validate({"method": "GET", "path": "/repos", "server_host": HOST})
            if with_call
            else None
        ),
    )


def api_pin(tool_id: str = TOOL_ID, version: int = 1) -> ToolPin:
    return ToolPin(
        package=None,
        package_version=None,
        tool_id=tool_id,
        schema_version=version,
        identity_digest=None,
    )


def api_spec() -> Any:
    return run_spec(definition=frozen_agent(tools=(PinnedAgentTool(pin=api_pin()),)))


def test_an_api_pin_is_told_from_builtin_and_mcp_pins() -> None:
    assert is_openapi_pin(api_pin())
    assert not is_mcp_pin(api_pin())
    assert not is_openapi_pin(api_pin("files.read"))
    assert not is_openapi_pin(api_pin("mcps_" + "ab" * 16 + ".echo"))
    assert not is_openapi_pin(api_pin("opi_short.op"))


def test_only_a_public_operation_gets_a_credential_free_route() -> None:
    public = api_descriptor()
    connected = api_descriptor(tool_id=f"{OPI}.other", connection_kind="github_token")
    connected = connected.model_copy(
        update={
            "http_call": HttpCall.model_validate(
                {"method": "GET", "path": "/x", "server_host": "api.github.com"}
            )
        }
    )
    assert openapi_free_routes([public, connected], BROKER + "/") == {
        f"free.{HOST}": f"{BROKER}/c/free.{HOST}"
    }


def test_the_box_runner_carries_the_api_tools_and_their_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(tools.BROKER_URL_ENV, BROKER)
    runner = box_runner(api_spec(), openapi_tools=(api_descriptor(),))
    assert isinstance(runner, BoxToolRunner)
    assert runner._routes[f"free.{HOST}"] == f"{BROKER}/c/free.{HOST}"  # the library's own
    assert TOOL_ID in [d.tool_id for d in runner.descriptors]


def test_without_a_broker_url_a_public_api_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(tools.BROKER_URL_ENV, raising=False)
    with pytest.raises(ToolsUnavailable):
        box_runner(api_spec(), openapi_tools=(api_descriptor(),))


class _Client:
    def __init__(self, answers: dict[str, Any]) -> None:
        self.answers = answers
        self.paths: list[str] = []

    async def call(self, method: str, path: str, **_: Any) -> tuple[Any, None]:
        self.paths.append(f"{method} {path}")
        found = self.answers[path]
        if isinstance(found, Exception):
            raise found
        return found, None


async def test_the_pinned_descriptor_is_read_from_m05_with_the_run_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = f"/v1/tools/{TOOL_ID}/versions/1"
    client = _Client({path: api_descriptor().model_dump(mode="json")})
    monkeypatch.setattr(harness_ledger, "_client_for", lambda spec: client)
    found = await fetch_openapi_descriptors(api_spec(), [api_pin()])
    assert found == (api_descriptor(),)
    assert client.paths == [f"GET {path}"]


@pytest.mark.parametrize(
    "served",
    [
        api_descriptor(source="mcp", with_call=False).model_dump(mode="json"),
        api_descriptor(version=2).model_dump(mode="json"),
        api_descriptor(tool_id=f"{OPI}.other").model_dump(mode="json"),
        api_descriptor(with_call=False).model_dump(mode="json"),
        {"not": "a descriptor"},
        RuntimeError("relay down"),
    ],
)
async def test_a_descriptor_that_is_not_the_pinned_operation_is_refused(
    monkeypatch: pytest.MonkeyPatch, served: Any
) -> None:
    client = _Client({f"/v1/tools/{TOOL_ID}/versions/1": served})
    monkeypatch.setattr(harness_ledger, "_client_for", lambda spec: client)
    with pytest.raises(ToolsUnavailable):
        await fetch_openapi_descriptors(api_spec(), [api_pin()])


async def test_an_agent_with_an_api_tool_and_no_checkout_is_offered_it() -> None:
    built: list[dict[str, Any]] = []

    def factory(spec: Any, **kwargs: Any) -> ToolRunner:
        built.append(kwargs)
        return FakeToolRunner(list(kwargs.get("openapi_tools", ())))

    async def fetch(spec: Any, pins: Any) -> tuple[ToolDescriptor, ...]:
        return (api_descriptor(),)

    async def no_mcp(spec: Any, pins: Any) -> tuple[ToolDescriptor, ...]:
        raise AssertionError("an API pin is not an MCP pin")

    provider = FakeLLMProvider([answer("done")])
    engine = MinimalEngine(
        provider_factory=ProviderFactory(providers=[provider]),  # type: ignore[list-item]
        protocol_for=lambda spec: "openai_chat",
        tool_runner_factory=factory,
        mcp_descriptors=no_mcp,
        openapi_descriptors=fetch,
        ledger_factory=lambda spec: ProceedingLedger(),
    )
    spec = api_spec()
    outcome = await engine.start(spec, RecordingSink(spec), NoInputs(spec))
    assert outcome.outcome == "finished", outcome
    assert built == [{"openapi_tools": (api_descriptor(),)}]  # and no mcp_tools argument
    assert [t.name for t in provider.requests[0].chat.tools] == [wire_name(TOOL_ID)]


async def test_an_unreadable_api_descriptor_fails_the_run_before_any_model_call() -> None:
    async def fetch(spec: Any, pins: Any) -> tuple[ToolDescriptor, ...]:
        raise ToolsUnavailable("the pinned API operation could not be read")

    provider = FakeLLMProvider([])
    engine = MinimalEngine(
        provider_factory=ProviderFactory(providers=[provider]),  # type: ignore[list-item]
        protocol_for=lambda spec: "openai_chat",
        tool_runner_factory=lambda spec: FakeToolRunner([]),
        openapi_descriptors=fetch,
        ledger_factory=lambda spec: ProceedingLedger(),
    )
    spec = api_spec()
    outcome = await engine.start(spec, RecordingSink(spec), NoInputs(spec))
    assert outcome.outcome == "failed"
    assert outcome.code == "engine.setting_unsupported"  # type: ignore[union-attr]
    assert provider.requests == []


def test_an_api_result_is_outside_content_even_without_hosts_or_connection() -> None:
    bare = api_descriptor().model_copy(update={"hosts": ()})
    assert _from_outside(bare)
