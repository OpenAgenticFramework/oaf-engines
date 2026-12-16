# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""An agent's imported MCP tools in the minimal engine (oaf-box ``mcp_client``; ADR 0002 rule 10).

An MCP tool's pin has no package, as a built-in's has none, so the engine used to look for it among
the built-ins and refuse every such run with ``engine.setting_unsupported`` ("... which this
engine's tool library does not have"), or, with no checkout, "the agent pins tools but the run has
no checkout". These hold the engine to what an MCP pin needs instead: its pinned descriptor read
from M05, its server's broker route, no checkout, and its results treated as outside content.
"""

from typing import Any

import pytest
from oaf_box.library import BoxToolRunner
from oaf_kernel.contracts.m05_tools import ToolDescriptor, ToolRunner
from oaf_kernel.contracts.m06_agents import PinnedAgentTool
from oaf_kernel.contracts.m09_orchestrator import ToolPin
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.providers import ChatResponse, Message, ToolCallPart
from oaf_kernel.providers.fake import FakeLLMProvider

from oaf_engines.harness import ledger as harness_ledger
from oaf_engines.minimal import MinimalEngine, tools
from oaf_engines.minimal.ledger import _from_outside
from oaf_engines.minimal.tools import (
    ToolsUnavailable,
    box_runner,
    fetch_mcp_descriptors,
    is_mcp_pin,
    mcp_routes,
    offered_tools,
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

SERVER = "mcps_" + "ab" * 16
TOOL_ID = f"{SERVER}.echo_marker"
BROKER = "http://broker.test:8080"


def mcp_descriptor(tool_id: str = TOOL_ID, version: int = 1, source: str = "mcp") -> ToolDescriptor:
    return ToolDescriptor(
        tool_id=tool_id,
        name="echo_marker",
        schema_version=version,
        input_schema={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
        },
        output_schema={"type": "object"},
        effect="read",
        source=source,  # type: ignore[arg-type]
    )


def mcp_pin(tool_id: str = TOOL_ID, version: int = 1) -> ToolPin:
    return ToolPin(
        package=None,
        package_version=None,
        tool_id=tool_id,
        schema_version=version,
        identity_digest=None,
    )


def mcp_spec() -> Any:
    return run_spec(definition=frozen_agent(tools=(PinnedAgentTool(pin=mcp_pin()),)))


def test_an_mcp_pin_is_told_from_a_builtin_one() -> None:
    assert is_mcp_pin(mcp_pin())
    assert not is_mcp_pin(mcp_pin("files.read"))
    assert not is_mcp_pin(mcp_pin("mcps_short.echo"))


def test_the_route_of_each_pinned_server_is_on_the_broker_it_was_given() -> None:
    assert mcp_routes([mcp_descriptor()], BROKER + "/") == {SERVER: f"{BROKER}/c/{SERVER}"}


def test_the_box_runner_carries_the_mcp_tools_and_their_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(tools.BROKER_URL_ENV, BROKER)
    runner = box_runner(mcp_spec(), mcp_tools=(mcp_descriptor(),))
    assert isinstance(runner, BoxToolRunner)
    assert runner._routes[SERVER] == f"{BROKER}/c/{SERVER}"  # the library keeps it private
    assert TOOL_ID in [d.tool_id for d in runner.descriptors]


def test_without_a_broker_url_mcp_tools_are_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(tools.BROKER_URL_ENV, raising=False)
    with pytest.raises(ToolsUnavailable):
        box_runner(mcp_spec(), mcp_tools=(mcp_descriptor(),))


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
    path = f"/v1/tools/{SERVER}.echo_marker/versions/1"
    client = _Client({path: mcp_descriptor().model_dump(mode="json")})
    monkeypatch.setattr(harness_ledger, "_client_for", lambda spec: client)
    found = await fetch_mcp_descriptors(mcp_spec(), [mcp_pin()])
    assert [d.tool_id for d in found] == [TOOL_ID]
    assert client.paths == [f"GET {path}"]


@pytest.mark.parametrize(
    "served",
    [
        mcp_descriptor(source="builtin").model_dump(mode="json"),
        mcp_descriptor(version=2).model_dump(mode="json"),
        mcp_descriptor(tool_id=f"{SERVER}.other").model_dump(mode="json"),
        {"not": "a descriptor"},
        RuntimeError("relay down"),
    ],
)
async def test_a_descriptor_that_is_not_the_pinned_mcp_tool_is_refused(
    monkeypatch: pytest.MonkeyPatch, served: Any
) -> None:
    client = _Client({f"/v1/tools/{SERVER}.echo_marker/versions/1": served})
    monkeypatch.setattr(harness_ledger, "_client_for", lambda spec: client)
    with pytest.raises(ToolsUnavailable):
        await fetch_mcp_descriptors(mcp_spec(), [mcp_pin()])


async def test_an_agent_with_an_mcp_tool_and_no_checkout_is_offered_it() -> None:
    """The run that used to fail before any model call: the tool is offered under its wire name,
    and the runner is built with the pinned MCP descriptors."""
    built: list[tuple[ToolDescriptor, ...]] = []

    def factory(spec: Any, mcp_tools: tuple[ToolDescriptor, ...] = ()) -> ToolRunner:
        built.append(tuple(mcp_tools))
        return FakeToolRunner(list(mcp_tools))

    async def fetch(spec: Any, pins: Any) -> tuple[ToolDescriptor, ...]:
        return (mcp_descriptor(),)

    provider = FakeLLMProvider([answer("done")])
    engine = MinimalEngine(
        provider_factory=ProviderFactory(providers=[provider]),  # type: ignore[list-item]
        protocol_for=lambda spec: "openai_chat",
        tool_runner_factory=factory,
        mcp_descriptors=fetch,
        ledger_factory=lambda spec: ProceedingLedger(),
    )
    spec = mcp_spec()
    outcome = await engine.start(spec, RecordingSink(spec), NoInputs(spec))
    assert outcome.outcome == "finished", outcome
    assert built == [(mcp_descriptor(),)]
    assert [t.name for t in provider.requests[0].chat.tools] == [wire_name(TOOL_ID)]


async def test_an_unreadable_mcp_descriptor_fails_the_run_before_any_model_call() -> None:
    async def fetch(spec: Any, pins: Any) -> tuple[ToolDescriptor, ...]:
        raise ToolsUnavailable("the pinned MCP tool could not be read")

    provider = FakeLLMProvider([])
    engine = MinimalEngine(
        provider_factory=ProviderFactory(providers=[provider]),  # type: ignore[list-item]
        protocol_for=lambda spec: "openai_chat",
        tool_runner_factory=lambda spec: FakeToolRunner([]),
        mcp_descriptors=fetch,
        ledger_factory=lambda spec: ProceedingLedger(),
    )
    spec = mcp_spec()
    sink = RecordingSink(spec)
    outcome = await engine.start(spec, sink, NoInputs(spec))
    assert outcome.outcome == "failed"
    assert outcome.code == "engine.setting_unsupported"  # type: ignore[union-attr]
    assert provider.requests == []


#: An MCP tool name past the 26 characters the 38-character id prefix leaves (oaf-engines#27).
LONG_ID = f"{SERVER}.list_secret_scanning_alerts"
LONG_SIBLING_ID = f"{SERVER}.list_secret_scanning_alerts_for_org"


def test_a_tool_id_past_the_cap_gets_a_short_stable_wire_name() -> None:
    assert len(LONG_ID.replace(".", "_")) > 64
    name = wire_name(LONG_ID)
    assert len(name) <= 64
    assert name == wire_name(LONG_ID)
    assert name.startswith(f"{SERVER}_list_secret")


def test_two_long_names_that_share_a_prefix_do_not_collide() -> None:
    a, b = wire_name(LONG_ID), wire_name(LONG_SIBLING_ID)
    assert a != b
    offered = offered_tools(
        [mcp_pin(LONG_ID), mcp_pin(LONG_SIBLING_ID)],
        [mcp_descriptor(LONG_ID), mcp_descriptor(LONG_SIBLING_ID)],
    )
    assert {name: tool.pin.tool_id for name, tool in offered.items()} == {
        a: LONG_ID,
        b: LONG_SIBLING_ID,
    }


def test_a_short_name_is_unchanged() -> None:
    assert wire_name(TOOL_ID) == TOOL_ID.replace(".", "_")
    assert wire_name("files.list") == "files_list"


def test_no_name_length_fails_a_run() -> None:
    for n in range(1, 300):
        name = wire_name(f"{SERVER}.{'x' * n}")
        assert 1 <= len(name) <= 64


async def test_a_call_by_the_short_name_reaches_the_long_named_tool() -> None:
    runner = FakeToolRunner([mcp_descriptor(LONG_ID)])
    runner.script_result(LONG_ID, output={})

    async def fetch(spec: Any, pins: Any) -> tuple[ToolDescriptor, ...]:
        return (mcp_descriptor(LONG_ID),)

    call = ChatResponse(
        answered_model="fixture-engine-chat",
        message=Message(
            role="assistant",
            parts=[ToolCallPart(id="call_1", name=wire_name(LONG_ID), arguments={"text": "hi"})],
        ),
        stop_reason="tool_call",
        input_tokens=10,
        output_tokens=2,
    )
    provider = FakeLLMProvider([call, answer("done")])
    engine = MinimalEngine(
        provider_factory=ProviderFactory(providers=[provider]),  # type: ignore[list-item]
        protocol_for=lambda spec: "openai_chat",
        tool_runner_factory=lambda spec, mcp_tools=(): runner,
        mcp_descriptors=fetch,
        ledger_factory=lambda spec: ProceedingLedger(),
    )
    spec = run_spec(definition=frozen_agent(tools=(PinnedAgentTool(pin=mcp_pin(LONG_ID)),)))
    outcome = await engine.start(spec, RecordingSink(spec), NoInputs(spec))
    assert outcome.outcome == "finished", outcome
    assert [t.name for t in provider.requests[0].chat.tools] == [wire_name(LONG_ID)]
    assert [c.tool_id for c in runner.calls] == [LONG_ID]


def test_an_mcp_result_is_outside_content() -> None:
    assert _from_outside(mcp_descriptor())
