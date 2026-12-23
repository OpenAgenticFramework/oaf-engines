# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Approving a publish card reaches the assistant: the resumed box takes the approval input
(oaf-orchestrator#151).

**The defect.** Since the publish and test-run request tools carry ``approval_off``
(OpenAgenticFramework#529), call 1 of ``agents.request_publish`` runs in the ordinary tool loop.
Creating the ``assistant_change`` card puts the run in ``waiting``, and a waiting run has its box
stopped before the turn reaches memory. The answer to call 1 lived only in M9's ledger, and only a
gated call (``_finish_unanswered_calls``) left the marker that lets the next box show it. So the box
resumed after the approval re-took input 1, the model asked to publish again in new words (a new
digest, so a new card), and input 2 -- the approval, carrying ``approved_action_id`` -- was never
reached. Measured live: ``run.input.accepted {"seq": 1}`` after every approval, one new card per
approval, the agent never published.

These tests drive two boxes of one long-lived assistant run against one fake M9: the first creates
the agent and asks to publish, and is stopped once the card is created; the second is resumed with
the record M9 holds (built from the first box's own events by ``recover_run``) and both inputs
queued. The model is a reactive fake that behaves as the live one did: shown the earlier answer it
finishes input 1, not shown it asks again in other words.
"""

import asyncio
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

import pytest
from oaf_kernel.contracts.m05_tools import ToolCall, ToolDescriptor, ToolResult
from oaf_kernel.contracts.m06_agents import AgentLimits, PinnedAgentTool
from oaf_kernel.contracts.m07_engines import EngineRunSpec, MemoryBinding, SnapshotRef
from oaf_kernel.contracts.m09_orchestrator import (
    LedgerDecision,
    LedgerEntry,
    OperationIntent,
    OperationOutcome,
    ToolPin,
)
from oaf_kernel.fakes.m07_engines import FakeInputSource
from oaf_kernel.providers import Message, TextPart, ToolCallPart, ToolResultPart
from oaf_kernel.providers.types import ChatResponse

from oaf_engines.harness.record import STORED_CALL_MARKER, read_stored_calls, recover_run
from oaf_engines.minimal import MinimalEngine
from oaf_engines.minimal.engine import ASKING_TOOLS
from oaf_engines.minimal.tools import ASSISTANT_PACKAGE, wire_name
from tests.fixtures import frozen_agent, run_spec
from tests.minimal.conftest import ProviderFactory, RecordingSink, answer
from tests.minimal.services import Services

pytestmark = pytest.mark.anyio

VERSION = "1.0.0"
IDENTITY = "sha256:" + "d4" * 32
CONVERSATION = "asc_01JD00000000000000000000AB"
CREATE = "agents.create"
PUBLISH = "agents.request_publish"
AGENT = "agt_01JD0000000000000000000099"
CARD = "pact_01JD000000000000000000000A"
SNAPSHOT = SnapshotRef(snapshot_id="snap_0190c0de00007000800000000000004f")
ASK = "Build a Support assistant agent. Then publish it."
NOW = datetime(2026, 11, 27, tzinfo=UTC)


def _descriptor(tool_id: str) -> ToolDescriptor:
    return ToolDescriptor(
        tool_id=tool_id,
        name=tool_id,
        schema_version=1,
        input_schema={"type": "object"},
        output_schema={"type": "object"},
        effect="write_act",
        source="extension",
        package=ASSISTANT_PACKAGE,
        package_version=VERSION,
        identity_digest=IDENTITY,
    )


DESCRIPTORS = (_descriptor(CREATE), _descriptor(PUBLISH))


def _pin(tool_id: str) -> ToolPin:
    return ToolPin(
        package=ASSISTANT_PACKAGE,
        package_version=VERSION,
        tool_id=tool_id,
        schema_version=1,
        identity_digest=IDENTITY,
    )


def _spec(fencing: int) -> EngineRunSpec:
    definition = frozen_agent(
        tools=tuple(PinnedAgentTool(pin=_pin(d.tool_id)) for d in DESCRIPTORS),
        limits=AgentLimits(max_steps=12, max_run_time_s=600),
    )
    definition = definition.model_copy(update={"long_lived": True})
    return run_spec(definition=definition, fencing=fencing).model_copy(
        update={
            "memory_binding": MemoryBinding(
                kind="assistant_conversation", conversation_id=CONVERSATION
            )
        }
    )


class M9:
    """One run's M9, shared by both boxes: the ledger rows, the cards and the run's stream.

    ``begin_operation`` answers ``return_result`` for a key it holds settled with the same digest,
    which is how M9 hands a replayed call its stored result, and ``proceed`` for a new key."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.cards: list[str] = []
        self.published: list[str] = []
        self.stream: list[dict[str, Any]] = []

    # --- the ledger the engine calls (``RunLedger``) ---

    async def list_run_operations(self, cursor: str | None = None) -> dict[str, Any]:
        return {"items": [dict(r) for r in self.rows.values()], "next_cursor": None}

    async def begin_operation(self, intent: OperationIntent) -> LedgerDecision:
        key = f"{intent.run_id}:{intent.step_id}:{intent.item_index}"
        row = self.rows.get(key)
        if row is not None and row["state"] == "succeeded":
            assert row["args_digest"] == intent.args_digest, "a recorded intent was rewritten"
            return LedgerDecision(
                key=key, action="return_result", entry=self._entry(row), pending_action_id=None
            )
        self.rows[key] = {
            "key": key,
            "item_index": intent.item_index,
            "step_id": intent.step_id,
            "state": "intended",
            "args_digest": intent.args_digest,
            "tool": intent.tool.model_dump(mode="json"),
            "result": None,
        }
        return LedgerDecision(key=key, action="proceed", entry=None, pending_action_id=None)

    async def complete_operation(self, key: str, fencing: int, outcome: OperationOutcome) -> None:
        self.rows[key]["state"] = outcome.state
        self.rows[key]["result"] = outcome.result

    async def get_operation(self, key: str) -> dict[str, Any] | None:
        row = self.rows.get(key)
        return None if row is None else dict(row)

    async def wait_for_answer(self, action_id: str) -> None:
        raise AssertionError("no call here waits on a person in the box")

    def _entry(self, row: Mapping[str, Any]) -> LedgerEntry:
        run_id, step_id, item = row["key"].rsplit(":", 2)
        return LedgerEntry(
            key=row["key"],
            run_id=run_id,
            step_id=step_id,
            item_index=int(item),
            tool=ToolPin.model_validate(row["tool"]),
            state=row["state"],
            fencing=2,
            result=row["result"],
            created_at=NOW,
            updated_at=NOW,
            args_digest=row["args_digest"],
        )

    # --- what ``recover_run`` reads (the box client) ---

    async def read_own_events(self) -> list[dict[str, Any]]:
        return list(self.stream)


class Executor:
    """The assistant's tools as the platform answers them. ``on_card`` is the worker stopping the
    box once a card puts the run in ``waiting``."""

    def __init__(self, m9: M9, on_card: Any = None) -> None:
        self.m9 = m9
        self.on_card = on_card
        self.calls: list[ToolCall] = []

    async def execute(self, call: ToolCall) -> ToolResult:
        self.calls.append(call)
        if call.tool_id == CREATE:
            return ToolResult(output={"agent_id": AGENT, "revision": 1}, untrusted=False)
        action = call.input.get("action_id")
        if action is None:
            card = CARD if not self.m9.cards else f"{CARD[:-1]}{len(self.m9.cards)}"
            self.m9.cards.append(card)
            if self.on_card is not None:
                await self.on_card()
            return ToolResult(
                output={"status": "waiting_for_approval", "action_id": card}, untrusted=False
            )
        self.m9.published.append(action)
        return ToolResult(output={"status": "published", "version": 1}, untrusted=False)


def _calls(tool_id: str, arguments: dict[str, Any], n: int) -> ChatResponse:
    return ChatResponse(
        answered_model="fixture-engine-chat",
        message=Message(
            role="assistant",
            parts=[ToolCallPart(id=f"call_{n}", name=wire_name(tool_id), arguments=arguments)],
        ),
        stop_reason="tool_call",
        input_tokens=9,
        output_tokens=3,
    )


class Model:
    """A model that answers from what it is shown, as the live one did.

    Shown the answer to its publish request it tells the person to approve the card; not shown it,
    it asks again in new words (``box`` stands for the wording a fresh model call picks: the live
    model never repeated a ``reason`` word for word, so each ask digests differently and M9 cannot
    recognise it as the earlier call). Given the approval it makes the confirming call."""

    def __init__(self, box: int) -> None:
        self.box = box
        self.requests: list[Any] = []
        self.asked = 0

    async def chat(self, req: Any) -> ChatResponse:
        self.requests.append(req)
        messages: list[Message] = list(req.messages)
        last = messages[-1]
        n = len(self.requests)
        if last.role == "tool":
            result = " ".join(p.content for p in last.parts if isinstance(p, ToolResultPart))
            if '"agent_id"' in result and "revision" in result:
                self.asked += 1
                return _calls(
                    PUBLISH, {"agent_id": AGENT, "reason": f"box {self.box} ask {self.asked}"}, n
                )
            return answer("approve the card to publish" if "waiting" in result else "published")
        said = " ".join(p.text for p in last.parts if isinstance(p, TextPart))
        if "approved_action_id" in said:
            return _calls(PUBLISH, {"agent_id": AGENT, "action_id": CARD}, n)
        shown = " ".join(
            p.content for m in messages for p in m.parts if isinstance(p, ToolResultPart)
        )
        if "waiting_for_approval" in shown:
            return answer("approve the card to publish")
        if '"agent_id"' in shown:
            self.asked += 1
            return _calls(
                PUBLISH, {"agent_id": AGENT, "reason": f"box {self.box} ask {self.asked}"}, n
            )
        return _calls(CREATE, {"name": "Support assistant"}, n)


def _engine(model: Model, executor: Executor, m9: M9) -> MinimalEngine:
    return MinimalEngine(
        descriptor=MinimalEngine.default_descriptor(),
        provider_factory=ProviderFactory(providers=[model]),  # type: ignore[list-item]
        protocol_for=lambda spec: "openai_chat",
        tool_runner_factory=lambda spec: executor,
        tool_descriptors=(),
        ledger_factory=lambda spec: m9,
        assistant_runner_factory=lambda spec, emit: (executor, DESCRIPTORS),
    )


def _as_stream(sink: RecordingSink) -> list[dict[str, Any]]:
    return [{"type": e.type, "payload": dict(e.payload)} for e in sink.events]


def _received(seq: int) -> dict[str, Any]:
    return {"type": "run.input.received", "payload": {"seq": seq}}


INPUT_1 = {"message": ASK}
INPUT_2 = {"approved_action_id": CARD, "message": "The person approved: Publish this agent."}


async def _first_box(m9: M9, services: Services) -> RecordingSink:
    """Input 1: create the agent, ask to publish, and be stopped once the card exists."""
    spec = _spec(fencing=2)
    sink = RecordingSink(spec)
    holder: dict[str, MinimalEngine] = {}

    async def stopped_by_the_worker() -> None:
        await holder["engine"].stop("cancelled")

    executor = Executor(m9, on_card=stopped_by_the_worker)
    built = _engine(Model(box=1), executor, m9)
    built._build_services = lambda spec: services
    holder["engine"] = built
    m9.stream.append(_received(1))
    outcome = await built.start(spec, sink, FakeInputSource(spec.fencing, [INPUT_1]))
    assert outcome.outcome != "finished", outcome
    m9.stream.extend(_as_stream(sink))
    m9.stream.append({"type": "run.pending_action.created", "payload": {"action_id": CARD}})
    m9.stream.append({"type": "run.run.waiting", "payload": {"wait_kind": "pending_action"}})
    # The person approves the card: M9 queues the approval as the run's next input.
    m9.stream.append(_received(2))
    return sink


async def _resumed_box(m9: M9, services: Services) -> tuple[Any, RecordingSink, Executor, Model]:
    spec = _spec(fencing=3)
    sink = RecordingSink(spec)
    model = Model(box=2)
    executor = Executor(m9)
    built = _engine(model, executor, m9)
    built._build_services = lambda spec: services

    async def recorded(spec: EngineRunSpec) -> Any:
        return await recover_run(spec, m9)  # type: ignore[arg-type]

    built._recover = recorded
    inputs = FakeInputSource(spec.fencing, [INPUT_1, INPUT_2])
    outcome = await asyncio.wait_for(built.resume(spec, SNAPSHOT, sink, inputs), timeout=10)
    return outcome, sink, executor, model


async def test_the_resumed_box_takes_the_approval_and_publishes_with_one_card() -> None:
    """**The done-when of #151.** One card, approved once: the resumed box answers input 1 from
    the stored answer, accepts input 2 (the seq after input 1), and makes the confirming call."""
    m9 = M9()
    services = Services()
    await _first_box(m9, services)
    assert m9.cards == [CARD]

    outcome, sink, executor, _ = await _resumed_box(m9, services)

    accepted = [e.payload["seq"] for e in sink.events if e.type == "run.input.accepted"]
    assert 2 in accepted, f"the approval input was never accepted: {accepted}"
    assert m9.cards == [CARD], f"a new card instead of the approved one: {m9.cards}"
    assert m9.published == [CARD], "the confirming call was not made with the approved card"
    confirms = [c for c in executor.calls if c.tool_id == PUBLISH]
    assert [c.input.get("action_id") for c in confirms] == [CARD], confirms
    assert outcome.outcome == "finished", outcome


async def test_a_request_tool_is_marked_before_it_runs() -> None:
    """The first box leaves a stored-call marker for the publish request under its ledger key,
    written before the call, so it survives the box being stopped by the card."""
    m9 = M9()
    sink = await _first_box(m9, Services())
    stored = read_stored_calls(_as_stream(sink))
    assert [(c.tool_id, c.input.get("reason")) for c in stored] == [(PUBLISH, "box 1 ask 1")], (
        stored
    )
    publish_key = next(k for k, r in m9.rows.items() if r["tool"]["tool_id"] == PUBLISH)
    assert stored[0].key == publish_key


async def test_a_create_call_is_not_marked_as_a_stored_call() -> None:
    """The control: only the tools that ask a person are marked; ``agents.create`` keeps its
    write marker alone (a gated create gets its stored-call marker on the approved path)."""
    m9 = M9()
    sink = await _first_box(m9, Services())
    markers = [
        e.payload.get("line", "")
        for e in sink.events
        if e.type == "run.log.appended" and STORED_CALL_MARKER in e.payload.get("line", "")
    ]
    assert len(markers) == 1 and PUBLISH in markers[0], markers


def test_the_asking_tools_are_the_request_tools() -> None:
    assert {
        "agents.request_publish",
        "agents.request_test_run",
        "workflows.request_publish",
        "workflows.request_triggers",
        "workflows.request_test_run",
    } <= ASKING_TOOLS
    assert "agents.create" not in ASKING_TOOLS
    assert not any(t.count(".") != 1 for t in ASKING_TOOLS)


async def test_the_confirming_call_is_not_marked() -> None:
    """With ``action_id`` the request tool makes the confirmed call, which never waits on a
    person: its turn is remembered, so a stored-call marker would show it a second time."""
    m9 = M9()
    services = Services()
    await _first_box(m9, services)
    _, sink, _, _ = await _resumed_box(m9, services)
    stored = read_stored_calls(_as_stream(sink))
    assert [c.input.get("action_id") for c in stored] == [], stored


async def test_a_remembered_request_is_not_shown_again() -> None:
    """A request whose turn reached memory before the box stopped is in the history under the
    model's own call id; the next box does not show its stored answer a second time."""
    m9 = M9()
    services = Services()
    await _first_box(m9, services)
    key = next(k for k, r in m9.rows.items() if r["tool"]["tool_id"] == PUBLISH)
    given = {"agent_id": AGENT, "reason": "box 1 ask 1"}
    services.memory[""] = [
        Message(role="user", parts=[TextPart(text=ASK)]),
        Message(
            role="assistant",
            parts=[ToolCallPart(id="call_9", name=wire_name(PUBLISH), arguments=given)],
        ),
        Message(
            role="tool",
            parts=[ToolResultPart(tool_call_id="call_9", content=str(m9.rows[key]["result"]))],
        ),
        Message(role="assistant", parts=[TextPart(text="approve the card to publish")]),
    ]
    _, sink, _, model = await _resumed_box(m9, services)
    first = model.requests[0].messages
    shown = [
        p.id
        for m in first
        for p in m.parts
        if isinstance(p, ToolCallPart) and p.name == wire_name(PUBLISH)
    ]
    assert shown == ["call_9"], shown


class EditsBeforeTheApproval(Model):
    """Shown its answered card while finishing input 1, asks for a new one before input 2 comes."""

    async def chat(self, req: Any) -> ChatResponse:
        said = " ".join(p.text for p in list(req.messages)[-1].parts if isinstance(p, TextPart))
        if not self.requests and ASK in said:
            self.requests.append(req)
            return _calls(PUBLISH, {"agent_id": AGENT, "reason": "again"}, 1)
        return await super().chat(req)


async def test_a_resumed_box_asks_for_no_new_card_before_it_reads_the_approval() -> None:
    """OpenAgenticFramework#29: the resumed box finishes input 1 first, and a new card or an edit
    there made the approval waiting in input 2 match nothing."""
    m9 = M9()
    services = Services()
    await _first_box(m9, services)
    spec = _spec(fencing=3)
    sink = RecordingSink(spec)
    executor = Executor(m9)
    built = _engine(EditsBeforeTheApproval(box=2), executor, m9)
    built._build_services = lambda spec: services

    async def recorded(spec: EngineRunSpec) -> Any:
        return await recover_run(spec, m9)  # type: ignore[arg-type]

    built._recover = recorded
    inputs = FakeInputSource(spec.fencing, [INPUT_1, INPUT_2])
    await asyncio.wait_for(built.resume(spec, SNAPSHOT, sink, inputs), timeout=10)
    assert m9.cards == [CARD], f"a new card before the approval was read: {m9.cards}"
    assert m9.published == [CARD]


class RepeatsItsCreate(Model):
    """Finishes input 1 from what it is shown, then repeats its create on input 2."""

    async def chat(self, req: Any) -> ChatResponse:
        last = list(req.messages)[-1]
        said = " ".join(p.text for p in last.parts if isinstance(p, TextPart))
        if "another one" in said or "approved_action_id" in said:
            return _calls(CREATE, {"name": "Support assistant"}, 9)
        return answer("done")


@pytest.mark.parametrize(
    ("second_input", "made"),
    [({"message": "make another one like it"}, [CREATE]), (INPUT_2, [])],
)
async def test_a_copy_is_made_only_when_a_message_asks_for_it(
    second_input: dict[str, Any], made: list[str]
) -> None:
    """The resumed box holds the first create as settled. The same create after a new message is a
    new agent, not the first one's result handed back; after an approval it is a repeat."""
    m9 = M9()
    services = Services()
    await _first_box(m9, services)
    spec = _spec(fencing=3)
    executor = Executor(m9)
    built = _engine(RepeatsItsCreate(box=2), executor, m9)
    built._build_services = lambda spec: services

    async def recorded(spec: EngineRunSpec) -> Any:
        return await recover_run(spec, m9)  # type: ignore[arg-type]

    built._recover = recorded
    inputs = FakeInputSource(spec.fencing, [INPUT_1, second_input])
    await asyncio.wait_for(built.resume(spec, SNAPSHOT, RecordingSink(spec), inputs), timeout=10)
    assert [c.tool_id for c in executor.calls] == made
