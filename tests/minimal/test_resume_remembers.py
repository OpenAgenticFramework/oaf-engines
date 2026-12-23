# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A resumed box knows what the interrupted turn already did (oaf-engines#24, #28, #29)."""

import asyncio
from typing import Any

import pytest
from oaf_kernel.contracts.m05_tools import ToolCall, ToolResult
from oaf_kernel.contracts.m07_engines import EngineRunSpec
from oaf_kernel.contracts.m09_orchestrator import LedgerDecision, OperationIntent
from oaf_kernel.errors import ApiError
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.fakes.m07_engines import FakeInputSource
from oaf_kernel.providers import ChatResponse, Message, TextPart, ToolCallPart, ToolResultPart
from oaf_kernel.providers.fake import FakeLLMProvider

from oaf_engines.harness.bounded import EVENT_LIMIT_BYTES, event_bytes
from oaf_engines.harness.ledger import LEDGER_UNREACHABLE
from oaf_engines.harness.record import read_stored_calls, recover_run
from tests.minimal.conftest import RecordingSink, answer
from tests.minimal.planted import engine, spec_for
from tests.minimal.services import Services
from tests.minimal.test_request_card_resume import (
    AGENT,
    CARD,
    CREATE,
    M9,
    PUBLISH,
    SNAPSHOT,
    Executor,
    Model,
    _as_stream,
    _calls,
    _descriptor,
    _engine,
    _received,
    _spec,
)

ASK = {"message": "Build a Support assistant."}


def _text(message: Message) -> str:
    return " ".join(p.text for p in message.parts if isinstance(p, TextPart))


class Rewords(Model):
    """Creates the agent, in new words each box, unless it is shown that it already did."""

    def __init__(self, box: int, extra: dict[str, Any] | None = None) -> None:
        super().__init__(box)
        self.extra = extra or {}
        self.stop_after_create: Any = None

    async def chat(self, req: Any) -> ChatResponse:
        self.requests.append(req)
        messages = list(req.messages)
        asked = max(i for i, m in enumerate(messages) if "Build a Support" in _text(m))
        if any(isinstance(p, ToolResultPart) for m in messages[asked:] for p in m.parts):
            if self.stop_after_create is not None:
                await self.stop_after_create()
            return answer("done")
        return _calls(CREATE, {"name": f"Support assistant v{self.box}", **self.extra}, self.box)


class InFlight(M9):
    """The first box died inside the write: M9 holds the row and no outcome, and answers a second
    ask about it with a person's no, as it does for a call it may not send again."""

    def __init__(self) -> None:
        super().__init__()
        self.asked: list[tuple[int, str]] = []

    async def begin_operation(self, intent: OperationIntent) -> LedgerDecision:
        self.asked.append((intent.item_index, intent.args_digest))
        key = f"{intent.run_id}:{intent.step_id}:{intent.item_index}"
        if key in self.rows and self.rows[key]["state"] == "outcome_unknown":
            return LedgerDecision(key=key, action="rejected", entry=None, pending_action_id=None)
        return await super().begin_operation(intent)


async def _stopped_box(m9: M9, spec: EngineRunSpec, extra: dict[str, Any] | None = None) -> Any:
    """Creates the agent and is stopped before it answers, so the turn never reaches memory."""
    sink = RecordingSink(spec)
    model = Rewords(1, extra)
    executor = Executor(m9)
    built = _engine(model, executor, m9)
    built._build_services = lambda spec: Services()

    async def stop() -> None:
        await built.stop("cancelled")
        raise asyncio.CancelledError

    model.stop_after_create = stop
    m9.stream.append(_received(1))
    with pytest.raises(asyncio.CancelledError):
        await built.start(spec, sink, FakeInputSource(spec.fencing, [ASK]))
    assert [c.tool_id for c in executor.calls] == [CREATE]
    m9.stream.extend(_as_stream(sink))
    return sink


async def _next_box(
    m9: M9, spec: EngineRunSpec, model: Model, inputs: list[dict[str, Any]]
) -> tuple[Executor, RecordingSink, Services]:
    services = Services()
    executor = Executor(m9)
    sink = RecordingSink(spec)
    built = _engine(model, executor, m9)
    built._build_services = lambda spec: services

    async def recorded(spec: EngineRunSpec) -> Any:
        return await recover_run(spec, m9)  # type: ignore[arg-type]

    built._recover = recorded
    source = FakeInputSource(spec.fencing, inputs)
    await asyncio.wait_for(built.resume(spec, SNAPSHOT, sink, source), timeout=10)
    return executor, sink, services


async def test_a_reworded_write_is_not_made_a_second_time() -> None:
    m9 = M9()
    await _stopped_box(m9, _spec(fencing=2))
    model = Rewords(2)
    executor, _, _ = await _next_box(m9, _spec(fencing=3), model, [ASK])
    assert executor.calls == [], "the agent was made twice"
    assert len(m9.rows) == 1


async def test_the_earlier_write_follows_the_message_it_answers() -> None:
    """In front of the message it read as an older exchange. The closing line is for the model
    call only: the remembered turn is the message, the call, its result and the answer."""
    m9 = M9()
    await _stopped_box(m9, _spec(fencing=2))
    model = Rewords(2)
    _, _, services = await _next_box(m9, _spec(fencing=3), model, [ASK])
    sent = [m for m in model.requests[0].messages if m.role != "system"]
    assert [m.role for m in sent] == ["user", "assistant", "tool", "user"]
    assert "Build a Support" in _text(sent[0])
    call, result = sent[1].parts[0], sent[2].parts[0]
    assert isinstance(call, ToolCallPart) and isinstance(result, ToolResultPart)
    assert call.arguments == {"name": "Support assistant v1"}
    assert call.id == result.tool_call_id
    assert "already made" in _text(sent[3])
    kept = [m for turn in services.appended for m in turn]
    assert [m.role for m in kept] == ["user", "assistant", "tool", "assistant"]


async def test_a_write_the_box_died_in_is_asked_about_under_its_own_key() -> None:
    """Nobody can say it landed. The next box asks M9 about that same call, and the model is told
    the answer instead of proposing it again in other words."""
    m9 = InFlight()
    await _stopped_box(m9, _spec(fencing=2))
    row = next(iter(m9.rows.values()))
    row["state"], row["result"] = "outcome_unknown", None
    m9.asked.clear()
    executor, _, _ = await _next_box(m9, _spec(fencing=3), Rewords(2), [ASK])
    assert m9.asked == [(0, row["args_digest"])]
    assert executor.calls == []
    assert len(m9.rows) == 1


async def test_a_finished_inputs_write_is_not_shown_for_the_next_one() -> None:
    """The control: input 1 was answered, so its write is not part of input 2's turn."""
    m9 = M9()
    await _stopped_box(m9, _spec(fencing=2))
    m9.stream.append({"type": "run.output.produced", "payload": {"answer": "made it"}})
    m9.stream.append(_received(2))
    model = Rewords(2)
    second = {"message": "Build a Support assistant for sales."}
    executor, _, _ = await _next_box(m9, _spec(fencing=3), model, [ASK, second])
    assert [c.input["name"] for c in executor.calls] == ["Support assistant v2"]
    shown = [p for m in model.requests[0].messages for p in m.parts]
    assert not any(isinstance(p, ToolResultPart) for p in shown)


async def test_a_run_without_memory_is_given_the_turns_it_skips() -> None:
    """oaf-engines#28: input 1 is not asked again, and input 2 is answered knowing it."""
    m9 = M9()
    m9.stream = [
        _received(1),
        {"type": "run.input.accepted", "payload": {"seq": 1}},
        {"type": "run.output.produced", "payload": {"answer": "It is called Ada."}},
        {"type": "run.run.paused", "payload": {}},
        _received(2),
    ]
    provider = FakeLLMProvider([answer("Ada")])
    built, _, _ = engine([provider], FakeToolRunner([]), [])

    async def recorded(spec: EngineRunSpec) -> Any:
        return await recover_run(spec, m9)  # type: ignore[arg-type]

    built._recover = recorded
    spec = spec_for([])
    spec = spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"long_lived": True})}
    )
    assert spec.memory_binding.kind == "none"
    sink = RecordingSink(spec)
    asked = [{"message": "Name my agent."}, {"message": "What is it called?"}]
    await built.resume(spec, SNAPSHOT, sink, FakeInputSource(spec.fencing, asked))
    assert [e.payload["seq"] for e in sink.events if e.type == "run.input.accepted"] == [2]
    assert len(provider.requests) == 1
    said = [(m.role, _text(m)) for m in provider.requests[0].chat.messages if m.role != "system"]
    assert [role for role, _ in said][-3:] == ["user", "assistant", "user"]
    assert "Name my agent." in said[-3][1]
    assert said[-2][1] == "It is called Ada."


async def test_a_large_write_is_recorded_shortened_and_still_not_made_twice() -> None:
    m9 = M9()
    big = {"prompt": "x" * (EVENT_LIMIT_BYTES + 1)}
    sink = await _stopped_box(m9, _spec(fencing=2), big)
    assert all(event_bytes(dict(e.payload)) <= EVENT_LIMIT_BYTES for e in sink.events)
    stored = read_stored_calls(_as_stream(sink))
    assert [(c.cut, c.asked_in) for c in stored] == [(True, 1)]
    executor, _, _ = await _next_box(m9, _spec(fencing=3), Rewords(2, big), [ASK])
    assert executor.calls == []


async def test_a_run_that_keeps_no_data_does_not_record_the_input() -> None:
    spec = _spec(fencing=2)
    spec = spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"summary_only": True})}
    )
    sink = await _stopped_box(M9(), spec)
    assert read_stored_calls(_as_stream(sink)) == []


# --- the approval flow and later messages ---------------------------------------------------------

EDIT = "agents.add_tool"
CHANGE = {"agent_id": AGENT, "tool_id": "web.search"}
APPROVED = {"approved_action_id": CARD}


class Script(Model):
    """One step per model call: a tool call, an answer, or ``None`` for the box dying there."""

    def __init__(self, *steps: Any) -> None:
        super().__init__(0)
        self.steps = list(steps)

    async def chat(self, req: Any) -> ChatResponse:
        self.requests.append(req)
        step = self.steps.pop(0)
        if step is None:
            raise asyncio.CancelledError
        if isinstance(step, str):
            return answer(step)
        return _calls(step[0], step[1], 100 + len(self.requests))


class Confirms(Executor):
    """The confirming call answers with its ``action_id``, as the platform's tool does."""

    async def execute(self, call: ToolCall) -> ToolResult:
        self.calls.append(call)
        action = call.input.get("action_id")
        done: dict[str, Any] = {"ok": True}
        if call.tool_id == PUBLISH:
            done = {"status": "approved" if action is None else "done", "action_id": CARD}
        return ToolResult(output=done, untrusted=False)


@pytest.fixture
def with_edits(monkeypatch: pytest.MonkeyPatch) -> None:
    offered = (_descriptor(CREATE), _descriptor(PUBLISH), _descriptor(EDIT))
    monkeypatch.setattr("tests.minimal.test_request_card_resume.DESCRIPTORS", offered)


async def _run(
    m9: M9, fencing: int, steps: list[Any], inputs: list[dict[str, Any]], services: Any = None
) -> tuple[Confirms, Script, RecordingSink]:
    spec = _spec(fencing)
    sink, model, executor = RecordingSink(spec), Script(*steps), Confirms(m9)
    built = _engine(model, executor, m9)
    held = services or Services()
    built._build_services = lambda spec: held

    async def recorded(spec: EngineRunSpec) -> Any:
        return await recover_run(spec, m9)  # type: ignore[arg-type]

    built._recover = recorded
    source = FakeInputSource(fencing, inputs)
    if None in steps:
        with pytest.raises(asyncio.CancelledError):
            await built.start(spec, sink, source)
        m9.stream.extend([_received(n + 1) for n in range(len(inputs))] + _as_stream(sink))
    else:
        await asyncio.wait_for(built.resume(spec, SNAPSHOT, sink, source), timeout=10)
    return executor, model, sink


def _interrupted(m9: M9, tool: str) -> dict[str, Any]:
    row = next(r for r in m9.rows.values() if r["tool"]["tool_id"] == tool)
    row["state"], row["result"] = "outcome_unknown", None
    return row


CONFIRM = (PUBLISH, {"agent_id": AGENT, "action_id": CARD})


@pytest.mark.usefixtures("with_edits")
async def test_an_approval_used_before_the_restart_does_not_block_edits() -> None:
    m9 = M9()
    inputs = [{"message": "approved", **APPROVED}]
    await _run(m9, 2, [CONFIRM, None], inputs)
    executor, _, _ = await _run(m9, 3, [(EDIT, CHANGE), "done"], inputs)
    assert [c.tool_id for c in executor.calls] == [EDIT]


@pytest.mark.usefixtures("with_edits")
async def test_an_edit_interrupted_after_the_approval_still_reaches_the_ledger() -> None:
    m9 = M9()
    inputs = [{"message": "build and publish"}]
    await _run(m9, 2, [CONFIRM, (EDIT, CHANGE), None], inputs)
    row = _interrupted(m9, EDIT)
    await _run(m9, 3, ["done"], inputs)
    assert row is not m9.rows[row["key"]], "M9 was never asked about the interrupted edit"


@pytest.mark.usefixtures("with_edits")
async def test_the_guard_does_not_refuse_a_call_that_may_already_have_been_made() -> None:
    """The card was approved as it was asked for and an edit was in flight. Refusing the edit now
    would tell the model it was not made, when nobody knows that."""
    m9 = M9()
    inputs = [{"message": "build and publish"}]
    await _run(m9, 2, [(PUBLISH, {"agent_id": AGENT}), (EDIT, CHANGE), None], inputs)
    row = _interrupted(m9, EDIT)
    await _run(m9, 3, ["done"], inputs)
    assert row is not m9.rows[row["key"]], "M9 was never asked about the interrupted edit"


@pytest.mark.usefixtures("with_edits")
async def test_an_interrupted_write_is_not_lost_when_its_approval_is_listed_empty() -> None:
    """M9 lists an approval already used as an empty input, which carries nothing to answer."""
    m9 = M9()
    build = {"message": "build it"}
    await _run(m9, 2, ["approve it", CONFIRM, (EDIT, CHANGE), None], [build, APPROVED])
    row = _interrupted(m9, EDIT)
    m9.stream.append(_received(3))
    _, model, _ = await _run(m9, 3, ["finished", "ok"], [build, {}, {"message": "go on"}])
    assert row is not m9.rows[row["key"]], "M9 was never asked about the interrupted edit"
    assert len(model.requests) == 2, "the interrupted turn was closed without the model"
    asked = [_text(m) for m in model.requests[0].messages if m.role == "user"]
    assert CARD in asked[-2], "the turn is the person's approval, as it first arrived"


@pytest.mark.usefixtures("with_edits")
async def test_an_approval_turn_already_in_memory_is_not_shown_its_calls_again() -> None:
    """The box died between saving the approval's turn and reporting its answer."""
    m9 = M9()
    kept = Services()
    build = {"message": "build it"}
    await _run(m9, 2, ["approve it", CONFIRM, "published", None], [build, APPROVED, build], kept)
    outputs = [i for i, e in enumerate(m9.stream) if e["type"] == "run.output.produced"]
    del m9.stream[outputs[1] :]
    _, model, _ = await _run(m9, 3, ["done"], [build, {}], kept)
    calls = [p for m in model.requests[0].messages for p in m.parts if isinstance(p, ToolCallPart)]
    assert len(calls) == 1


@pytest.mark.usefixtures("with_edits")
async def test_a_repeat_asked_for_in_the_interrupted_message_is_made() -> None:
    """Input 1 sent X. Input 2 asked for another write and then X again, and the box died between
    the two: X is still owed, and input 1's result is not its answer."""
    m9 = M9()
    first, both = {"message": "send it"}, {"message": "add this, then send it again"}
    other = (EDIT, {**CHANGE, "tool_id": "email.send"})
    await _run(m9, 2, [(EDIT, CHANGE), "sent", other, None], [first, both])
    executor, _, _ = await _run(m9, 3, [(EDIT, CHANGE), "done"], [first, both])
    assert [c.input for c in executor.calls] == [CHANGE]
    assert len(m9.rows) == 3


@pytest.mark.usefixtures("with_edits")
async def test_the_same_write_asked_for_in_the_next_message_is_made() -> None:
    m9 = M9()
    first, again = {"message": "send it"}, {"message": "send the same again"}
    await _run(m9, 2, [(EDIT, CHANGE), None], [first])
    m9.stream.append(_received(2))
    executor, _, _ = await _run(m9, 3, ["done", (EDIT, CHANGE), "sent"], [first, again])
    assert len(executor.calls) == 1
    assert len(m9.rows) == 2


@pytest.mark.usefixtures("with_edits")
async def test_a_call_refused_in_an_older_turn_does_not_hide_the_one_that_was_made() -> None:
    """Input 1's edit was refused (an approval came first); input 2 made the same one."""
    m9 = M9()
    kept = Services()
    inputs = [{"message": "x", **APPROVED}, {"message": "now edit"}]
    await _run(m9, 2, [(EDIT, CHANGE), "later", (EDIT, CHANGE), None], inputs, kept)
    assert len(m9.rows) == 1
    _, model, _ = await _run(m9, 3, ["done"], inputs, kept)
    assert "already made" in _text(model.requests[0].messages[-1])


@pytest.mark.usefixtures("with_edits")
async def test_a_large_approved_call_is_marked_within_the_event_limit() -> None:
    m9 = M9()
    inputs = [{"message": "go"}]
    big = {**CHANGE, "notes": "x" * (EVENT_LIMIT_BYTES + 1)}
    await _run(m9, 2, [(EDIT, big), None], inputs)
    row = _interrupted(m9, EDIT)
    row["state"], row["proposed_call"] = "intended", {"schema_version": 1, "input": big}
    executor, _, sink = await _run(m9, 3, ["done"], inputs)
    assert [c.input for c in executor.calls] == [big]
    assert all(event_bytes(dict(e.payload)) <= EVENT_LIMIT_BYTES for e in sink.events)


@pytest.mark.usefixtures("with_edits")
async def test_a_write_a_later_message_settled_is_not_made_again() -> None:
    """Input 1's write got no answer from the ledger. Input 2 proposed it again, under the same
    key, and settled it before the box died: it is input 2's write now."""
    m9 = M9()
    inputs = [{"message": "send it"}, {"message": "try again"}]
    complete, answers = m9.complete_operation, [ApiError(LEDGER_UNREACHABLE, status=503)]

    async def unanswered_once(key: str, fencing: int, outcome: Any) -> None:
        if answers:
            raise answers.pop()
        await complete(key, fencing, outcome)

    m9.complete_operation = unanswered_once  # type: ignore[method-assign]
    await _run(m9, 2, [(EDIT, CHANGE), "unknown", (EDIT, CHANGE), None], inputs)
    assert [r["state"] for r in m9.rows.values()] == ["succeeded"]
    executor, model, _ = await _run(m9, 3, [(EDIT, CHANGE), "done"], inputs)
    assert executor.calls == []
    assert "already made" in _text(model.requests[0].messages[-1])
