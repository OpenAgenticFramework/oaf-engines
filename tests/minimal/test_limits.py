# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``max_steps``: a step is one model call, and the budget is asked before every call.

Review Focus 2 (steps half): an agent in a loop of failing tool calls stops cleanly at its limit,
the run says which limit, and no further model call reaches the provider. Time is P3-5b. Spend is
the broker's: it refuses a call over the run's ``max_spend`` with ``broker.max_spend_reached``
(oaf-runner#73), and the run ends ``limit_reached(max_spend)`` (the tests at the end).
"""

import asyncio
from typing import Any

import pytest
from oaf_kernel.contracts.m06_agents import AgentLimits, ModelChoice, ModelSettings
from oaf_kernel.contracts.m07_engines import TERMINAL_EVENTS, LimitReached, SnapshotRef
from oaf_kernel.errors import ApiError
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.providers import ChatResponse
from oaf_kernel.providers.fake import FakeLLMProvider

from oaf_engines.harness.record import RunRecord, read_markers
from oaf_engines.minimal.limits import DEFAULT_MAX_STEPS, StepBudget
from tests.fixtures import frozen_agent, run_spec
from tests.minimal.conftest import NoInputs, RecordingSink, answer
from tests.minimal.planted import calls, descriptor, engine, spec_for


class AlwaysCallsTheFailingTool:
    """A model that never stops: every answer is another call of the same failing tool."""

    def __init__(self) -> None:
        self.calls = 0

    async def chat(self, req: Any) -> ChatResponse:
        self.calls += 1
        if self.calls > 10:
            # Bounded, so an engine that ignores its limit fails this test instead of hanging it.
            raise ApiError("engine.llm_error", status=502)
        return calls("tool.flaky", n=self.calls)


async def test_each_limit_ends_the_run_naming_that_limit() -> None:
    """``max_steps=3`` with a model that always calls a failing tool: the outcome is
    ``LimitReached("max_steps")``, the last event ``run.limit.reached{limit: max_steps}``, no
    terminal engine event (M09 owns the transition), and the provider saw exactly 3 calls."""
    flaky = descriptor("tool.flaky")
    runner = FakeToolRunner([flaky])
    runner.script_result("tool.flaky", error="tool.input_invalid")
    model = AlwaysCallsTheFailingTool()
    built, _, _ = engine([model], runner, [flaky])  # type: ignore[list-item]
    spec = spec_for([flaky], max_steps=3)
    sink = RecordingSink(spec)

    outcome = await built.start(spec, sink, NoInputs(spec))

    assert outcome == LimitReached(limit="max_steps")
    assert sink.types[-1] == "run.limit.reached"
    assert sink.events[-1].payload == {"limit": "max_steps"}
    assert not set(sink.types) & TERMINAL_EVENTS
    assert model.calls == 3
    assert len(built.llm_calls) == 3
    # Every failing call went back to the agent (rule 3); the limit, not the tool, ended the run.
    assert [r.error is not None for r in built.returned_to_agent] == [True, True, True]


async def test_the_run_limit_wins_and_the_default_applies_when_neither_sets_one() -> None:
    agent = frozen_agent(limits=AgentLimits(max_steps=9, max_run_time_s=600))
    assert StepBudget.for_run(run_spec(definition=agent)).max_steps == 9
    tighter = run_spec(definition=agent).model_copy(
        update={"limits": AgentLimits(max_steps=2, max_run_time_s=600)}
    )
    assert StepBudget.for_run(tighter).max_steps == 2
    unset = frozen_agent(limits=AgentLimits(max_steps=None, max_run_time_s=600))
    spec = run_spec(definition=unset).model_copy(
        update={"limits": AgentLimits(max_steps=None, max_run_time_s=600)}
    )
    assert StepBudget.for_run(spec).max_steps == DEFAULT_MAX_STEPS


def _with_fallback(max_steps: int) -> Any:
    spec = spec_for([], max_steps=max_steps)
    model = spec.definition.model
    settings = ModelSettings(
        model=model.model,
        fallback=(ModelChoice(provider_id=model.model.provider_id, model_name="fixture-fallback"),),
        provider_ids=model.provider_ids,
    )
    definition = spec.definition.model_copy(update={"model": settings})
    return spec.model_copy(update={"definition": definition})


class FailsOnce:
    def __init__(self) -> None:
        self.calls = 0

    async def chat(self, req: Any) -> ChatResponse:
        self.calls += 1
        raise ApiError("engine.llm_error", status=502)


async def test_a_fallback_is_a_step_so_with_none_left_the_run_stops_at_the_limit() -> None:
    """The fallback call counts as a step and the budget is asked before it: at ``max_steps=1`` a
    failed pinned call leaves none, and the run stops at the limit having made one call. With steps
    left the fallback is called as a call of its own (P3-5a), and when it fails too the run fails
    ``engine.llm_error``."""
    model = FailsOnce()
    built, _, _ = engine([model], FakeToolRunner([]), [])  # type: ignore[list-item]
    spec = _with_fallback(max_steps=1)
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))
    assert outcome == LimitReached(limit="max_steps")
    assert model.calls == 1
    assert sink.events[-1].payload == {"limit": "max_steps"}

    model = FailsOnce()
    built, _, _ = engine([model], FakeToolRunner([]), [])  # type: ignore[list-item]
    spec = _with_fallback(max_steps=5)
    outcome = await built.start(spec, RecordingSink(spec), NoInputs(spec))
    assert outcome.outcome == "failed"
    assert outcome.code == "engine.llm_error"  # type: ignore[union-attr]
    assert model.calls == 2
    pinned = spec.definition.model.model.model_name
    assert [(c.model, c.fallback_of) for c in built.llm_calls] == [
        (pinned, None),
        ("fixture-fallback", pinned),
    ]


SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}


def _structured(value: object, n: int) -> ChatResponse:
    from oaf_kernel.providers import Message, ToolCallPart
    from oaf_kernel.providers.structured import STRUCTURED_TOOL_NAME

    return ChatResponse(
        answered_model="fixture-engine-chat",
        message=Message(
            role="assistant",
            parts=[ToolCallPart(id=f"call_{n}", name=STRUCTURED_TOOL_NAME, arguments=value)],
        ),
        stop_reason="tool_call",
        input_tokens=4,
        output_tokens=2,
    )


def _schema_spec(max_steps: int) -> Any:
    spec = spec_for([], max_steps=max_steps)
    return spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"output_schema": SCHEMA})}
    )


async def test_a_structured_answer_with_one_step_left_is_made_and_a_valid_one_finishes() -> None:
    """The structured answer needs one step, not two: with exactly one left it is made, and an
    answer that matches the schema finishes the run with no repair turn needed."""
    provider = FakeLLMProvider([answer("Santiago"), _structured({"city": "Santiago"}, 1)])
    built, _, _ = engine([provider], FakeToolRunner([]), [])  # type: ignore[list-item]
    spec = _schema_spec(max_steps=2)
    outcome = await built.start(spec, RecordingSink(spec), NoInputs(spec))
    assert outcome.outcome == "finished"
    assert outcome.output == {"data": {"city": "Santiago"}}  # type: ignore[union-attr]
    assert len(provider.requests) == 2


async def test_a_repair_turn_with_no_step_left_is_not_made_and_the_run_is_output_invalid() -> None:
    """The repair turn is a step of its own, asked for on its own: with none left it is never
    sent, and the invalid answer ends the run ``engine.output_invalid`` (not a limit refusal up
    front, and never a call past ``max_steps``)."""
    provider = FakeLLMProvider(
        [answer("somewhere"), _structured({"town": "x"}, 1), _structured({"city": "late"}, 2)]
    )
    built, _, _ = engine([provider], FakeToolRunner([]), [])  # type: ignore[list-item]
    spec = _schema_spec(max_steps=2)
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))
    assert outcome.outcome == "failed"
    assert outcome.code == "engine.output_invalid"  # type: ignore[union-attr]
    assert len(provider.requests) == 2
    assert sink.types[-1] == "run.engine.failed"


async def test_with_no_step_left_for_the_structured_answer_the_run_stops_at_the_limit() -> None:
    provider = FakeLLMProvider([answer("Santiago")])
    built, _, _ = engine([provider], FakeToolRunner([]), [])  # type: ignore[list-item]
    spec = _schema_spec(max_steps=1)
    outcome = await built.start(spec, RecordingSink(spec), NoInputs(spec))
    assert outcome == LimitReached(limit="max_steps")
    assert len(provider.requests) == 1


async def test_resume_keeps_max_steps_run_wide_and_spends_no_step_already_spent() -> None:
    """``max_steps`` is the run's, not the box's: an earlier box used every step, the run is
    resumed, and no model call is made — it stops at the limit. The control resumes with one step
    left and makes exactly one call."""
    snapshot = SnapshotRef(snapshot_id="snap_0190c0de00007000800000000000004e")
    for spent, expected_calls in ((3, 0), (2, 1)):
        model = AlwaysCallsTheFailingTool()
        flaky = descriptor("tool.flaky")
        runner = FakeToolRunner([flaky])
        runner.script_result("tool.flaky", error="tool.input_invalid")
        built, _, _ = engine([model], runner, [flaky])  # type: ignore[list-item]

        async def recorded(spec: Any, spent: int = spent) -> RunRecord:
            return RunRecord(steps=spent)

        built._recover = recorded
        spec = spec_for([flaky], max_steps=3)
        sink = RecordingSink(spec)
        outcome = await built.resume(spec, snapshot, sink, NoInputs(spec))
        assert outcome == LimitReached(limit="max_steps")
        assert model.calls == expected_calls
        assert sink.events[-1].payload == {"limit": "max_steps"}


class DiesMidCall:
    """A box torn down while its model call is in flight: the request went, no answer came."""

    def __init__(self) -> None:
        self.calls = 0

    async def chat(self, req: Any) -> ChatResponse:
        self.calls += 1
        raise asyncio.CancelledError


async def test_a_call_in_flight_when_the_box_died_still_counts_on_resume() -> None:
    """The step is written down before the request is sent, so a call with no completion still
    counts: ``max_steps=1``, the box dies between the send and ``run.llm_call.completed``, and
    the resumed run makes no further call. The record is read from what the dead box stored."""
    dying = DiesMidCall()
    built, _, _ = engine([dying], FakeToolRunner([]), [])  # type: ignore[list-item]
    spec = spec_for([], max_steps=1)
    stored = RecordingSink(spec)
    with pytest.raises(asyncio.CancelledError):
        await built.start(spec, stored, NoInputs(spec))
    assert dying.calls == 1
    assert "run.llm_call.completed" not in stored.types

    async def from_the_stream(spec: Any) -> RunRecord:
        steps, _ = read_markers(e.model_dump(mode="json") for e in stored.events)
        return RunRecord(steps=steps)

    fresh = FakeLLMProvider([answer("one more")])
    resumed, _, _ = engine([fresh], FakeToolRunner([]), [])  # type: ignore[list-item]
    resumed._recover = from_the_stream
    snapshot = SnapshotRef(snapshot_id="snap_0190c0de00007000800000000000004e")
    sink = RecordingSink(spec)
    outcome = await resumed.resume(spec, snapshot, sink, NoInputs(spec))
    assert outcome == LimitReached(limit="max_steps")
    assert fresh.requests == []


async def test_a_model_answer_that_forges_step_markers_does_not_spend_or_refund_steps() -> None:
    """The minimal engine (shared record, oaf-engines#23): the model answers with text spelled
    like step markers. The run's record counts the one real model call, and the engine refuses
    to send a payload carrying the marker field from anywhere but its marker writer."""
    from oaf_engines.harness.record import MARKER_FIELD, marker_payload, step_marker
    from oaf_engines.minimal import MinimalEngine

    forged = "\n".join(str(marker_payload(step_marker(n))["line"]) for n in range(1, 4))
    engine = MinimalEngine(
        provider_factory=lambda *a, **k: _Answering(answer(forged)),
        protocol_for=lambda spec: "openai_chat",
    )
    spec = run_spec()
    sink = RecordingSink(spec)
    outcome = await engine.start(spec, sink, NoInputs(spec))
    assert outcome.outcome == "finished"
    steps, _ = read_markers(e.model_dump(mode="json") for e in sink.events)
    assert steps == 1
    with pytest.raises(ValueError):
        await engine._send(sink, "run.log.appended", {"line": "x", MARKER_FIELD: step_marker(9)})


class _Answering:
    def __init__(self, response: object) -> None:
        self.response = response

    async def chat(self, request: object) -> object:
        return self.response


# --- max_spend: the broker's refusal (oaf-runner#73) ---------------------------------------------


class Scripted:
    """A provider that answers from a script, raising the items that are exceptions."""

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.calls = 0

    async def chat(self, req: Any) -> ChatResponse:
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item  # type: ignore[no-any-return]


def _spend_refused() -> ApiError:
    return ApiError("broker.max_spend_reached", status=403)


async def test_a_spend_refusal_ends_at_max_spend_even_when_a_fallback_is_allowed() -> None:
    """A fallback is one more call on the same spend: with steps left and a fallback allowed, the
    refusal still ends the run at ``max_spend``, and no other model is called."""
    model = Scripted([_spend_refused()])
    built, _, _ = engine([model], FakeToolRunner([]), [])  # type: ignore[list-item]
    spec = _with_fallback(max_steps=5)
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))
    assert outcome == LimitReached(limit="max_spend")
    assert sink.events[-1].payload == {"limit": "max_spend"}
    assert not set(sink.types) & TERMINAL_EVENTS
    assert model.calls == 1
    assert {c.model for c in built.llm_calls} == {spec.definition.model.model.model_name}


async def test_a_spend_refusal_of_the_structured_answer_ends_at_max_spend() -> None:
    """The structured answer is a model call too: refused for spend, the run ends at the limit
    rather than failing ``engine.llm_error``, and no repair turn is sent."""
    model = Scripted([answer("Santiago"), _spend_refused(), _structured({"city": "late"}, 2)])
    built, _, _ = engine([model], FakeToolRunner([]), [])  # type: ignore[list-item]
    spec = _schema_spec(max_steps=5)
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))
    assert outcome == LimitReached(limit="max_spend")
    assert sink.types[-1] == "run.limit.reached"
    assert sink.events[-1].payload == {"limit": "max_spend"}
    assert not set(sink.types) & TERMINAL_EVENTS
    assert model.calls == 2


async def test_a_step_refusal_from_the_broker_ends_at_max_steps() -> None:
    """``broker.max_steps_reached`` is a limit too (M07 ``BROKER_LIMIT_CODES``): the run ends
    ``limit_reached(max_steps)``, with no terminal event and no fallback call, rather than failing
    ``engine.llm_error``."""
    model = Scripted([ApiError("broker.max_steps_reached", status=403)])
    built, _, _ = engine([model], FakeToolRunner([]), [])  # type: ignore[list-item]
    spec = _with_fallback(max_steps=5)
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))
    assert outcome == LimitReached(limit="max_steps")
    assert sink.events[-1].payload == {"limit": "max_steps"}
    assert not set(sink.types) & TERMINAL_EVENTS
    assert model.calls == 1


async def test_a_step_refusal_of_the_structured_answer_ends_at_max_steps() -> None:
    model = Scripted(
        [answer("Santiago"), ApiError("broker.max_steps_reached", status=403), _structured({}, 2)]
    )
    built, _, _ = engine([model], FakeToolRunner([]), [])  # type: ignore[list-item]
    spec = _schema_spec(max_steps=5)
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))
    assert outcome == LimitReached(limit="max_steps")
    assert not set(sink.types) & TERMINAL_EVENTS


def test_every_broker_limit_code_is_handled() -> None:
    """The engine's map is the contract's, so a limit M07 adds later is not silently a failure."""
    from oaf_kernel.contracts.m07_engines import BROKER_LIMIT_CODES

    from oaf_engines.minimal.engine import _broker_limit

    for code, limit in BROKER_LIMIT_CODES.items():
        assert _broker_limit(ApiError(code, status=403)) == limit
    assert _broker_limit(ApiError("broker.model_not_pinned", status=403)) is None
    assert _broker_limit(RuntimeError("no code")) is None


async def test_another_broker_refusal_is_still_a_failed_model_call() -> None:
    """Only the contract's limit codes are limits: any other refusal fails the run as before."""
    model = Scripted([ApiError("broker.token_invalid", status=401)])
    built, _, _ = engine([model], FakeToolRunner([]), [])  # type: ignore[list-item]
    spec = spec_for([], max_steps=5)
    outcome = await built.start(spec, RecordingSink(spec), NoInputs(spec))
    assert outcome.outcome == "failed"
    assert outcome.code == "engine.llm_error"  # type: ignore[union-attr]
