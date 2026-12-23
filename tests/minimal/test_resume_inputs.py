# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A resumed long-lived run takes up where its earlier boxes stopped (OpenAgenticFramework#76).

Measured on one live assistant build: the run was resumed 41 times, once per approval, and every
box answered inputs 1 to 4 again before stopping at the next approval. Input 5, the person's next
message, was never reached, and the run spent its 200 model calls going round. The source a fresh
box reads from starts at ``after_seq=0``, so what a box skips has to come from the run's record.
"""

from typing import Any

import pytest
from oaf_kernel.contracts.m07_engines import SnapshotRef
from oaf_kernel.errors import ApiError
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.fakes.m07_engines import FakeInputSource
from oaf_kernel.providers import TextPart
from oaf_kernel.providers.fake import FakeLLMProvider

from oaf_engines.harness.record import (
    RECORD_UNREADABLE,
    RunRecord,
    read_input_steps,
    read_inputs_done,
)
from tests.minimal.conftest import RecordingSink, answer
from tests.minimal.planted import engine, spec_for

SNAPSHOT = SnapshotRef(snapshot_id="snap_0190c0de00007000800000000000004e")


def _long_lived(spec):
    definition = spec.definition.model_copy(update={"long_lived": True})
    return spec.model_copy(update={"definition": definition})


def _accepted(seq: int) -> dict[str, Any]:
    return {"type": "run.input.accepted", "payload": {"seq": seq}}


def _event(kind: str) -> dict[str, Any]:
    return {"type": kind, "payload": {}}


# --- what the record says ------------------------------------------------------------------------


def test_a_run_that_never_accepted_an_input_has_answered_none():
    assert read_inputs_done([_event("run.engine.started")]) == 0


def test_the_input_a_box_stopped_in_is_owed_again():
    # The #76 shape: inputs 1-4 accepted, then a write asked a person and the box was stopped.
    events = [
        _accepted(1),
        _accepted(2),
        _accepted(3),
        _accepted(4),
        _event("run.pending_action.created"),
        _event("run.run.waiting"),
    ]
    assert read_inputs_done(events) == 3


def test_the_last_accepted_input_is_answered_once_its_output_is_recorded():
    events = [_accepted(1), _accepted(2), _event("run.output.produced")]
    assert read_inputs_done(events) == 2


def test_a_pause_does_not_prove_the_last_input_was_answered():
    """oaf-engines#28: the pause can be written while an accepted input is still unanswered, and
    counting it as an answer lost that input."""
    events = [_accepted(1), _event("run.output.produced"), _accepted(2), _event("run.run.paused")]
    assert read_inputs_done(events) == 1


def test_an_older_inputs_output_does_not_answer_the_last_one():
    # An early box re-answered input 1 after input 2 was interrupted.
    events = [_accepted(1), _accepted(2), _accepted(1), _event("run.output.produced")]
    assert read_inputs_done(events) == 1


def test_an_acceptance_after_the_pause_is_in_progress_again():
    events = [_accepted(1), _event("run.run.paused"), _accepted(2)]
    assert read_inputs_done(events) == 1


def test_a_box_that_replayed_old_inputs_does_not_move_the_count_back():
    # Runs recorded before this fix re-accepted 1..4 on every box; the highest seq still decides.
    events = [
        _accepted(1),
        _accepted(2),
        _accepted(3),
        _event("run.run.waiting"),
        _accepted(1),
        _accepted(2),
    ]
    assert read_inputs_done(events) == 2


@pytest.mark.parametrize("seq", [None, "3", 0, -1, 2.0, True])
def test_an_unreadable_seq_is_refused_rather_than_guessed(seq):
    with pytest.raises(ApiError) as caught:
        read_inputs_done([{"type": "run.input.accepted", "payload": {"seq": seq}}])
    assert caught.value.code == RECORD_UNREADABLE


# --- what the engine does with it ----------------------------------------------------------------


async def _resume(done: int, provider: FakeLLMProvider, seqs=(1, 2, 3, 4, 5)):
    built, _, _ = engine([provider], FakeToolRunner([]), [])

    async def recorded(spec: Any) -> RunRecord:
        return RunRecord(inputs_done=done)

    built._recover = recorded
    spec = _long_lived(spec_for([]))
    sink = RecordingSink(spec)
    inputs = FakeInputSource(spec.fencing, [{"message": f"input {n}"} for n in seqs])
    outcome = await built.resume(spec, SNAPSHOT, sink, inputs)
    accepted = [e.payload["seq"] for e in sink.events if e.type == "run.input.accepted"]
    asked = [
        " ".join(p.text for p in r.chat.messages[-1].parts if isinstance(p, TextPart))
        for r in provider.requests
    ]
    return outcome, accepted, asked


async def test_a_resumed_box_does_not_answer_what_earlier_boxes_answered():
    provider = FakeLLMProvider([answer("four again"), answer("five")])
    outcome, accepted, asked = await _resume(3, provider)
    assert outcome.outcome == "finished"
    assert accepted == [4, 5]
    assert asked == ["input 4", "input 5"]


async def test_a_resumed_box_with_nothing_answered_takes_every_input_and_the_runs_own():
    # The control: the record says nothing was answered, so the run's own input goes with input 1
    # exactly as on a first start.
    provider = FakeLLMProvider([answer(str(n)) for n in range(1, 6)])
    outcome, accepted, asked = await _resume(0, provider)
    assert accepted == [1, 2, 3, 4, 5]
    assert "input 1" in asked[0] and "What is 2+2?" in " ".join(
        p.text for p in provider.requests[0].chat.messages[-1].parts if isinstance(p, TextPart)
    )


async def test_the_runs_own_input_is_not_sent_again_once_input_1_was_answered():
    provider = FakeLLMProvider([answer("five")])
    _, accepted, asked = await _resume(4, provider)
    assert accepted == [5]
    assert asked == ["input 5"]
    assert "What is 2+2?" not in " ".join(
        p.text
        for r in provider.requests
        for p in r.chat.messages[-1].parts
        if isinstance(p, TextPart)
    )


# --- oaf-runner#94: a long-lived run's max_steps is per input ------------------------------------


def _received(seq: int) -> dict[str, Any]:
    return {"type": "run.input.received", "payload": {"seq": seq}}


def _called() -> dict[str, Any]:
    return {"type": "run.llm_call.started", "payload": {}}


def test_the_input_steps_count_from_the_acceptance_that_started_the_input():
    events = [
        _called(),  # before any input: the run's, not an input's
        _accepted(2),  # accepted before it was queued: starts nothing
        _received(1),
        _received(2),
        _accepted(1),
        _called(),
        _called(),
        _accepted(2),
        _called(),
        _accepted(2),  # a resumed box retaking input 2: no new start
        _accepted(1),  # smaller: nothing
        _called(),
    ]
    assert read_input_steps(events) == (2, 2)
    assert read_input_steps([_called(), _accepted(1)]) == (0, 0)  # never queued: no input


def _limited(spec, max_steps: int):
    return spec.model_copy(
        update={"limits": spec.limits.model_copy(update={"max_steps": max_steps})}
    )


async def test_a_long_lived_run_gets_max_steps_for_each_input():
    """One step per input, three inputs: all three answered. Counted per run, the second input
    would end the run at ``limit_reached(max_steps)``."""
    provider = FakeLLMProvider([answer(str(n)) for n in range(1, 4)])
    built, _, _ = engine([provider], FakeToolRunner([]), [])

    async def recorded(spec: Any) -> RunRecord:
        return RunRecord()  # a first box: nothing spent, nothing accepted

    built._recover = recorded
    spec = _limited(_long_lived(spec_for([])), 1)
    sink = RecordingSink(spec)
    inputs = FakeInputSource(spec.fencing, [{"message": f"input {n}"} for n in (1, 2, 3)])
    outcome = await built.resume(spec, SNAPSHOT, sink, inputs)
    assert outcome.outcome == "finished", outcome
    assert len(provider.requests) == 3


async def test_a_resumed_box_continues_the_inputs_budget_not_a_fresh_one():
    """A box resumed in the middle of input 2, which has spent its one step, gets no call for it;
    a fresh count would have made one."""
    provider = FakeLLMProvider([answer("again")])
    built, _, _ = engine([provider], FakeToolRunner([]), [])

    async def recorded(spec: Any) -> RunRecord:
        return RunRecord(steps=5, inputs_done=1, current_input=2, input_steps=1)

    built._recover = recorded
    spec = _limited(_long_lived(spec_for([])), 1)
    sink = RecordingSink(spec)
    inputs = FakeInputSource(spec.fencing, [{"message": f"input {n}"} for n in (1, 2)])
    outcome = await built.resume(spec, SNAPSHOT, sink, inputs)
    assert provider.requests == []
    assert outcome.outcome != "finished"


async def test_a_resumed_box_answers_each_input_it_takes_with_its_own_output():
    """oaf-orchestrator#152: a resumed box, like a first one, finishes each input it takes with
    a ``run.output.produced`` before reading the next, and sends none for inputs earlier boxes
    answered."""
    provider = FakeLLMProvider([answer("four"), answer("five")])
    built, _, _ = engine([provider], FakeToolRunner([]), [])

    async def recorded(spec: Any) -> RunRecord:
        return RunRecord(inputs_done=3)

    built._recover = recorded
    spec = _long_lived(spec_for([]))
    sink = RecordingSink(spec)
    inputs = FakeInputSource(spec.fencing, [{"message": f"input {n}"} for n in (1, 2, 3, 4, 5)])
    outcome = await built.resume(spec, SNAPSHOT, sink, inputs)
    assert outcome.outcome == "finished"
    order = [t for t in sink.types if t in ("run.input.accepted", "run.output.produced")]
    assert order[:4] == ["run.input.accepted", "run.output.produced"] * 2, order
    answers = [e.payload.get("answer") for e in sink.events if e.type == "run.output.produced"]
    assert answers[:2] == ["four", "five"]
