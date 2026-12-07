# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Long-lived runs (M07 rule 2; P3-5a): queued inputs one at a time, in ``seq`` order, each
accepted before any work on it."""

from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.fakes.m07_engines import FakeInputSource
from oaf_kernel.providers import TextPart
from oaf_kernel.providers.fake import FakeLLMProvider

from tests.minimal.conftest import NoInputs, RecordingSink, answer
from tests.minimal.planted import engine, spec_for


def _long_lived(spec, **update):
    definition = spec.definition.model_copy(update={"long_lived": True})
    return spec.model_copy(update={"definition": definition, **update})


async def test_long_lived_input_answered_in_sequence_number_order():
    provider = FakeLLMProvider([answer("one"), answer("two"), answer("three")])
    built, _, _ = engine([provider], FakeToolRunner([]), [])
    spec = _long_lived(spec_for([]))
    sink = RecordingSink(spec)
    inputs = FakeInputSource(spec.fencing, [{"message": f"input {n}"} for n in (1, 2, 3)])
    outcome = await built.start(spec, sink, inputs)

    assert outcome.outcome == "finished"
    accepted = [i for i, t in enumerate(sink.types) if t == "run.input.accepted"]
    assert [sink.events[i].payload["seq"] for i in accepted] == [1, 2, 3]
    # Each acceptance comes before the model call that works on it, and only one at a time.
    started = [i for i, t in enumerate(sink.types) if t == "run.llm_call.started"]
    assert accepted[0] < started[0] < accepted[1] < started[1] < accepted[2] < started[2]
    asked = [
        [p.text for p in r.chat.messages[-1].parts if isinstance(p, TextPart)]
        for r in provider.requests
    ]
    assert "input 1" in asked[0][-1] and "What is 2+2?" in asked[0][0]
    assert asked[1] == ["input 2"] and asked[2] == ["input 3"]
    # The conversation continues inside the run: the third call sees the first two answers.
    third = " ".join(
        p.text for m in provider.requests[2].chat.messages for p in m.parts if hasattr(p, "text")
    )
    assert "one" in third and "two" in third
    assert outcome.output == {"answer": "three"}  # type: ignore[union-attr]


async def test_long_lived_run_with_an_empty_queue_answers_its_own_input():
    provider = FakeLLMProvider([answer("four")])
    built, _, _ = engine([provider], FakeToolRunner([]), [])
    spec = _long_lived(spec_for([]))
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))
    assert outcome.outcome == "finished"
    assert "run.input.accepted" not in sink.types


async def test_a_one_shot_run_reads_no_queue():
    provider = FakeLLMProvider([answer("four")])
    built, _, _ = engine([provider], FakeToolRunner([]), [])
    spec = spec_for([])
    inputs = NoInputs(spec)
    await built.start(spec, RecordingSink(spec), inputs)
    assert inputs.reads == 0


class _SlowSource:
    """An open stream: input 1, a pause with nothing queued, input 2, then closed."""

    def __init__(self, pause: float) -> None:
        self.pause = pause
        self.handed = 0

    async def next(self):
        import asyncio

        from oaf_kernel.contracts.m07_engines import RunInput

        self.handed += 1
        if self.handed == 1:
            return RunInput(seq=1, payload={"message": "first"})
        if self.handed == 2:
            await asyncio.sleep(self.pause)  # momentarily empty: the stream is still open
            return RunInput(seq=2, payload={"message": "second"})
        return None  # closed


async def test_a_long_lived_run_waits_through_an_empty_queue_and_finishes_only_when_closed():
    provider = FakeLLMProvider([answer("one"), answer("two")])
    built, _, _ = engine([provider], FakeToolRunner([]), [])
    spec = _long_lived(spec_for([]))
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, _SlowSource(0.05))
    assert outcome.outcome == "finished"
    accepted = [e.payload["seq"] for e in sink.events if e.type == "run.input.accepted"]
    assert accepted == [1, 2]


async def test_a_stop_ends_the_wait_for_input():
    import asyncio

    provider = FakeLLMProvider([answer("one")])
    built, _, _ = engine([provider], FakeToolRunner([]), [])
    spec = _long_lived(spec_for([]))
    sink = RecordingSink(spec)
    running = asyncio.create_task(built.start(spec, sink, _SlowSource(30)))
    for _ in range(500):
        if "run.input.accepted" in sink.types and provider.requests:
            break
        await asyncio.sleep(0.002)
    await asyncio.sleep(0.01)
    assert not running.done()
    await built.stop("cancelled")
    outcome = await asyncio.wait_for(running, 2)
    assert outcome.outcome == "stopped"


async def test_each_input_is_answered_with_its_own_output_while_the_stream_is_open():
    """oaf-orchestrator#152: M9 calls a long-lived run idle only once every input it was sent is
    finished, and an input is finished by the ``run.output.produced`` after its acceptance. The
    engine sent one only when the stream closed, which an open conversation never does, so no
    assistant conversation was ever idle: no pause, no end of a completed onboarding, and two
    idle conversations held both workers. Each answer is reported as it is given, before the next
    input is read."""
    import asyncio

    provider = FakeLLMProvider([answer("one"), answer("two")])
    built, _, _ = engine([provider], FakeToolRunner([]), [])
    spec = _long_lived(spec_for([]))
    sink = RecordingSink(spec)
    running = asyncio.create_task(built.start(spec, sink, _SlowSource(30)))
    for _ in range(1000):
        if sink.types.count("run.output.produced") >= 1:
            break
        await asyncio.sleep(0.002)
    # Input 1 is answered and the stream is still open (input 2 is 30 s away): its answer is out.
    outputs = [e.payload for e in sink.events if e.type == "run.output.produced"]
    assert outputs and outputs[0]["answer"] == "one", sink.types
    accepted = sink.types.index("run.input.accepted")
    assert accepted < sink.types.index("run.output.produced")
    assert not running.done()
    await built.stop("cancelled")
    await asyncio.wait_for(running, 2)


async def test_every_input_has_one_answer_before_the_next_is_accepted():
    provider = FakeLLMProvider([answer("one"), answer("two"), answer("three")])
    built, _, _ = engine([provider], FakeToolRunner([]), [])
    spec = _long_lived(spec_for([]))
    sink = RecordingSink(spec)
    inputs = FakeInputSource(spec.fencing, [{"message": f"input {n}"} for n in (1, 2, 3)])
    outcome = await built.start(spec, sink, inputs)
    assert outcome.outcome == "finished"
    order = [t for t in sink.types if t in ("run.input.accepted", "run.output.produced")]
    # One answer per input, each before the next acceptance (the closing report, the run's output,
    # follows them).
    assert order[:6] == ["run.input.accepted", "run.output.produced"] * 3, order
    answers = [e.payload.get("answer") for e in sink.events if e.type == "run.output.produced"]
    assert answers[:3] == ["one", "two", "three"]


async def test_an_input_with_nothing_to_answer_is_still_finished():
    """Review of #152: M9 finishes the oldest open input at each output, so an accepted input
    with nothing in it must have its own output, or the next answer finishes it and the newest
    input stays open for ever."""
    provider = FakeLLMProvider([answer("one"), answer("two")])
    built, _, _ = engine([provider], FakeToolRunner([]), [])
    spec = _long_lived(spec_for([]))
    sink = RecordingSink(spec)
    inputs = FakeInputSource(spec.fencing, [{"message": "input 1"}, {}, {"message": "input 3"}])
    outcome = await built.start(spec, sink, inputs)
    assert outcome.outcome == "finished"
    order = [t for t in sink.types if t in ("run.input.accepted", "run.output.produced")]
    assert order[:6] == ["run.input.accepted", "run.output.produced"] * 3, order


async def test_a_schema_agents_per_input_output_carries_no_raw_answer():
    """Review of #152: nothing unvalidated reaches ``run.output.produced`` (M06, amended
    2026-11-25): a schema agent's input is finished with no ``answer``; only the closing report
    carries its validated ``data``."""
    from tests.minimal.test_loop import SCHEMA, _structured_answer

    provider = FakeLLMProvider(
        [answer("raw one"), answer("raw two"), _structured_answer({"city": "Santiago"})]
    )
    built, _, _ = engine([provider], FakeToolRunner([]), [])
    spec = _long_lived(spec_for([]))
    spec = spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"output_schema": SCHEMA})}
    )
    sink = RecordingSink(spec)
    inputs = FakeInputSource(spec.fencing, [{"message": "input 1"}, {"message": "input 2"}])
    outcome = await built.start(spec, sink, inputs)
    assert outcome.outcome == "finished"
    outputs = [e.payload for e in sink.events if e.type == "run.output.produced"]
    assert len(outputs) == 3
    assert all("answer" not in o for o in outputs), outputs
    assert outputs[-1]["data"] == {"city": "Santiago"}


async def test_a_long_lived_run_with_an_empty_start_input_sends_no_platform_turn():
    """OpenAgenticFramework#593 point 4 is a one-shot rule: a long-lived run whose start input is
    empty still waits for its first queued input, and that input is the first user turn."""
    provider = FakeLLMProvider([answer("hi")])
    built, _, _ = engine([provider], FakeToolRunner([]), [])
    spec = _long_lived(spec_for([]), task_input={})
    sink = RecordingSink(spec)
    inputs = FakeInputSource(spec.fencing, [{"message": "first"}])
    outcome = await built.start(spec, sink, inputs)
    assert outcome.outcome == "finished"
    users = [
        [p.text for p in m.parts if isinstance(p, TextPart)]
        for m in provider.requests[0].chat.messages
        if m.role == "user"
    ]
    assert users == [["first"]]
