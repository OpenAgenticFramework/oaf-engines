# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``run.llm_call.started`` before every model call (M07 section 2, oaf-kernel#176 and #178).

The minimal engine's descriptor says ``can_resume``, so the event is **required** of it before every
model call, whatever its optional events (``REQUIRED_WHEN_RESUMABLE``), and it is what a resumed box
counts its spent steps from (``harness.record``). Its payload is M09's closed schema, and M9 admits
it only when it names a model the frozen definition pins. The kernel's own conformance name for
this needs a fallback call, which is P3-5a's (``tests/conformance/conftest.py``); these tests hold
the part built here: every call the engine makes, the structured repair turn included.
"""

from oaf_kernel.contracts.m06_agents import pinned_models
from oaf_kernel.contracts.m07_engines import OPTIONAL_EVENTS
from oaf_kernel.contracts.m09_orchestrator import (
    LlmCallStartedPayload,
    llm_call_started_names_a_pinned_model,
)
from oaf_kernel.errors import ApiError
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.providers.fake import FakeLLMProvider

from oaf_engines.harness.record import read_markers
from tests.fixtures import MODEL_NAME, PROVIDER
from tests.minimal.conftest import NoInputs, RaisingProvider, RecordingSink, answer
from tests.minimal.planted import calls, descriptor, engine, spec_for
from tests.minimal.test_loop import SCHEMA, _structured_answer


def _started(sink: RecordingSink) -> list[int]:
    return [i for i, t in enumerate(sink.types) if t == "run.llm_call.started"]


async def test_every_model_call_is_preceded_by_its_started_event_whatever_the_optional_events() -> (
    None
):
    """A tool call, its follow-up, an answer, then the structured call and its repair turn: five
    model calls, five started events, each before its call's ``run.llm_call.completed`` and each a
    valid closed payload naming the pinned pair, numbered 1..5. With no optional events declared at
    all the started events are still sent."""
    lookup = descriptor("tool.lookup")
    for optional in (OPTIONAL_EVENTS, frozenset[str]()):
        runner = FakeToolRunner([lookup])
        runner.script_result("tool.lookup", output={"found": "yes"})
        provider = FakeLLMProvider(
            [
                calls("tool.lookup", {"q": "a"}, 1),
                answer("Santiago"),
                _structured_answer({"town": "x"}, 2),
                _structured_answer({"city": "Santiago"}, 3),
            ]
        )
        built, _, _ = engine(
            [provider],
            runner,
            [lookup],
            optional_events=optional,  # type: ignore[list-item]
        )
        spec = spec_for([lookup])
        spec = spec.model_copy(
            update={"definition": spec.definition.model_copy(update={"output_schema": SCHEMA})}
        )
        sink = RecordingSink(spec)
        outcome = await built.start(spec, sink, NoInputs(spec))
        assert outcome.outcome == "finished", outcome
        started = _started(sink)
        assert len(built.llm_calls) == 4
        assert len(started) == len(built.llm_calls), optional
        pinned = pinned_models(spec.definition)
        for n, index in enumerate(started, start=1):
            payload = sink.events[index].payload
            LlmCallStartedPayload.model_validate(payload)
            assert llm_call_started_names_a_pinned_model(payload, pinned)
            assert payload == {"provider": PROVIDER, "requested_model": MODEL_NAME, "step": n}
        completed = [i for i, t in enumerate(sink.types) if t == "run.llm_call.completed"]
        if "run.llm_call.completed" in optional:
            assert len(completed) == len(started)
            assert all(s < c for s, c in zip(started, completed, strict=True))
            assert all(c < s for c, s in zip(completed, started[1:], strict=False))
        else:
            assert completed == []


async def test_a_call_that_fails_was_still_announced_before_it_was_sent() -> None:
    """The event goes out **before** the request: a call that fails (or is in flight when a box
    dies) has its started event, so a later box counts it."""
    provider = RaisingProvider(ApiError("llm.provider_error", status=502))
    built, _, _ = engine([provider], FakeToolRunner([]), [])  # type: ignore[list-item]
    spec = spec_for([])
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))
    assert outcome.outcome == "failed"
    assert provider.calls == 1
    reported = [t for t in sink.types if t != "run.progress.reported"]
    assert reported == ["run.engine.started", "run.llm_call.started", "run.engine.failed"]


async def test_the_steps_a_box_spent_are_what_the_next_box_counts() -> None:
    """The record a resumed box reads is this box's own events: three model calls, three steps."""
    lookup = descriptor("tool.lookup")
    runner = FakeToolRunner([lookup])
    runner.script_result("tool.lookup", output={"found": "yes"})
    provider = FakeLLMProvider(
        [calls("tool.lookup", {"q": "a"}, 1), calls("tool.lookup", {"q": "b"}, 2), answer("ok")]
    )
    built, _, _ = engine([provider], runner, [lookup])  # type: ignore[list-item]
    spec = spec_for([lookup])
    sink = RecordingSink(spec)
    assert (await built.start(spec, sink, NoInputs(spec))).outcome == "finished"
    steps, _ = read_markers([e.model_dump(mode="json") for e in sink.events])
    assert steps == len(built.llm_calls) == 3
    # No old step marker is written any more: one record per call, never two.
    assert not any("oaf_marker" in e.payload for e in sink.events)
