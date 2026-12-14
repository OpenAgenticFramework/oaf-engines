# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""An answer cut off at the model's output limit is never a run's successful output (#17).

Measured: an agent asked for a 3,500 row CSV stopped at about 1,550 rows and the run succeeded, so
the workflow after it took half a file for a whole one.
"""

from typing import Any

import pytest
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.fakes.m07_engines import FakeInputSource
from oaf_kernel.providers import ChatResponse, Message, ToolCallPart
from oaf_kernel.providers.fake import FakeLLMProvider
from oaf_kernel.providers.structured import STRUCTURED_TOOL_NAME

from oaf_engines.minimal.engine import _CUT_OFF
from tests.minimal.conftest import NoInputs, RecordingSink, answer
from tests.minimal.planted import engine, spec_for

pytestmark = pytest.mark.anyio

SCHEMA = {
    "type": "object",
    "properties": {"rows": {"type": "array", "items": {"type": "string"}}},
    "required": ["rows"],
}


def _cut(response: ChatResponse) -> ChatResponse:
    return response.model_copy(update={"stop_reason": "max_tokens"})


def _structured(rows: list[str]) -> ChatResponse:
    call = ToolCallPart(id="call_1", name=STRUCTURED_TOOL_NAME, arguments={"rows": rows})
    return ChatResponse(
        answered_model="fixture-engine-chat",
        message=Message(role="assistant", parts=[call]),
        stop_reason="tool_call",
        input_tokens=4,
        output_tokens=2,
    )


async def _run(
    *script: ChatResponse, inputs: int = 0, **definition: Any
) -> tuple[Any, RecordingSink]:
    built, _, _ = engine([FakeLLMProvider(list(script))], FakeToolRunner([]), [])
    spec = spec_for([])
    spec = spec.model_copy(update={"definition": spec.definition.model_copy(update=definition)})
    sink = RecordingSink(spec)
    queue = (
        FakeInputSource(spec.fencing, [{"message": f"input {n}"} for n in range(1, inputs + 1)])
        if inputs
        else NoInputs(spec)
    )
    return await built.start(spec, sink, queue), sink


def _said(sink: RecordingSink) -> int:
    return sum(_CUT_OFF in str(e.payload) for e in sink.events if e.type != "run.engine.failed")


async def test_an_answer_cut_off_at_the_output_limit_fails_the_run() -> None:
    outcome, sink = await _run(_cut(answer("id,name\n1,a\n2,b")))
    assert (outcome.outcome, outcome.code) == ("failed", "engine.gave_up")
    assert outcome.message == _CUT_OFF
    assert "run.output.produced" not in sink.types
    assert sink.types[-1] == "run.engine.failed"
    assert _said(sink) == 1


async def test_a_complete_answer_still_finishes() -> None:
    outcome, sink = await _run(answer("id,name\n1,a\n2,b"))
    assert outcome.outcome == "finished"
    assert outcome.output == {"answer": "id,name\n1,a\n2,b"}
    assert _said(sink) == 0


async def test_a_conversation_goes_on_after_a_cut_off_reply_and_says_so() -> None:
    """The person is there to read it and ask for the rest, so the conversation is not ended."""
    outcome, sink = await _run(_cut(answer("half")), answer("whole"), inputs=2, long_lived=True)
    assert outcome.outcome == "finished"
    assert outcome.output == {"answer": "whole"}
    assert _said(sink) == 1


async def test_a_structured_answer_cut_off_fails_even_when_its_start_matches_the_schema() -> None:
    outcome, sink = await _run(answer("draft"), _cut(_structured(["a"])), output_schema=SCHEMA)
    assert (outcome.outcome, outcome.code) == ("failed", "engine.gave_up")
    assert outcome.message == _CUT_OFF
    assert "run.output.produced" not in sink.types


async def test_a_structured_answer_is_judged_on_itself_not_on_the_draft_before_it() -> None:
    outcome, sink = await _run(_cut(answer("draft")), _structured(["a"]), output_schema=SCHEMA)
    assert outcome.outcome == "finished"
    assert outcome.output == {"data": {"rows": ["a"]}}
    assert _said(sink) == 0


async def test_a_closed_conversations_structured_result_is_not_taken_cut_off() -> None:
    """The structured result is asked for once, after the conversation has closed: nobody is left
    to ask for the rest, and what reads it is a program."""
    outcome, sink = await _run(
        answer("one"),
        answer("two"),
        _cut(_structured(["a"])),
        inputs=2,
        long_lived=True,
        output_schema=SCHEMA,
    )
    assert (outcome.outcome, outcome.code, outcome.message) == (
        "failed",
        "engine.gave_up",
        _CUT_OFF,
    )
    assert [e.payload["seq"] for e in sink.events if e.type == "run.input.accepted"] == [1, 2]
