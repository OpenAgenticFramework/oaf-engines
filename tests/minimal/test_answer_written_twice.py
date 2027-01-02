# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A model that writes its whole answer twice is heard once (#90).

Measured on a live install: 4 of 92 assistant answers held the full text and then the full text
again, in the run's own ``run.output.produced``.
"""

import pytest
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.providers import ChatResponse, Message, TextPart
from oaf_kernel.providers.fake import FakeLLMProvider

from tests.minimal.conftest import NoInputs, RecordingSink, answer
from tests.minimal.planted import engine, spec_for

pytestmark = pytest.mark.anyio

SAID = "The agent now reads both sites. Publish it when you are ready."


async def _answered(response: ChatResponse) -> tuple[str, list[str]]:
    built, _, _ = engine([FakeLLMProvider([response])], FakeToolRunner([]), [])
    spec = spec_for([])
    sink = RecordingSink(spec)
    await built.start(spec, sink, NoInputs(spec))
    (produced,) = [e.payload for e in sink.events if e.type == "run.output.produced"]
    return produced["answer"], [str(e.payload) for e in sink.events if "twice" in str(e.payload)]


@pytest.mark.parametrize("between", ["", " ", "\n", "\n\n", "\n \n\n"])
async def test_an_answer_written_twice_is_sent_once_and_the_run_says_so(between: str) -> None:
    said, notes = await _answered(answer(SAID + between + SAID))
    assert said == SAID
    assert len(notes) == 1


async def test_two_copies_in_two_text_parts_are_one_answer() -> None:
    twice = answer(SAID).model_copy(
        update={
            "message": Message(role="assistant", parts=[TextPart(text=SAID), TextPart(text=SAID)])
        }
    )
    assert (await _answered(twice))[0] == SAID


@pytest.mark.parametrize(
    "text",
    [
        SAID,
        f"{SAID}\n\n{SAID[:-1]}!",  # not an exact copy
        f"{SAID}\n\nAgain: {SAID}",  # words between them
        f"{SAID}\n{SAID}\n{SAID}",  # three: not one answer written twice
        "\n".join([SAID] * 4),  # a repeat somebody may have asked for
        "\n".join([SAID] * 6),
        "-" * 200,
        "ab, " * 60 + "ab,",
        "no, no",
        "Ha ha! Ha ha!",
    ],
)
async def test_any_other_answer_is_left_as_it_is(text: str) -> None:
    assert await _answered(answer(text)) == (text, [])
