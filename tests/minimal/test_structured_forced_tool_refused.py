# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A model that refuses a forced tool call still gives a structured answer
(OpenAgenticFramework#628).

Anthropic's Sonnet 5.5, Opus 5.5 and Fable 5.1 and later answer a forced ``tool_choice`` with a 400:
``tool_choice: type 'tool' and 'any' are not supported for this model.`` The engine always asked
for the structured answer as a forced tool call (the box knows no model capabilities), so every
agent with an output schema on one of those models failed ``engine.llm_error`` on its last step.
On the beta tester, run 01a238d7-b805 (Anthropic Sonnet 5.5 through OpenRouter) failed that
way, and the builder dropped the agent's output schema to get past it.

The engine now asks once more with the schema sent natively (``response_schema``), which both
kernel adapters send as the provider's JSON-schema mode. Any other refusal is reported as before.
"""

from typing import Any

from oaf_kernel.contracts.m07_engines import LimitReached
from oaf_kernel.errors import ApiError
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.providers import ChatResponse, Message, TextPart
from oaf_kernel.providers.types import ForceTool

from tests.minimal.conftest import NoInputs, RecordingSink, answer
from tests.minimal.planted import engine, spec_for

SCHEMA = {
    "type": "object",
    "properties": {"topic": {"type": "string"}},
    "required": ["topic"],
    "additionalProperties": False,
}
#: The refusal exactly as the kernel adapter raised it on the tester (``provider_message`` is the
#: provider's own words, kept for a 4xx).
REFUSED_MESSAGE = "tool_choice: type 'tool' and 'any' are not supported for this model."


def _forced_tool_refused() -> ApiError:
    return ApiError(
        "request.validation",
        status=400,
        details={"provider_status": 400, "provider_message": REFUSED_MESSAGE},
    )


def _json_text(text: str) -> ChatResponse:
    return ChatResponse(
        answered_model="fixture-engine-chat",
        message=Message(role="assistant", parts=[TextPart(text=text)]),
        stop_reason="end",
        input_tokens=4,
        output_tokens=2,
    )


class RefusesForcedTools:
    """Answers ``answers`` in order, but refuses any request that forces a tool, as these models
    do. Every request is kept."""

    def __init__(self, answers: list[ChatResponse], refusal: ApiError | None = None) -> None:
        self.answers = list(answers)
        self.refusal = refusal or _forced_tool_refused()
        self.requests: list[Any] = []

    async def chat(self, req: Any) -> ChatResponse:
        self.requests.append(req)
        if isinstance(req.tool_choice, ForceTool):
            raise self.refusal
        return self.answers.pop(0)


def _schema_spec(max_steps: int) -> Any:
    spec = spec_for([], max_steps=max_steps)
    return spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"output_schema": SCHEMA})}
    )


async def test_a_refused_forced_tool_is_asked_again_with_the_schema_sent_natively() -> None:
    provider = RefusesForcedTools([answer("Security"), _json_text('{"topic": "Security"}')])
    built, _, _ = engine([provider], FakeToolRunner([]), [])  # type: ignore[list-item]
    spec = _schema_spec(max_steps=5)
    outcome = await built.start(spec, RecordingSink(spec), NoInputs(spec))

    assert outcome.outcome == "finished", outcome
    assert outcome.output == {"data": {"topic": "Security"}}  # type: ignore[union-attr]
    assert len(provider.requests) == 3
    forced, native = provider.requests[1], provider.requests[2]
    assert isinstance(forced.tool_choice, ForceTool)
    assert forced.response_schema is None
    assert native.tool_choice == "auto"
    assert native.response_schema == SCHEMA
    assert [t.name for t in native.tools] == [t.name for t in provider.requests[0].tools]


async def test_the_native_retry_is_a_step_and_is_not_made_with_no_step_left() -> None:
    """The refused call reached the model's provider and was a step; with no step left for the
    native call, the run stops at the limit and no third request is sent."""
    provider = RefusesForcedTools([answer("Security"), _json_text('{"topic": "Security"}')])
    built, _, _ = engine([provider], FakeToolRunner([]), [])  # type: ignore[list-item]
    spec = _schema_spec(max_steps=2)
    outcome = await built.start(spec, RecordingSink(spec), NoInputs(spec))

    assert outcome == LimitReached(limit="max_steps")
    assert len(provider.requests) == 2


async def test_any_other_refusal_of_the_structured_call_fails_as_before() -> None:
    """A 400 about something else is not retried: one structured request, ``engine.llm_error``."""
    other = ApiError(
        "request.validation",
        status=400,
        details={"provider_status": 400, "provider_message": "max_tokens: too large"},
    )
    provider = RefusesForcedTools([answer("Security")], refusal=other)
    built, _, _ = engine([provider], FakeToolRunner([]), [])  # type: ignore[list-item]
    spec = _schema_spec(max_steps=5)
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))

    assert outcome.outcome == "failed"
    assert outcome.code == "engine.llm_error"  # type: ignore[union-attr]
    assert len(provider.requests) == 2


async def test_a_different_tool_choice_refusal_is_not_retried() -> None:
    """Only the refusal of a forced tool call retries natively: another 400 that mentions
    ``tool_choice`` is a different fault, so one structured request and ``engine.llm_error``."""
    other = ApiError(
        "request.validation",
        status=400,
        details={"provider_status": 400, "provider_message": "tool_choice: unknown tool name"},
    )
    provider = RefusesForcedTools([answer("Security")], refusal=other)
    built, _, _ = engine([provider], FakeToolRunner([]), [])  # type: ignore[list-item]
    spec = _schema_spec(max_steps=5)
    outcome = await built.start(spec, RecordingSink(spec), NoInputs(spec))

    assert outcome.outcome == "failed"
    assert outcome.code == "engine.llm_error"  # type: ignore[union-attr]
    assert len(provider.requests) == 2
