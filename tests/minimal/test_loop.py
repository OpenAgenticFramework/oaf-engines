# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The minimal engine's core loop (P3-5): prompt → model → tool calls → model … until an answer.

Rule 3 (a failed tool call goes back to the agent and the run goes on), any provider through the
broker, every optional event, write/act calls through the ledger with M09's key, and the structured
answer with its one repair turn.
"""

import json

import pytest
from oaf_kernel.contracts.m07_engines import OPTIONAL_EVENTS
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.providers import ToolCallPart, ToolResultPart
from oaf_kernel.providers.fake import FakeLLMProvider

from tests.fixtures import OTHER_PROVIDER, PROVIDER
from tests.minimal.conftest import NoInputs, RecordingSink, answer
from tests.minimal.planted import calls, descriptor, engine, spec_for


def _tool_results(provider: FakeLLMProvider) -> list[ToolResultPart]:
    """Every tool result the model was shown, across all its requests, last request wins."""
    last = provider.requests[-1].chat
    assert last is not None
    return [p for m in last.messages for p in m.parts if isinstance(p, ToolResultPart)]


async def test_failing_tool_call_returned_to_agent_which_retries_or_picks_another_tool_and_succeeds() -> (  # noqa: E501
    None
):
    """Rule 3, both ways an agent recovers. The failed call's error reaches the model as a tool
    result marked as an error and naming the code; the agent then (a) retries the same tool with
    another input, or (b) picks another tool, and in both runs the call succeeds and the run
    finishes with no ``run.engine.failed``."""
    lookup, other = descriptor("tool.lookup"), descriptor("tool.lookup_elsewhere")

    # (a) the same tool again, with an input that works
    runner = FakeToolRunner([lookup, other])
    runner.script_result("tool.lookup", output={"found": "yes"})
    runner.script_result("tool.lookup", error="tool.input_invalid", input_match={"q": "bad"})
    provider = FakeLLMProvider(
        [
            calls("tool.lookup", {"q": "bad"}, 1),
            calls("tool.lookup", {"q": "good"}, 2),
            answer("found it"),
        ]
    )
    built, _, _ = engine([provider], runner, [lookup, other])  # type: ignore[list-item]
    spec = spec_for([lookup, other])
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))
    assert outcome.outcome == "finished"
    assert "run.engine.failed" not in sink.types
    first, second = built.returned_to_agent
    assert first.error is not None and first.error.code == "tool.input_invalid"
    assert second.error is None and second.output == {"found": "yes"}
    shown = _tool_results(provider)
    assert [r.is_error for r in shown] == [True, False]
    assert json.loads(shown[0].content)["error"]["code"] == "tool.input_invalid"
    assert [c.input for c in runner.calls] == [{"q": "bad"}, {"q": "good"}]

    # (b) another tool
    runner = FakeToolRunner([lookup, other])
    runner.script_result("tool.lookup", error="tool.not_found")
    runner.script_result("tool.lookup_elsewhere", output={"found": "there"})
    provider = FakeLLMProvider(
        [calls("tool.lookup", n=1), calls("tool.lookup_elsewhere", n=2), answer("found it")]
    )
    built, _, _ = engine([provider], runner, [lookup, other])  # type: ignore[list-item]
    spec = spec_for([lookup, other])
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))
    assert outcome.outcome == "finished"
    assert [c.tool_id for c in runner.calls] == ["tool.lookup", "tool.lookup_elsewhere"]
    assert [r.error is None for r in built.returned_to_agent] == [False, True]
    assert "run.engine.failed" not in sink.types


async def test_same_agent_runs_on_two_different_providers() -> None:
    """Any configured provider: the same definition on two providers speaking two different
    protocols gives the same final output, each adapter is built for its own protocol against its
    own broker route with the broker token, and each ``run.llm_call.completed`` names the provider
    that answered it."""
    lookup = descriptor("tool.lookup")
    outputs, providers_named = [], []
    builds = []
    for provider_id, protocol in (
        (PROVIDER, "openai_chat"),
        (OTHER_PROVIDER, "anthropic_messages"),
    ):
        runner = FakeToolRunner([lookup])
        runner.script_result("tool.lookup", output={"found": "yes"})
        provider = FakeLLMProvider([calls("tool.lookup"), answer("the same answer")])
        built, factory, _ = engine(
            [provider],  # type: ignore[list-item]
            runner,
            [lookup],
            protocols=[protocol],
        )
        spec = spec_for([lookup], provider_id=provider_id)
        sink = RecordingSink(spec)
        outcome = await built.start(spec, sink, NoInputs(spec))
        assert outcome.outcome == "finished"
        outputs.append(outcome.output)  # type: ignore[union-attr]
        traced = [e.payload for e in sink.events if e.type == "run.llm_call.completed"]
        assert len(traced) == 2
        providers_named.append({p["provider"] for p in traced})
        builds.extend(factory.builds)
        assert all(b.credential == spec.broker_token for b in factory.builds)
        assert all(b.base_url == spec.routes[0].base_url for b in factory.builds)
    assert outputs[0] == outputs[1] == {"answer": "the same answer"}
    assert providers_named == [{PROVIDER}, {OTHER_PROVIDER}]
    assert [b.protocol for b in builds] == ["openai_chat", "anthropic_messages"]


async def test_every_optional_event_is_supplied_and_started_comes_before_completed() -> None:
    """M07: the minimal engine supplies every optional event, and ``minimal@0.4.0`` declares
    them all. A write/act call's ``completed`` names its ledger key."""
    send = descriptor("tool.send", "write_act")
    runner = FakeToolRunner([send])
    runner.script_result("tool.send", output={"sent": True})
    provider = FakeLLMProvider([calls("tool.send"), answer("sent")])
    built, _, ledger = engine([provider], runner, [send])  # type: ignore[list-item]
    spec = spec_for([send])
    sink = RecordingSink(spec)
    await built.start(spec, sink, NoInputs(spec))
    assert set(sink.types) & OPTIONAL_EVENTS == OPTIONAL_EVENTS
    assert sink.types.index("run.tool_call.started") < sink.types.index("run.tool_call.completed")
    completed = sink.payload_of("run.tool_call.completed")
    assert (
        completed["ledger_key"] == ledger.intents[0].run_id + ":" + ledger.intents[0].step_id + ":0"
    )


async def test_a_write_act_call_runs_with_m09s_key_and_a_read_call_never_reaches_the_ledger() -> (
    None
):
    """Rule 4: the write/act call is begun, executed with the key M09 answered as its idempotency
    key, and completed with its result; the read call beside it sends nothing to the ledger."""
    send = descriptor("tool.send", "write_act", accepts_idempotency_key=True)
    look = descriptor("tool.look")
    runner = FakeToolRunner([send, look])
    runner.script_result("tool.send", output={"sent": True})
    runner.script_result("tool.look", output={"seen": True})
    provider = FakeLLMProvider([calls("tool.look", n=1), calls("tool.send", n=2), answer("done")])
    built, _, ledger = engine([provider], runner, [send, look])  # type: ignore[list-item]
    spec = spec_for([send, look])
    await built.start(spec, RecordingSink(spec), NoInputs(spec))
    assert [i.tool.tool_id for i in ledger.intents] == ["tool.send"]
    key = ledger.completions[0][0]
    assert [c.idempotency_key for c in runner.calls] == [None, key]
    assert ledger.completions[0][2].state == "succeeded"
    assert ledger.completions[0][1] == spec.fencing


async def test_a_run_m09_already_marked_untrusted_is_not_marked_again() -> None:
    """Rule 7 asks for the *first* time a run reads outside content. A run M09 started already
    marked (a triggered start) gets no second marking; the control, a fresh run, gets one."""
    fetch = descriptor("tool.fetch", hosts=("planted.invalid",))
    for seen, expected in ((True, 0), (False, 1)):
        runner = FakeToolRunner([fetch])
        runner.script_result("tool.fetch", output={"page": "x"})
        provider = FakeLLMProvider([calls("tool.fetch"), answer("read")])
        built, _, _ = engine([provider], runner, [fetch])  # type: ignore[list-item]
        spec = spec_for([fetch]).model_copy(update={"untrusted_input_seen": seen})
        sink = RecordingSink(spec)
        await built.start(spec, sink, NoInputs(spec))
        assert sink.types.count("run.input.marked_untrusted") == expected


# --- structured output -----------------------------------------------------------------------

SCHEMA = {
    "type": "object",
    "properties": {"city": {"type": "string"}},
    "required": ["city"],
    "additionalProperties": False,
}


def _structured_answer(value: object, n: int = 9):  # type: ignore[no-untyped-def]
    from oaf_kernel.providers import ChatResponse, Message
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


async def test_an_output_schema_answer_comes_through_structured_and_lands_as_data() -> None:
    """ADR 0001 rule 4: an agent with an output schema answers through ``structured`` (here the
    forced tool mode), and the validated value is the run's ``data``."""
    provider = FakeLLMProvider([answer("Santiago"), _structured_answer({"city": "Santiago"})])
    built, _, _ = engine([provider], FakeToolRunner([]), [])  # type: ignore[list-item]
    spec = spec_for([])
    spec = spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"output_schema": SCHEMA})}
    )
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))
    assert outcome.outcome == "finished"
    assert outcome.output == {"data": {"city": "Santiago"}}  # type: ignore[union-attr]
    assert sink.payload_of("run.output.produced")["data"] == {"city": "Santiago"}
    forced = provider.requests[-1].chat
    assert forced is not None and forced.tool_choice is not None
    assert len(built.llm_calls) == 2


async def test_an_answer_that_misses_the_schema_after_one_repair_turn_is_output_invalid() -> None:
    """ADR 0001 rule 4: one repair turn, then ``engine.output_invalid``; exactly two structured
    calls reach the provider, never a third."""
    provider = FakeLLMProvider(
        [
            answer("somewhere"),
            _structured_answer({"town": "x"}, 1),
            _structured_answer({"town": "y"}, 2),
        ]
    )
    built, _, _ = engine([provider], FakeToolRunner([]), [])  # type: ignore[list-item]
    spec = spec_for([])
    spec = spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"output_schema": SCHEMA})}
    )
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))
    assert outcome.outcome == "failed"
    assert outcome.code == "engine.output_invalid"  # type: ignore[union-attr]
    assert len(provider.requests) == 3
    assert sink.types[-1] == "run.engine.failed"


async def test_a_pull_request_sits_beside_the_validated_data_and_never_inside_it() -> None:
    """``data`` is the value validated against the output schema. A pull request the run opened
    goes beside it, so a schema that forbids extra keys still holds for what is reported."""

    opener = descriptor("git.open_pull_request", "write_act")
    runner = FakeToolRunner([opener])
    runner.script_result(
        "git.open_pull_request", output={"number": 7, "url": "https://forge.invalid/pr/7"}
    )
    provider = FakeLLMProvider(
        [calls("git.open_pull_request"), answer("opened"), _structured_answer({"city": "x"})]
    )
    built, _, _ = engine([provider], runner, [opener])  # type: ignore[list-item]
    spec = spec_for([opener])
    spec = spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"output_schema": SCHEMA})}
    )
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))
    assert outcome.outcome == "finished"
    produced = sink.payload_of("run.output.produced")
    assert produced["data"] == {"city": "x"}
    assert produced["pull_request"]["number"] == 7
    assert outcome.output["data"] == {"city": "x"}  # type: ignore[union-attr]


async def test_data_is_exactly_the_validated_value_whatever_its_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An output schema of an array, a string or a number: ``data`` is that value as validated,
    never wrapped in an object the schema did not ask for. (A forced tool call can only carry an
    object, so the validated value is planted at the kernel's structured call, as a native-mode
    answer would bring it.)"""
    from oaf_kernel.providers import StructuredResponse

    from oaf_engines.minimal import engine as engine_module

    for value in (["a", "b"], "Santiago", 42):

        async def validated(chat, req, schema, *, native, value=value):  # type: ignore[no-untyped-def]
            response = await chat(req)
            return StructuredResponse(value=value, mode="native", responses=[response])

        monkeypatch.setattr(engine_module, "run_structured", validated)
        provider = FakeLLMProvider([answer("here"), answer("raw")])
        built, _, _ = engine([provider], FakeToolRunner([]), [])  # type: ignore[list-item]
        spec = spec_for([])
        spec = spec.model_copy(
            update={"definition": spec.definition.model_copy(update={"output_schema": SCHEMA})}
        )
        sink = RecordingSink(spec)
        outcome = await built.start(spec, sink, NoInputs(spec))
        assert outcome.outcome == "finished", value
        assert outcome.output == {"data": value}  # type: ignore[union-attr]
        assert sink.payload_of("run.output.produced")["data"] == value
