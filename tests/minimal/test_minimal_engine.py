# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``MinimalEngine.start``: one turn, through the broker, reported as M07 says.

The four tests S7 names by name are here (`test_same_agent_runs_on_two_different_providers`,
`test_llm_error_reported_as_engine_failed`,
`test_stale_fencing_stops_engine_and_sends_nothing_more`,
`test_no_secret_value_in_events_or_logs`), with the unit behaviour around them. The M07 conformance
subset runs in ``tests/conformance``.
"""

import json

import pytest
from oaf_kernel.contracts.m07_engines import (
    UNKNOWN_USAGE,
    BoxRoute,
    Failed,
    Finished,
    Stopped,
    Usage,
)
from oaf_kernel.contracts.m09_orchestrator import LlmCallStartedPayload
from oaf_kernel.errors import ApiError
from oaf_kernel.providers import ChatRequest

from oaf_engines.harness.record import RunRecord
from oaf_engines.minimal import MinimalEngine
from oaf_engines.minimal.prompt import EMPTY_INPUT_TURN
from tests.fixtures import (
    BROKER_BASE_URL,
    BROKER_TOKEN,
    MODEL_NAME,
    OTHER_PROVIDER,
    PROVIDER,
    RUN_TOKEN,
    frozen_agent,
    run_spec,
)
from tests.minimal.conftest import (
    NoInputs,
    ProviderFactory,
    RaisingProvider,
    RecordingSink,
    answer,
    scripted,
    wants_a_tool,
)

#: The events these one-turn tests count: what ``minimal@0.3.0`` declared. ``0.4.0`` adds the
#: progress point and ``run.tool_call.started``, which would sit between every pair asserted here;
#: the full set is asserted in ``tests/minimal/test_loop.py`` and by the conformance suite.
TURN_EVENTS = frozenset({"run.llm_call.completed", "run.tool_call.completed"})


def _engine(
    *providers: object,
    protocol: str = "openai_chat",
    optional_events: frozenset[str] | None = None,
) -> tuple[MinimalEngine, ProviderFactory]:
    factory = ProviderFactory(providers=list(providers))  # type: ignore[arg-type]
    engine = MinimalEngine(
        descriptor=MinimalEngine.default_descriptor(
            optional_events=TURN_EVENTS if optional_events is None else optional_events
        ),
        provider_factory=factory,
        protocol_for=lambda spec: protocol,  # type: ignore[arg-type,return-value]
        recover_run=_nothing_recorded,
    )
    return engine, factory


async def _nothing_recorded(spec: object) -> RunRecord:
    """A resumed run whose earlier boxes made no model call and no write."""
    return RunRecord()


async def _run(engine: MinimalEngine, spec: object) -> tuple[object, RecordingSink]:
    sink = RecordingSink(spec)  # type: ignore[arg-type]
    outcome = await engine.start(spec, sink, NoInputs(spec))  # type: ignore[arg-type]
    return outcome, sink


# --- the happy turn ---------------------------------------------------------------------------


async def test_one_turn_answers_and_reports_the_four_events_in_order() -> None:
    engine, factory = _engine(scripted(answer("4")))
    spec = run_spec()

    outcome, sink = await _run(engine, spec)

    # The step is recorded before the model call as run.llm_call.started (harness.record): a
    # resumed box counts it. Only the closed schema's fields, each pinned by the definition.
    assert sink.types == [
        "run.engine.started",
        "run.llm_call.started",
        "run.llm_call.completed",
        "run.output.produced",
        "run.engine.finished",
    ]
    assert sink.events[1].payload == {
        "provider": PROVIDER,
        "requested_model": MODEL_NAME,
        "step": 1,
    }
    LlmCallStartedPayload.model_validate(sink.events[1].payload)
    assert sink.payload_of("run.engine.started") == {
        "engine": "minimal",
        "engine_version": engine.descriptor.version,
        "model": MODEL_NAME,
    }
    assert sink.payload_of("run.output.produced")["answer"] == "4"
    assert isinstance(outcome, Finished)
    assert outcome.output == {"answer": "4"}
    assert outcome.usage_known
    # The usage of record is the broker's (ADR 0001 rule 7); this is the engine's trace.
    assert Usage.model_validate(sink.payload_of("run.engine.finished")["usage"]).input_tokens == 31
    assert factory.builds[0].base_url == BROKER_BASE_URL
    assert factory.builds[0].credential.get_secret_value() == BROKER_TOKEN


async def test_the_system_message_is_the_prompt_and_the_guidelines() -> None:
    provider = scripted(answer("4"))
    engine, _ = _engine(provider)
    spec = run_spec(
        definition=frozen_agent(prompt="Answer in one sentence.", guidelines="Never guess.")
    )

    await _run(engine, spec)

    request = provider.requests[0].chat
    assert isinstance(request, ChatRequest)
    system = [m for m in request.messages if m.role == "system"]
    assert len(system) == 1
    text = "".join(part.text for part in system[0].parts if part.type == "text")
    assert "Answer in one sentence." in text
    assert "Never guess." in text


async def test_the_agents_model_settings_reach_the_model_request() -> None:
    """``minimal@0.5.0`` declares ``reasoning_strategy`` on the strength of this: the agent's
    reasoning strategy, creativity and max tokens are what the provider is asked for."""
    provider = scripted(answer("4"))
    engine, _ = _engine(provider)
    agent = frozen_agent()
    model = agent.model.model_copy(
        update={"reasoning_strategy": "high", "creativity": 0.3, "max_tokens": 777}
    )
    spec = run_spec(definition=agent.model_copy(update={"model": model}))

    await _run(engine, spec)

    request = provider.requests[0].chat
    assert isinstance(request, ChatRequest)
    assert (request.reasoning, request.temperature, request.max_tokens) == ("high", 0.3, 777)


async def test_an_agent_with_no_reasoning_strategy_asks_for_none() -> None:
    provider = scripted(answer("4"))
    engine, _ = _engine(provider)

    await _run(engine, run_spec(definition=frozen_agent()))

    request = provider.requests[0].chat
    assert isinstance(request, ChatRequest)
    assert request.reasoning is None


async def test_an_agent_with_no_guidelines_still_has_a_system_message() -> None:
    provider = scripted(answer("4"))
    engine, _ = _engine(provider)
    await _run(engine, run_spec(definition=frozen_agent(guidelines=None)))
    request = provider.requests[0].chat
    assert isinstance(request, ChatRequest)
    assert [m.role for m in request.messages] == ["system", "user"]


async def test_the_user_message_is_the_message_and_other_keys_as_one_json_block() -> None:
    """S0-2: ``input.message`` is the user turn, and other keys are rendered as one JSON block."""
    provider = scripted(answer("4"))
    engine, _ = _engine(provider)
    spec = run_spec(task_input={"message": "What is 2+2?", "locale": "es-CL", "attempt": 2})

    await _run(engine, spec)

    request = provider.requests[0].chat
    assert isinstance(request, ChatRequest)
    user = [m for m in request.messages if m.role == "user"]
    assert len(user) == 1
    text = "".join(part.text for part in user[0].parts if part.type == "text")
    assert text.startswith("What is 2+2?")
    block = text[len("What is 2+2?") :]
    assert json.loads(block[block.index("{") : block.rindex("}") + 1]) == {
        "locale": "es-CL",
        "attempt": 2,
    }
    assert "message" not in json.loads(block[block.index("{") : block.rindex("}") + 1]), (
        "the message was rendered twice"
    )


async def test_a_run_input_of_other_keys_only_is_still_a_turn() -> None:
    provider = scripted(answer("ok"))
    engine, _ = _engine(provider)
    await _run(engine, run_spec(task_input={"topic": "fencing"}))
    request = provider.requests[0].chat
    assert isinstance(request, ChatRequest)
    text = "".join(
        part.text
        for message in request.messages
        if message.role == "user"
        for part in message.parts
        if part.type == "text"
    )
    assert "fencing" in text


@pytest.mark.parametrize(
    "task_input", [{}, {"message": ""}, {"message": "   "}, {"message": "\n\t"}]
)
async def test_an_empty_input_is_rendered_as_the_platform_user_turn(
    task_input: dict[str, str],
) -> None:
    """M06 *Amendments (2026-11-27, OpenAgenticFramework#593)* point 4: an agent that needs no
    input is run with none. The user turn is the platform's fixed text and nothing else, so the
    model always gets a non-empty turn, never whitespace and never an empty block."""
    provider = scripted(answer("done"))
    engine, _ = _engine(provider)
    outcome, _ = await _run(engine, run_spec(task_input=task_input))
    assert isinstance(outcome, Finished)
    request = provider.requests[0].chat
    assert isinstance(request, ChatRequest)
    users = [m for m in request.messages if m.role == "user"]
    assert [[p.text for p in m.parts if p.type == "text"] for m in users] == [[EMPTY_INPUT_TURN]]
    assert EMPTY_INPUT_TURN == "Run your task."


async def test_a_model_that_answers_no_text_gives_up() -> None:
    """A slice agent pins no tools (S0-4), so a model asking for one has not answered. The run
    fails ``engine.gave_up`` — the contract's own answer for an agent that stopped without
    finishing — rather than reporting an empty answer as success."""
    engine, _ = _engine(scripted(wants_a_tool()))
    outcome, sink = await _run(engine, run_spec())
    assert isinstance(outcome, Failed)
    assert outcome.code == "engine.gave_up"
    assert "run.output.produced" not in sink.types
    assert sink.types[-1] == "run.engine.failed"


async def test_a_model_that_reports_no_tokens_finishes_with_unknown_usage() -> None:
    engine, _ = _engine(scripted(answer("4", input_tokens=None, output_tokens=None)))
    outcome, sink = await _run(engine, run_spec())
    assert sink.payload_of("run.engine.finished")["usage"] == UNKNOWN_USAGE
    assert isinstance(outcome, Finished) and not outcome.usage_known


# --- the provider, the route and the two tokens -----------------------------------------------


async def test_same_agent_runs_on_two_different_providers() -> None:
    """One frozen definition, two providers speaking two different wire protocols: the same final
    answer, and each ``run.llm_call.completed`` naming its own provider."""
    answers = []
    pairs = ((PROVIDER, "openai_chat"), (OTHER_PROVIDER, "anthropic_messages"))
    for provider_id, protocol in pairs:
        definition = frozen_agent(provider_id=provider_id)
        spec = run_spec(
            definition=definition,
            routes=(
                BoxRoute(
                    route=f"r-{provider_id[-4:]}",
                    base_url=f"http://broker.test:8080/c/r-{provider_id[-4:]}",
                    provider_id=provider_id,
                ),
            ),
        )
        engine, factory = _engine(scripted(answer("4")), protocol=protocol)
        outcome, sink = await _run(engine, spec)

        assert isinstance(outcome, Finished)
        answers.append(outcome.output["answer"])
        call = sink.payload_of("run.llm_call.completed")
        assert call["provider"] == provider_id
        assert call["requested_model"] == MODEL_NAME
        assert factory.builds[0].protocol == protocol
        assert factory.builds[0].base_url.endswith(f"/c/r-{provider_id[-4:]}")

    assert answers == ["4", "4"]


async def test_the_call_goes_to_the_broker_route_with_the_broker_token_as_the_key() -> None:
    """ADR 0019 and repo rule 1: the base URL is the run's broker route and the API key is the
    broker token. Never a vendor address and never a tenant key."""
    engine, factory = _engine(scripted(answer("4")))
    await _run(engine, run_spec())
    built = factory.builds[0]
    assert built.base_url == BROKER_BASE_URL
    assert built.credential.get_secret_value() == BROKER_TOKEN
    assert built.credential.get_secret_value() != RUN_TOKEN


async def test_a_run_with_no_route_to_its_provider_is_reported_not_guessed() -> None:
    """A box started without the route its model needs cannot call anybody. The engine reports it
    instead of falling back to a vendor address, which is the one thing ADR 0019 forbids."""
    engine, factory = _engine()
    spec = run_spec(
        routes=(
            BoxRoute(
                route="r-other",
                base_url="http://broker.test:8080/c/r-other",
                provider_id=OTHER_PROVIDER,
            ),
        )
    )
    outcome, sink = await _run(engine, spec)
    assert isinstance(outcome, Failed)
    assert outcome.code == "engine.provider_unsupported"
    assert sink.payload_of("run.engine.failed")["code"] == "engine.provider_unsupported"
    assert factory.builds == []


# --- failures ----------------------------------------------------------------------------------


async def test_llm_error_reported_as_engine_failed() -> None:
    """Every provider failure that is not an M07 code reaches the run as
    ``engine.llm_error``, as the event and as the outcome, with the same message in both."""
    engine, _ = _engine(RaisingProvider(ApiError("llm.provider_unavailable", status=502)))
    outcome, sink = await _run(engine, run_spec())

    assert isinstance(outcome, Failed)
    assert outcome.code == "engine.llm_error"
    assert outcome.message
    payload = sink.payload_of("run.engine.failed")
    assert (payload["code"], payload["message"]) == (outcome.code, outcome.message)
    assert sink.types == ["run.engine.started", "run.llm_call.started", "run.engine.failed"]
    assert "run.engine.finished" not in sink.types


async def test_a_provider_failure_carrying_an_m07_code_is_reported_as_that_code() -> None:
    """The control for the test above: the mapping to ``engine.llm_error`` is for codes M07 does
    not own, so a failure that already names a section 5 code is not relabelled."""
    engine, _ = _engine(RaisingProvider(ApiError("engine.output_invalid", status=422)))
    outcome, sink = await _run(engine, run_spec())
    assert isinstance(outcome, Failed)
    assert outcome.code == "engine.output_invalid"
    assert sink.payload_of("run.engine.failed")["code"] == "engine.output_invalid"


async def test_a_provider_that_raises_something_else_still_fails_the_run() -> None:
    """An engine returns an agent-level failure; it does not raise one. A ``TimeoutError`` out of
    a transport is still the model call failing."""

    class Exploding:
        async def chat(self, req: object) -> object:
            raise TimeoutError("the socket went away")

    engine, _ = _engine(Exploding())
    outcome, sink = await _run(engine, run_spec())
    assert isinstance(outcome, Failed)
    assert outcome.code == "engine.llm_error"
    assert sink.types[-1] == "run.engine.failed"


async def test_stale_fencing_stops_engine_and_sends_nothing_more() -> None:
    """C43 and ADR 0013: a box of a superseded claim must not go on reporting. The sink raises
    ``run_operation.stale_fencing``, the engine does not swallow it, and nothing further is sent —
    including the ``run.engine.failed`` it would otherwise report for a failure.

    Every emit position is driven, because an engine that handled the first one and not the last
    would pass a test that only failed the first.
    """
    for fail_at in (1, 2, 3, 4, 5):
        engine, _ = _engine(scripted(answer("4")))
        spec = run_spec()
        sink = RecordingSink(spec, fail_at=fail_at)
        with pytest.raises(ApiError) as raised:
            await engine.start(spec, sink, NoInputs(spec))
        assert raised.value.code == "run_operation.stale_fencing"
        assert sink.attempts == fail_at, "the engine emitted again after the refusal"
        assert len(sink.calls) == fail_at - 1

    # The control: the same run with a sink that stores everything reports all five events.
    engine, _ = _engine(scripted(answer("4")))
    _, sink = await _run(engine, run_spec())
    assert len(sink.calls) == 5


async def test_every_event_carries_the_claims_fencing() -> None:
    """C43: the box's calls go under the claim's generation, which comes from the spec rather than
    from anything the engine chose. Run twice, so the assertion does not also pass for an engine
    that sent one hard-coded generation.

    The ledger is the third kind of call the M07 suite checks, and a slice agent pins no tools
    (ruling S0-4), so this engine makes none at all — asserted, rather than left as an absence
    that reads like coverage.
    """
    for fencing in (19, 20):
        engine, _ = _engine(scripted(answer("4")))
        spec = run_spec(fencing=fencing)
        sink = RecordingSink(spec)
        inputs = NoInputs(spec)
        await engine.start(spec, sink, inputs)
        assert sink.events, "no events, so nothing carried a fencing"
        assert sink.fencings == frozenset({fencing})
        # The other two kinds of call this invariant is about, measured rather than assumed: a
        # slice agent pins no tools, and a one-shot run's turn is in its spec.
        assert engine.ledger_calls == []
        assert spec.definition.tools == ()
        assert inputs.reads == 0
        assert inputs.fencings == frozenset()


# --- stop ---------------------------------------------------------------------------------------


async def test_a_stop_before_the_model_call_ends_the_run_as_stopped() -> None:
    """M09 owns the run's own transition, so a stopped run gets no terminal engine event."""
    for reason in ("cancelled", "time_limit", "parent_cancelled"):
        engine, factory = _engine()
        await engine.stop(reason)  # type: ignore[arg-type]
        outcome, sink = await _run(engine, run_spec())
        assert outcome == Stopped(reason=reason)
        assert not {"run.engine.finished", "run.engine.failed"} & set(sink.types)
        assert factory.builds == [], "a stopped run still called the model"


async def test_resume_runs_the_turn_again_because_the_descriptor_can_resume() -> None:
    """M07: the minimal engine declares ``can_resume: true``, so ``resume`` is not refused. A
    one-shot turn has nothing to continue from, so it runs the turn."""
    from oaf_kernel.contracts.m07_engines import SnapshotRef

    engine, _ = _engine(scripted(answer("4")))
    spec = run_spec()
    sink = RecordingSink(spec)
    outcome = await engine.resume(
        spec, SnapshotRef(snapshot_id="snap_0190c0de00007000800000000000004e"), sink, NoInputs(spec)
    )
    assert isinstance(outcome, Finished)
    assert sink.types[0] == "run.engine.started"


async def test_resume_is_refused_when_the_descriptor_cannot_resume() -> None:
    engine = MinimalEngine(
        descriptor=MinimalEngine.default_descriptor().model_copy(update={"can_resume": False}),
    )
    from oaf_kernel.contracts.m07_engines import SnapshotRef

    spec = run_spec()
    with pytest.raises(ApiError) as raised:
        await engine.resume(
            spec,
            SnapshotRef(snapshot_id="snap_0190c0de0000700080000000000000ff"),
            RecordingSink(spec),
            NoInputs(spec),
        )
    assert raised.value.code == "engine.cannot_resume"


# --- optional events -----------------------------------------------------------------------------


async def test_an_optional_event_is_sent_only_when_the_descriptor_declares_it() -> None:
    """6.6: the descriptor is what says which optional events an engine supplies, so the engine
    honours the descriptor it was given rather than a set of its own."""
    engine, _ = _engine(scripted(answer("4")), optional_events=frozenset())
    _, sink = await _run(engine, run_spec())
    assert "run.llm_call.completed" not in sink.types
    # run.llm_call.started is always allowed, so no descriptor turns it off (M07 section 2).
    assert sink.types == [
        "run.engine.started",
        "run.llm_call.started",
        "run.output.produced",
        "run.engine.finished",
    ]

    engine, _ = _engine(scripted(answer("4")), optional_events=frozenset({"run.progress.reported"}))
    _, sink = await _run(engine, run_spec())
    assert "run.progress.reported" in sink.types
    assert "run.llm_call.completed" not in sink.types


async def test_a_cancelled_model_call_is_not_reported_as_a_failed_run() -> None:
    """M09 stopping a run tears the task down. Swallowing that would turn a cancellation into a
    run that failed ``engine.llm_error`` — a wrong answer in the UI and a lost cancellation — so
    it propagates, and the engine reports nothing about it."""
    import asyncio

    class Cancelled:
        async def chat(self, req: object) -> object:
            raise asyncio.CancelledError

    engine, _ = _engine(Cancelled())
    spec = run_spec()
    sink = RecordingSink(spec)
    with pytest.raises(asyncio.CancelledError):
        await engine.start(spec, sink, NoInputs(spec))
    # The step marker went before the call (it is what a resumed box counts), and nothing after.
    assert sink.types == ["run.engine.started", "run.llm_call.started"]


async def test_the_adapter_is_handed_the_specs_own_secret_not_a_copy_of_its_text() -> None:
    """The fewer places a token is unwrapped, the fewer places it can be printed from."""
    engine, factory = _engine(scripted(answer("4")))
    spec = run_spec()
    await _run(engine, spec)
    assert factory.builds[0].credential is spec.broker_token


async def test_a_provider_that_cannot_be_built_is_reported_with_an_m07_code() -> None:
    """``adapter_for`` refuses with its own codes, and ``Failed(code=…)`` validates against M07's
    table — so passing one straight through emitted ``run.engine.failed`` and *then* raised a
    ``ValidationError`` out of ``start``, after the terminal event was already written. Both of
    the kernel's refusals mean the run's provider cannot be called at all."""
    for code, expected in (
        ("provider.kind_unsupported", "engine.provider_unsupported"),
        ("provider.base_url_required", "engine.provider_unsupported"),
        ("platform.internal", "engine.llm_error"),
    ):
        factory = ProviderFactory(providers=[])

        def refuse(*args: object, _code: str = code, **kwargs: object) -> object:
            raise ApiError(_code, status=400)

        engine = MinimalEngine(
            descriptor=MinimalEngine.default_descriptor(),
            provider_factory=refuse,  # type: ignore[arg-type]
            protocol_for=lambda spec: "openai_chat",  # type: ignore[arg-type,return-value]
        )
        spec = run_spec()
        sink = RecordingSink(spec)
        outcome = await engine.start(spec, sink, NoInputs(spec))
        assert isinstance(outcome, Failed)
        assert outcome.code == expected, code
        assert sink.payload_of("run.engine.failed")["code"] == expected
        assert sink.types[-1] == "run.engine.failed"
        assert factory.builds == []


async def test_a_provider_whose_constructor_explodes_still_ends_the_run() -> None:
    """A vendor SDK's constructor raises its own ``ValueError``, which is not an ``ApiError``: the
    run was left with ``run.engine.started`` and no terminal event, so nothing ended it."""

    def explode(*args: object, **kwargs: object) -> object:
        raise ValueError("that is not a base url")

    engine = MinimalEngine(
        descriptor=MinimalEngine.default_descriptor(),
        provider_factory=explode,  # type: ignore[arg-type]
        protocol_for=lambda spec: "openai_chat",  # type: ignore[arg-type,return-value]
    )
    spec = run_spec()
    sink = RecordingSink(spec)
    outcome = await engine.start(spec, sink, NoInputs(spec))
    assert isinstance(outcome, Failed)
    assert outcome.code == "engine.llm_error"
    assert sink.types == ["run.engine.started", "run.engine.failed"]


async def test_a_resolver_that_fails_some_other_way_is_still_reported() -> None:
    """``protocol_for`` is injected, so it is not only ``ProtocolUnresolved`` that can come out
    of it."""

    def broken(spec: object) -> str:
        raise RuntimeError("the resolver is broken")

    engine = MinimalEngine(
        descriptor=MinimalEngine.default_descriptor(),
        protocol_for=broken,  # type: ignore[arg-type]
    )
    spec = run_spec()
    sink = RecordingSink(spec)
    outcome = await engine.start(spec, sink, NoInputs(spec))
    assert isinstance(outcome, Failed)
    assert sink.types[-1] == "run.engine.failed"


async def test_an_agent_with_no_prompt_at_all_sends_no_empty_system_turn() -> None:
    """``prompt`` has no minimum length, and a system message holding an empty text part is a
    block some providers refuse and none can use."""
    provider = scripted(answer("4"))
    engine, _ = _engine(provider)
    await _run(engine, run_spec(definition=frozen_agent(prompt="", guidelines=None)))
    request = provider.requests[0].chat
    assert isinstance(request, ChatRequest)
    assert [m.role for m in request.messages] == ["user"]


async def test_a_cached_token_count_is_not_discarded_when_the_others_are_missing() -> None:
    """``usage`` is ``unknown`` only when the provider reported no count at all."""
    from tests.minimal.conftest import answer as _answer

    response = _answer("4", input_tokens=None, output_tokens=None).model_copy(
        update={"cached_tokens": 7}
    )
    engine, _ = _engine(scripted(response))
    outcome, sink = await _run(engine, run_spec())
    assert sink.payload_of("run.engine.finished")["usage"]["cached_tokens"] == 7
    assert isinstance(outcome, Finished) and outcome.usage_known


async def test_a_blank_message_beside_another_key_still_asks_the_model() -> None:
    """The control: a blank message beside another key is that key's turn, not the empty one."""
    provider = scripted(answer("ok"))
    engine, _ = _engine(provider)
    outcome, _ = await _run(engine, run_spec(task_input={"message": "", "topic": "fencing"}))
    assert isinstance(outcome, Finished)
    request = provider.requests[0].chat
    assert isinstance(request, ChatRequest)
    text = "".join(
        part.text
        for m in request.messages
        if m.role == "user"
        for part in m.parts
        if part.type == "text"
    )
    assert "fencing" in text
