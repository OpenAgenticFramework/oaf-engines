# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``M07EngineSuite`` against ``MinimalEngine``: a real engine, with fakes everywhere around it.

The harness plays the **box harness** over a real ``FakeOrchestrator``: every ``spec`` is a run M09
holds and has claimed at that fencing, and the engine's M09 client for write/act calls is the
kernel's ``FakeBox`` for that run, so ``beginOperation``, the approval gate and the pending actions
are M09's own decisions rather than a script's claim about them. The tools are M05's
``FakeToolRunner``; the model is a scripted provider that turns the plan into answers, because the
model is the only thing a real engine can be driven by. The suite never names a fake, so this file
is where "make the engine do X" becomes "give the model this to say, and the tool this to do".

``kind`` is ``"fake"``: the engine is real, everything around it is not. So the suite's one
``REAL_ONLY`` name, ``test_no_secret_value_in_events_or_logs``, is skipped here — against fakes it
would measure the fakes' own filter — and runs in P3-15's stack. The engine's masking is measured
directly in ``tests/minimal/test_secrets.py``, which is not a contract suite and so is not skipped.

M09 is told the engine keeps its box while it waits (``set_engine_can_resume(False)``), as the
kernel's own harness does: P3-5's engine waits for an approval in its box whatever its descriptor
says, and continuing a waiting run in a fresh box is P3-5a's resume.

Every token, id and digest here is planted. None is a credential and none names an image that
exists.
"""

import json
from collections.abc import Coroutine, Sequence
from datetime import timedelta
from typing import Any, Literal, cast

import pytest
from oaf_kernel.context import Actor, CredentialKind, TenantContext
from oaf_kernel.contracts.m01_identity import RunScope
from oaf_kernel.contracts.m05_tools import (
    ReconcileOutcome,
    ToolDescriptor,
    ToolResult,
    ToolRunner,
)
from oaf_kernel.contracts.m06_agents import (
    AgentLimits,
    AgentVersionRef,
    FrozenAgent,
    ModelChoice,
    ModelSettings,
    PinnedAgentTool,
    SearchChunk,
    SearchResult,
    TextOnlyReason,
)
from oaf_kernel.contracts.m07_engines import (
    OPTIONAL_EVENTS,
    EngineDescriptor,
    EngineOutcome,
    EngineRunSpec,
    EventSink,
    InputSource,
    MemoryBinding,
    SnapshotRef,
)
from oaf_kernel.contracts.m09_orchestrator import (
    LedgerEntry,
    PendingAction,
    PendingActionAnswer,
    PendingActionFilter,
    Run,
    StartRunRequest,
    ToolPin,
)
from oaf_kernel.errors import ApiError
from oaf_kernel.fakes.clock import FakeClock
from oaf_kernel.fakes.m01_identity import FakeIdentity
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.fakes.m07_engines import FakeBox, FakeInputSource
from oaf_kernel.fakes.m09_orchestrator import (
    DIAGNOSTIC_DEFINITION,
    FakeOrchestrator,
    ToolUseSetting,
)
from oaf_kernel.ids import new_id
from oaf_kernel.pagination import PageParams
from oaf_kernel.providers import (
    ChatResponse,
    Message,
    ProviderProtocol,
    TextPart,
    ToolCallPart,
)
from oaf_kernel.testing.harness import SUITES
from oaf_kernel.testing.m07_engines import (
    DEFAULT_SETTING,
    ENGINE_SUITE,
    MODEL,
    PROTOCOL,
    REAL_ONLY,
    M07EngineSuite,
    PlanCallAgent,
    PlanCallModel,
    PlanCallTool,
    PlanFail,
    PlanFinish,
    PlanHitLimit,
    PlanLog,
    PlanSearch,
    PlanStep,
    PlanTakeInput,
)
from pydantic import SecretStr

from oaf_engines.harness.record import PriorWrite, RunRecord, read_children, read_markers
from oaf_engines.minimal import MinimalEngine
from oaf_engines.minimal.children import child_tools
from oaf_engines.minimal.engine import ENGINE_ID, IMAGE_DIGEST_UNSET
from oaf_engines.minimal.tools import wire_name
from tests.conformance.conftest import PHASE_3_DEFERRED, PHASE_3_DEFERRED_COUNT
from tests.fixtures import frozen_agent, run_spec
from tests.minimal.conftest import RecordingSink, answer

THREAD = "thr_0190c0de00007000800000000000006a"
FALLBACK_MODEL = "fixture-engine-fallback"
SESSION_LIFETIME = timedelta(days=1)
BROKER_TOKEN = "brk-PLANTED-7a1c0d4e9b55"
RUN_TOKEN = "run-PLANTED-3f28c6e5aa71"
PACKAGE = "oaf.planted"
PACKAGE_VERSION = "1.0.0"
IDENTITY = "sha256:" + "a1" * 32
#: The input every planted tool call carries.
CALL_INPUT = {"to": "a@b.test"}
#: The read tool a ``PlanCallModel`` step makes the model call, so the turn goes on: a model call
#: that neither answers nor calls a tool would end the run as ``engine.gave_up``.
STEP_TOOL = "tool.next_step"
#: The child agent a ``PlanCallAgent`` step calls, and the key in its run input that tells the
#: harness how the child ends (the harness plays the child's own engine).
CHILD_AGENT = AgentVersionRef(id="agt_0190c0de00007000800000000000005f", version=1)
CHILD_OUTCOME = "planted_outcome"
KNOWLEDGE_SET = "kset_0190c0de00007000800000000000007b"

_ACTOR: dict[CredentialKind, tuple[Any, Any]] = {
    "session": ("user", "ui"),
    "api_key": ("api_key", "api_key"),
    "run": ("run", "system"),
    "delegation": ("publisher", "publisher"),
    "job": ("job", "system"),
    "approval_link": ("user", "ui"),
    "file_link": ("user", "file_link"),
}


def _pin(tool_id: str) -> ToolPin:
    return ToolPin(
        package=PACKAGE,
        package_version=PACKAGE_VERSION,
        tool_id=tool_id,
        schema_version=1,
        identity_digest=IDENTITY,
    )


def _descriptor(step: PlanCallTool) -> ToolDescriptor:
    return ToolDescriptor(
        tool_id=step.tool_id,
        name=step.tool_id,
        schema_version=1,
        input_schema={"type": "object"},
        output_schema={"type": "object"},
        effect=step.effect,
        # Untrusted results are a property of the tool (M05 section 6): one that reaches hosts.
        hosts=("planted.invalid",) if step.untrusted else (),
        reconcile_operation=f"{step.tool_id}.lookup" if step.has_reconcile else None,
        accepts_idempotency_key=step.has_reconcile,
        source="extension",
        package=PACKAGE,
        package_version=PACKAGE_VERSION,
        identity_digest=IDENTITY,
    )


def _sync[T](coroutine: Coroutine[Any, Any, T]) -> T:
    """Drive a fake's coroutine that never suspends to its result, from sync code (``spec`` is
    synchronous in the harness protocol and runs inside the test's event loop)."""
    try:
        coroutine.send(None)
    except StopIteration as done:
        return cast(T, done.value)
    coroutine.close()
    raise RuntimeError("the fake suspended, so it cannot be driven synchronously")


class _PlannedProvider:
    """The model, answering the plan one step per call.

    A plan step that the model expresses becomes one answer: ``PlanCallTool`` a call of that tool,
    ``PlanCallModel`` a call of ``STEP_TOOL`` (or a failed call), ``PlanFinish`` the answer,
    ``PlanFail`` a refusal with that code, ``PlanLog`` a remark said while calling ``STEP_TOOL``
    (the engine logs what the agent says while it works), ``PlanCallAgent`` a call of the child
    agent's tool. ``PlanTakeInput`` is the engine's to do: met at the start of a turn (the request
    ends in the user's new turn) it is passed over, and met in the middle of one it ends that turn
    with an answer and is left for the next. ``PlanSearch`` is the engine's too (it searches each
    turn), and an optional event is passed over. A plan that runs out is a model that stopped
    saying anything, which the engine reports ``engine.gave_up``.
    """

    def __init__(self, plan: Sequence[PlanStep]) -> None:
        self.plan = tuple(plan)
        self.position = 0
        self.calls = 0

    def reset(self) -> None:
        self.position = 0

    async def chat(self, req: Any) -> ChatResponse:
        self.calls += 1
        new_turn = bool(req.messages) and req.messages[-1].role == "user"
        while self.position < len(self.plan):
            step = self.plan[self.position]
            if isinstance(step, PlanTakeInput) and not new_turn:
                # The turn this input ends: answer, and leave the step for the next turn.
                return answer("done with this one", model=MODEL.model_name)
            self.position += 1
            match step:
                case PlanTakeInput():
                    continue
                case PlanLog(line=line):
                    return self._calls(STEP_TOOL, said=line)
                case PlanCallAgent(outcome=outcome):
                    [wire] = child_tools((CHILD_AGENT,))
                    return self._call(wire, {"message": "help", CHILD_OUTCOME: outcome})
                case PlanCallTool(tool_id=tool_id):
                    return self._calls(tool_id)
                case PlanCallModel(fails=None):
                    return self._calls(STEP_TOOL)
                case PlanCallModel(fails="llm_error"):
                    raise ApiError("engine.llm_error", status=502)
                case PlanCallModel(fails="spend_refused"):
                    # What the broker answers a call over the run's max spend (oaf-runner#73).
                    raise ApiError("broker.max_spend_reached", status=403)
                case PlanFinish(output=output, tokens=tokens):
                    text = output.get("answer") if isinstance(output, dict) else None
                    return answer(
                        text if isinstance(text, str) and text else json.dumps(output or {}),
                        model=MODEL.model_name,
                        input_tokens=None if tokens is None else tokens[0],
                        output_tokens=None if tokens is None else tokens[1],
                    )
                case PlanFail(code=code, message=message):
                    raise ApiError(code, status=422, details={"planted": message})
                case PlanHitLimit(limit="max_steps"):
                    # A model that never stops calling tools: the engine's own limit ends it.
                    self.position -= 1
                    return self._calls(STEP_TOOL)
                case PlanHitLimit(limit=limit):
                    raise ApiError(f"engine.limit_{limit}", status=422)
                case _:
                    continue
        return answer("", model=MODEL.model_name, input_tokens=1, output_tokens=0)

    def _calls(self, tool_id: str, said: str | None = None) -> ChatResponse:
        return self._call(wire_name(tool_id), CALL_INPUT, said)

    def _call(self, name: str, arguments: dict[str, Any], said: str | None = None) -> ChatResponse:
        parts: list[Any] = [] if said is None else [TextPart(text=said)]
        parts.append(ToolCallPart(id=f"call_{self.calls}", name=name, arguments=arguments))
        return ChatResponse(
            answered_model=MODEL.model_name,
            message=Message(role="assistant", parts=parts),
            stop_reason="tool_call",
            input_tokens=9,
            output_tokens=3,
        )


class PlannedEngine(MinimalEngine):
    """``MinimalEngine`` with the plan's tools pinned on the spec it is handed.

    ``spec`` is built without seeing the plan (the suite builds a spec first in several tests), so
    the definition's tools are set here, the way M06 would have pinned them at publish. Nothing of
    the engine is overridden but that.
    """

    def __init__(
        self,
        pins: Sequence[ToolPin],
        runner: FakeToolRunner,
        plan: Sequence[PlanStep],
        **kw: Any,
    ) -> None:
        super().__init__(**kw)
        self._pins = tuple(pins)
        self._runner = runner
        self._plan = tuple(plan)

    def _pinned(self, spec: EngineRunSpec) -> EngineRunSpec:
        """The definition as M06 would have pinned it for this plan: its tools; its child agent
        when the plan calls one; its knowledge set when it searches; long-lived when it takes
        input."""
        update: dict[str, Any] = {"tools": tuple(PinnedAgentTool(pin=pin) for pin in self._pins)}
        if any(isinstance(step, PlanCallAgent) for step in self._plan):
            update["child_agents"] = (CHILD_AGENT,)
        if any(isinstance(step, PlanSearch) for step in self._plan):
            update["knowledge_set_id"] = KNOWLEDGE_SET
            update["knowledge_mode"] = "indexed"
        if any(isinstance(step, PlanTakeInput) for step in self._plan):
            update["long_lived"] = True
        definition = spec.definition.model_copy(update=update)
        return spec.model_copy(update={"definition": definition})

    async def start(
        self, spec: EngineRunSpec, sink: EventSink, inputs: InputSource
    ) -> EngineOutcome:
        return await super().start(self._pinned(spec), sink, inputs)

    async def resume(
        self, spec: EngineRunSpec, snapshot: SnapshotRef, sink: EventSink, inputs: InputSource
    ) -> EngineOutcome:
        return await super().resume(self._pinned(spec), snapshot, sink, inputs)

    @property
    def tool_executions(self) -> list[str]:
        """Each execution the tool library saw, in order (``STEP_TOOL`` left out: it is the
        harness's way of making a model call that goes on, not a tool the plan asked for)."""
        return [call.tool_id for call in self._runner.calls if call.tool_id != STEP_TOOL]


class _Services:
    """The engine's ``RunServices`` here: the kernel's ``FakeBox`` (memory, child runs, saved
    workspaces, all over the real ``FakeOrchestrator``) and M06's search, answering each search the
    way the plan's next ``PlanSearch`` says."""

    def __init__(self, box: FakeBox, searches: Sequence[TextOnlyReason | None]) -> None:
        self._box = box
        self._searches = list(searches)
        self.load_memory = box.load_memory
        self.append_memory = box.append_memory
        self.start_child_run = box.start_child_run
        self.await_child = box.await_child
        self.restore_snapshot = box.restore_snapshot

    async def search_knowledge(
        self, knowledge_set_id: str, query: str, top_k: int, token_budget: int
    ) -> SearchResult:
        assert knowledge_set_id == KNOWLEDGE_SET
        reason = self._searches.pop(0) if self._searches else None
        chunk = SearchChunk(
            source_id="ksrc_0190c0de00007000800000000000007c",
            source_name="handbook.md",
            chunk_no=0,
            text="Refunds are paid within 14 days.",
            tokens=7,
        )
        return SearchResult(chunks=(chunk,), text_only=reason is not None, reason=reason)


class MinimalEngineHarness:
    """The box harness around a real ``MinimalEngine``, over a real ``FakeOrchestrator``."""

    kind: Literal["fake"] = "fake"

    def __init__(self) -> None:
        self.clock = FakeClock()
        self.identity = FakeIdentity(self.clock.now)
        self.orchestrator = FakeOrchestrator(self.identity, self.clock)
        self.orchestrator.set_engine_can_resume(False)
        self.tenant = "ten_planted_engines"
        self.identity.set_tenant(self.tenant)
        user = self.identity.add_user("person@planted.invalid", "Planted Person")
        self.identity.add_member(user, self.tenant, "admin")
        _, person = self.identity.issue("session", self.tenant, user, SESSION_LIFETIME)
        assert person is not None
        self.person = person
        self.boxes: dict[str, FakeBox] = {}
        self.children: dict[str, list[str]] = {}
        self.memory: dict[str, list[Message]] = {}
        self.sinks: dict[str, list[RecordingSink]] = {}

    async def context(
        self, tenant: str, kind: CredentialKind, role: str | None = None
    ) -> TenantContext:
        actor_kind, source = _ACTOR[kind]
        return TenantContext(
            tenant_id=tenant,
            actor=Actor(kind=actor_kind, id=f"{actor_kind}-{tenant}"),
            credential=kind,
            credential_hash=SecretStr(f"planted-hash-{tenant}-{kind}"),
            source=source,
            request_id="req_0190c0de00007000800000000000003d",
        )

    async def advance(self, delta: timedelta) -> None:
        return None

    def plant_tools(
        self, plan: Sequence[PlanStep]
    ) -> tuple[dict[str, PlanCallTool], list[ToolDescriptor], FakeToolRunner]:
        """The plan's tools as the tool library and M09 hold them: a descriptor and a scripted
        result per tool id, and each write/act tool's approval setting in M09. Shared with engine
        A's harness, whose toolset runs the same tools."""
        steps: dict[str, PlanCallTool] = {STEP_TOOL: PlanCallTool(STEP_TOOL, effect="read")}
        for step in plan:
            if isinstance(step, PlanCallTool):
                steps[step.tool_id] = step
        descriptors = [_descriptor(step) for step in steps.values()]
        runner = FakeToolRunner(descriptors)
        for step in steps.values():
            if step.error is not None:
                runner.script_result(step.tool_id, error=step.error)
            else:
                runner.script_result(step.tool_id, output={"ok": True})
            if step.outcome_unknown:
                runner.script_outcome_unknown(step.tool_id, as_result=step.unknown_as_result)
            if step.has_reconcile:
                runner.script_reconcile(
                    step.tool_id,
                    ReconcileOutcome(outcome="unknown")
                    if step.reconcile_finds == "unknown"
                    else ReconcileOutcome(
                        outcome="done",
                        result=ToolResult(output={"ok": True, "reconciled": True}, untrusted=False),
                    ),
                )
            if step.effect == "write_act":
                self.orchestrator.add_tool(
                    _pin(step.tool_id),
                    ToolUseSetting(
                        approval_off=not step.needs_approval,
                        has_reconcile=step.has_reconcile,
                        # A tool M09 may reconcile in the claim that made the call takes a key.
                        accepts_idempotency_key=step.has_reconcile,
                        from_outside=step.untrusted,
                    ),
                )
        return steps, descriptors, runner

    def engine(
        self,
        plan: Sequence[PlanStep],
        *,
        optional_events: frozenset[str] = OPTIONAL_EVENTS,
        can_resume: bool = True,
        supported_settings: frozenset[str] = frozenset({DEFAULT_SETTING}),
        supported_provider_protocols: frozenset[ProviderProtocol] = frozenset({PROTOCOL}),
    ) -> PlannedEngine:
        descriptor = EngineDescriptor(
            engine_id=ENGINE_ID,
            version="0.1.0-conformance",
            image_digest=IMAGE_DIGEST_UNSET,
            optional_events=optional_events,
            can_resume=can_resume,
            supported_settings=supported_settings,
            supported_provider_protocols=supported_provider_protocols,
        )
        steps, descriptors, runner = self.plant_tools(plan)
        provider = _PlannedProvider(plan)

        def build_provider(*args: Any, **kw: Any) -> Any:
            provider.reset()
            return provider

        async def prepare(runner: ToolRunner, pins: Sequence[ToolPin]) -> list[ToolDescriptor]:
            return descriptors

        searches = [step.text_only_reason for step in plan if isinstance(step, PlanSearch)]
        return PlannedEngine(
            [_pin(tool_id) for tool_id in steps],
            runner,
            plan,
            services_factory=lambda spec: _Services(self.boxes[spec.run_id], searches),
            descriptor=descriptor,
            provider_factory=build_provider,
            protocol_for=lambda spec: PROTOCOL,
            tool_runner_factory=lambda spec: runner,
            tool_descriptors=(),
            prepare_packages=prepare,
            ledger_factory=lambda spec: self.boxes[spec.run_id],
            recover_run=self._recover,
        )

    def spec(
        self,
        *,
        fencing: int = 1,
        max_steps: int | None = None,
        fallback: bool = False,
        memory: bool = False,
    ) -> EngineRunSpec:
        run_id = self._new_run(fencing)
        definition: FrozenAgent = frozen_agent(
            provider_id=MODEL.provider_id or "prv_0190c0de00007000800000000000000a",
            model_name=MODEL.model_name,
        )
        if fallback:
            provider = definition.model.model.provider_id
            definition = definition.model_copy(
                update={
                    "model": ModelSettings(
                        model=definition.model.model,
                        fallback=(ModelChoice(provider_id=provider, model_name=FALLBACK_MODEL),),
                        provider_ids=definition.model.provider_ids,
                    )
                }
            )
        if max_steps is not None:
            limits = AgentLimits(
                max_steps=max_steps, max_run_time_s=definition.limits.max_run_time_s
            )
            definition = definition.model_copy(update={"limits": limits})
        built = run_spec(fencing=fencing, definition=definition, run_id=run_id)
        binding = (
            MemoryBinding(kind="agent_thread", thread_id=THREAD) if memory else MemoryBinding()
        )
        return built.model_copy(update={"memory_binding": binding})

    def _new_run(self, fencing: int) -> str:
        """Start a run in M09 and claim it until its generation is ``fencing``; its box is the
        engine's M09 client under the last claim's own ``run`` credential."""
        started = _sync(
            self.orchestrator.start_run(
                self.person,
                StartRunRequest(
                    definition=DIAGNOSTIC_DEFINITION,
                    input={"actions": [{"kind": "succeed"}]},
                    idempotency_key=new_id("idm"),
                ),
            )
        )
        ctx = self.orchestrator.claim(started.id)
        while self.orchestrator.current_fencing(started.id) < fencing:
            ctx = self.orchestrator.reclaim(started.id)
        assert self.orchestrator.current_fencing(started.id) == fencing
        _sync(
            self.identity.record_run_scope(
                self.person,
                started.id,
                RunScope(
                    version_ref="diagnostic:1",
                    started_by=self.person.actor.id,
                    bound_connection_ids=frozenset(),
                    providers=frozenset({MODEL.provider_id or ""}),
                    child_refs=frozenset({"agent:1"}),
                ),
            )
        )
        self.boxes[started.id] = FakeBox(
            self.orchestrator, ctx, on_child_started=self._child_started, memory=self.memory
        )
        return started.id

    async def _child_started(self, child_id: str, req: StartRunRequest) -> None:
        """Play the child's own engine: end it the way the plan said, or leave it running."""
        assert req.parent is not None
        self.children.setdefault(req.parent.run_id, []).append(child_id)
        outcome = req.input.get(CHILD_OUTCOME, "succeeds")
        if outcome == "succeeds":
            # Output unique to this child, so the parent's tool result can be matched to it.
            self.orchestrator.advance(
                child_id, to="succeeded", output={"answer": f"from child {child_id}"}
            )
        elif outcome == "fails":
            self.orchestrator.advance(child_id, to="failed", reason="engine.gave_up")

    async def pending_actions(self, spec: EngineRunSpec) -> list[PendingAction]:
        page = await self.orchestrator.list_pending_actions(
            self.person, PendingActionFilter(run_id=spec.run_id), PageParams(limit=100)
        )
        return list(page.items)

    async def operations(self, spec: EngineRunSpec) -> list[LedgerEntry]:
        page = await self.orchestrator.list_run_operations(
            self.boxes[spec.run_id].ctx, spec.run_id, None, PageParams(limit=100)
        )
        return list(page.items)

    async def answer(
        self, spec: EngineRunSpec, action_id: str, decision: Literal["approve", "reject"]
    ) -> None:
        await self.orchestrator.answer_pending_action(
            self.person, action_id, PendingActionAnswer(decision=decision)
        )

    async def child_runs(self, spec: EngineRunSpec) -> list[Run]:
        return [
            await self.orchestrator.get_run(self.person, child)
            for child in self.children.get(spec.run_id, [])
        ]

    async def end_child(
        self, spec: EngineRunSpec, child_id: str, status: Literal["succeeded", "failed"]
    ) -> None:
        self.orchestrator.advance(child_id, to=status)

    def plant_snapshot(self, spec: EngineRunSpec, marker: str) -> SnapshotRef:
        snapshot = SnapshotRef(snapshot_id=new_id("snap"))
        self.boxes[spec.run_id].snapshots[snapshot.snapshot_id] = {"notes.txt": marker}
        return snapshot

    def plant_memory(self, spec: EngineRunSpec, marker: str) -> None:
        thread = spec.memory_binding.thread_id
        assert thread is not None, "plant_memory needs a spec built with memory=True"
        self.memory[thread] = [Message(role="user", parts=[TextPart(text=marker)])]

    def sink_for(self, spec: EngineRunSpec) -> RecordingSink:
        sink = RecordingSink(spec)
        self.sinks.setdefault(spec.run_id, []).append(sink)
        return sink

    async def _recover(self, spec: EngineRunSpec) -> RunRecord:
        """What a resumed box reads, from the same places the real one does: the run's stream as
        M09 holds it (every event any of its boxes stored) for the markers, and M09's own ledger
        for each marked write's state."""
        events = [
            event.model_dump(mode="json")
            for sink in self.sinks.get(spec.run_id, [])
            for event in sink.events
        ]
        steps, marked = read_markers(events)
        box = self.boxes[spec.run_id]
        writes = []
        for item, key, content in marked:
            entry = await self.orchestrator.get_operation(box.ctx, key)
            writes.append(PriorWrite(item, key, content, entry.state))
        return RunRecord(steps=steps, writes=tuple(writes), children=tuple(read_children(events)))

    def inputs_for(
        self, spec: EngineRunSpec, payloads: Sequence[dict[str, Any]] = ()
    ) -> FakeInputSource:
        return FakeInputSource(spec.fencing, payloads)


class TestM07EngineOnMinimal(M07EngineSuite):
    @pytest.fixture
    def harness(self) -> MinimalEngineHarness:
        return MinimalEngineHarness()


# --- what this file claims about itself -------------------------------------------------------


@pytest.fixture
def harness() -> MinimalEngineHarness:
    return MinimalEngineHarness()


def test_the_suite_this_runs_is_the_kernels_and_its_real_only_name_is_skipped_here() -> None:
    assert SUITES[ENGINE_SUITE] is M07EngineSuite
    assert REAL_ONLY == frozenset({"test_no_secret_value_in_events_or_logs"})
    assert MinimalEngineHarness.kind == "fake", "a fake harness is what makes that one skip legal"


def test_each_deferred_name_is_a_real_test_of_the_suite() -> None:
    """A name that stops matching a test of the suite deselects nothing, and the test it was
    standing in for would run unnoticed. Here it fails instead, and the count is exact."""
    assert len(PHASE_3_DEFERRED) == PHASE_3_DEFERRED_COUNT
    for name, deferred in PHASE_3_DEFERRED.items():
        assert callable(getattr(M07EngineSuite, name, None)), name
        assert deferred.owner.strip() and deferred.reason.strip(), name
        assert name not in REAL_ONLY, name


async def test_ledger_calls_carry_the_claims_fencing(harness: MinimalEngineHarness) -> None:
    """The ledger half of the deferred fencing name, measured here: every ``beginOperation`` and
    ``completeOperation`` carries the claim's fencing, under two different generations so a
    hard-coded number fails, and M09 accepted them (a stale one is refused there).

    These specs are fencing 19 and 20, so each run is a **resume** and the engine also reads the
    run's operations before taking a fresh item index (oaf-engines#42). That read carries no
    fencing, which is what ``BoxCall`` documents for a call that has none, and it is named in the
    expected set rather than filtered out of it -- a set this test did not have to state exactly
    would stop telling anyone which calls the box makes.
    """
    plan: list[PlanStep] = [PlanCallTool("tool.send_email"), PlanFinish({"answer": "sent"})]
    for fencing in (19, 20):
        engine = harness.engine(plan)
        spec = harness.spec(fencing=fencing)
        sink = harness.sink_for(spec)
        outcome = await engine.start(spec, sink, harness.inputs_for(spec))
        assert outcome.outcome == "finished"
        assert engine.ledger_calls and engine.completions
        assert {call.fencing for call in engine.ledger_calls} == {fencing}
        assert {done.fencing for done in engine.completions} == {fencing}
        sent = {(c.operation, c.fencing) for c in harness.boxes[spec.run_id].calls}
        assert sent == {
            ("begin_operation", fencing),
            ("complete_operation", fencing),
            ("list_run_operations", None),
        }
        # The calls that DO carry one carry this claim's, which is what the name is about.
        assert {c.fencing for c in harness.boxes[spec.run_id].calls if c.fencing is not None} == {
            fencing
        }
        assert sink.fencings == frozenset({fencing})


async def test_the_engine_never_asks_m09_to_create_a_pending_action(
    harness: MinimalEngineHarness,
) -> None:
    """C44 measured at the box rather than read off the engine's own list: through an approval
    and an unknown outcome, the box's calls to M09 hold reads of pending actions and no create."""
    import asyncio

    plan: list[PlanStep] = [
        PlanCallTool("tool.gated", needs_approval=True),
        PlanFinish({"answer": "done"}),
    ]
    engine = harness.engine(plan)
    spec = harness.spec()
    running = asyncio.create_task(
        engine.start(spec, harness.sink_for(spec), harness.inputs_for(spec))
    )
    try:
        for _ in range(5000):
            opened = [a for a in await harness.pending_actions(spec) if a.status == "open"]
            if opened:
                break
            await asyncio.sleep(0.001)
        assert opened, "M09 never held the approval"
        await harness.answer(spec, opened[0].id, "approve")
        await asyncio.wait_for(running, 5)
    finally:
        running.cancel()
    operations = [c.operation for c in harness.boxes[spec.run_id].calls]
    assert "get_pending_action" in operations, "the engine never waited on M09's action"
    assert "create_pending_action" not in operations
    assert engine.created_actions == []


async def test_a_retried_write_whose_outcome_is_still_unknown_is_never_sent_again(
    harness: MinimalEngineHarness,
) -> None:
    """The email send times out, its reconcile keeps answering ``unknown`` through every ledger
    round, and the agent is told the outcome is unknown. The model then asks for the very same
    send again: it must reach the **same** ledger entry (same item, same key) and so get M09's
    answer for that entry, not a fresh key and ``proceed`` — the email is sent once. The control
    is a different send, which is a new item."""
    send = PlanCallTool("tool.send_email", outcome_unknown=True, has_reconcile=True)
    engine = harness.engine([send, send, PlanFinish({"answer": "gave up on it"})])
    engine._runner.script_reconcile("tool.send_email", ReconcileOutcome(outcome="unknown"))
    spec = harness.spec(max_steps=10)
    sink = harness.sink_for(spec)
    outcome = await engine.start(spec, sink, harness.inputs_for(spec))

    assert outcome.outcome == "finished"
    assert engine.tool_executions == ["tool.send_email"], "the unknown send was sent again"
    assert {i.item_index for i in engine.ledger_calls} == {0}
    first, second = engine.returned_to_agent
    assert first.error is not None and second.error is not None

    other = harness.engine([send, PlanCallTool("tool.send_other"), PlanFinish({"answer": "x"})])
    other._runner.script_reconcile("tool.send_email", ReconcileOutcome(outcome="unknown"))
    ospec = harness.spec(max_steps=10)
    await other.start(ospec, harness.sink_for(ospec), harness.inputs_for(ospec))
    assert {i.item_index for i in other.ledger_calls} == {0, 1}


async def test_after_a_resume_an_unknown_write_asked_for_in_another_order_is_not_sent_again(
    harness: MinimalEngineHarness,
) -> None:
    """Write A completes and write B's outcome stays unknown in the first box. The run is resumed
    in a fresh box, which rebuilds the writes from the record (write markers, M09's ledger). Its
    model asks for another write C first, then A, then B: C is a new item, A gets its stored
    result and runs nowhere, and B reaches its own unsettled entry and is **not** sent again."""
    a = PlanCallTool("tool.write_a")
    b = PlanCallTool("tool.write_b", outcome_unknown=True, has_reconcile=True)
    c = PlanCallTool("tool.write_c")
    first = harness.engine([a, b, PlanFinish({"answer": "first box"})])
    first._runner.script_reconcile("tool.write_b", ReconcileOutcome(outcome="unknown"))
    spec = harness.spec(max_steps=20)
    await first.start(spec, harness.sink_for(spec), harness.inputs_for(spec))
    assert first.tool_executions == ["tool.write_a", "tool.write_b"]

    second = harness.engine([c, a, b, PlanFinish({"answer": "second box"})])
    second._runner.script_reconcile("tool.write_b", ReconcileOutcome(outcome="unknown"))
    snapshot = SnapshotRef(snapshot_id=new_id("snap"))
    outcome = await second.resume(spec, snapshot, harness.sink_for(spec), harness.inputs_for(spec))

    assert outcome.outcome == "finished"
    assert second.tool_executions == ["tool.write_c"], "a write of the first box ran again"
    items = {i.tool.tool_id: i.item_index for i in second.ledger_calls}
    assert items == {"tool.write_c": 2, "tool.write_a": 0, "tool.write_b": 1}
    stored_a, unknown_b = second.returned_to_agent[1], second.returned_to_agent[2]
    assert stored_a.error is None and unknown_b.error is not None


async def test_a_record_that_cannot_be_read_stops_the_box_before_anything_is_reported(
    harness: MinimalEngineHarness,
) -> None:
    """ "Could not read" is never "nothing happened": a resume whose record read fails raises
    out of ``resume`` with nothing sent, rather than starting with a fresh budget and no writes."""

    async def unreadable(spec: EngineRunSpec) -> RunRecord:
        raise ApiError("run.ledger_unreachable", status=503)

    engine = harness.engine([PlanFinish({"answer": "x"})])
    engine._recover = unreadable
    spec = harness.spec()
    sink = harness.sink_for(spec)
    with pytest.raises(ApiError):
        await engine.resume(
            spec, SnapshotRef(snapshot_id=new_id("snap")), sink, harness.inputs_for(spec)
        )
    assert sink.events == []
