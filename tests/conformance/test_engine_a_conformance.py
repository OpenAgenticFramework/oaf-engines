# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``M07EngineSuite`` against ``EngineA``, with a recorded CLI output stream in place of
opencode.

**Why a second coding engine runs the whole suite rather than a few tests of its own.** The claim
behind oaf-engines#21 is that a coding engine is the shared half plus two modules, so the second
one answers M07's contract without a gate, a toolset or an adapter of its own. That claim is
exactly what this suite measures, and it is the only thing that measures it: a file of hand-picked
tests would pass on the engine's good behaviour in the cases its author thought of.

The harness is the first coding engine's, one level up: a real ``FakeOrchestrator`` per run, the
kernel's ``FakeBox`` as the engine's M09 client, M05's ``FakeToolRunner`` for the pinned tools. What
changes is the **stream** — a plan becomes a script for ``tests.engine_a.fake_cli``, which prints
what opencode prints:

=======================================  =======================================================
plan step                                what the CLI does
=======================================  =======================================================
``PlanLog(line)``                        a finished text part
``PlanReport("run.progress.reported")``  calls the toolset's ``report_progress``
``PlanCallTool(tool_id)``                a model call, then that pinned tool through the toolset
``PlanCallModel()``                      a model call (``fails``: the provider route answers 500;
                                         ``spend_refused``: the broker's max-spend refusal)
``PlanFinish(output, tokens)``           a model call reporting those counts, then the answer as
                                         the last text part — this CLI prints no closing line
``PlanFail("engine.llm_error")``         a model call the provider route fails
``PlanFail("engine.output_invalid")``    an answer that is not JSON, again after the repair turn
``PlanHitLimit("max_steps")``            model calls until the step gate refuses one
=======================================  =======================================================

Every model call goes through the engine's real step gate — on ``openai_chat``, which is the
protocol this engine declares and the suite's own — to a mock provider route, and every tool call
through the engine's real toolset socket.

The ten deselected names are the first coding engine's ten, for the same reasons
(``ENGINE_A_DEFERRED`` in ``conftest.py``): one CLI session per run, pinned
to one model.
"""

import json
import tempfile
from collections.abc import Sequence
from typing import Any

import pytest
from oaf_kernel.contracts.m05_tools import ToolDescriptor, ToolRunner
from oaf_kernel.contracts.m07_engines import (
    OPTIONAL_EVENTS,
    EngineDescriptor,
    EngineOutcome,
    EngineRunSpec,
    EventSink,
    InputSource,
    SnapshotRef,
)
from oaf_kernel.contracts.m09_orchestrator import PendingActionCreate, ToolPin
from oaf_kernel.fakes.m07_engines import FakeBox
from oaf_kernel.providers import ProviderProtocol
from oaf_kernel.testing.harness import SUITES
from oaf_kernel.testing.m07_engines import (
    DEFAULT_SETTING,
    ENGINE_SUITE,
    PROTOCOL,
    REAL_ONLY,
    M07EngineSuite,
    PlanCallModel,
    PlanCallTool,
    PlanFail,
    PlanFinish,
    PlanHitLimit,
    PlanLog,
    PlanReport,
    PlanStep,
)

from oaf_engines.engine_a import ENGINE_ID, EngineA
from oaf_engines.harness.record import RunRecord, read_effects
from oaf_engines.minimal.engine import IMAGE_DIGEST_UNSET
from oaf_engines.minimal.tools import wire_name
from tests.coding.provider import mock_provider
from tests.conformance.test_minimal_conformance import (
    CALL_INPUT,
    MinimalEngineHarness,
    _pin,
)
from tests.engine_a.fake_cli import Crash, FakeCli, Model, Say, Step, Tool

#: The output schema every spec here carries (module docstring).
SCHEMA: dict[str, Any] = {"type": "object"}

#: The counts a step reports when the plan does not say: none, so a run whose plan named no tokens
#: ends with ``usage`` unknown rather than with a number nobody measured.
NO_COUNTS = Model(reports_tokens=False)


def script_of(plan: Sequence[PlanStep]) -> tuple[list[Step], list[Step]]:
    """The fake CLI's script for a plan, and its script for a repair turn."""
    script: list[Step] = []
    repair: list[Step] = []
    finished = False
    for step in plan:
        match step:
            case PlanLog(line=line):
                script.append(Say(line))
            case PlanReport(event_type="run.progress.reported"):
                script.append(Tool("report_progress", {"message": "planted progress"}))
            case PlanCallTool(tool_id=tool_id):
                script += [NO_COUNTS, Tool(wire_name(tool_id), dict(CALL_INPUT))]
            case PlanCallModel(fails=None):
                script.append(NO_COUNTS)
            case PlanCallModel(fails="spend_refused"):
                script.append(Model(spend_refused=True))
            case PlanCallModel():
                script.append(Model(fails=True))
            case PlanFinish(output=output, tokens=tokens):
                counts = (
                    NO_COUNTS
                    if tokens is None
                    else Model(
                        tokens={
                            "input": tokens[0],
                            "output": tokens[1],
                            "reasoning": 0,
                            "cache": {"read": 0, "write": 0},
                        }
                    )
                )
                # The answer is the last text the CLI wrote: there is no closing line to write.
                script += [counts, Say(json.dumps(output))]
                finished = True
            case PlanFail(code="engine.llm_error"):
                script.append(Model(fails=True))
            case PlanFail(code="engine.output_invalid"):
                script += [NO_COUNTS, Say("not json")]
                repair += [NO_COUNTS, Say("still not json")]
                finished = True
            case PlanFail(code=code):
                raise NotImplementedError(f"no CLI stream for {code}")
            case PlanHitLimit(limit="max_steps"):
                script += [NO_COUNTS] * 100
            case _:
                # Input, knowledge and child agents: names this file deselects.
                continue
    if not finished:
        # A CLI whose model stops without an answer writes no text part and exits non-zero.
        script.append(Crash(1))
    return script, repair


class _HarnessPlatform:
    """The toolset's platform over the run's ``FakeBox``: pending actions in M09, files kept."""

    def __init__(self, box: FakeBox) -> None:
        self.box = box
        self.saved: list[tuple[str, str, bytes]] = []

    async def create_pending_action(self, req: PendingActionCreate) -> Any:
        return await self.box.create_pending_action(req)

    async def wait_for_answer(self, action_id: str) -> Any:
        return await self.box.wait_for_answer(action_id)

    async def create_file(self, name: str, content_type: str, size: int) -> str:
        self.saved.append((name, content_type, b""))
        return f"fil_planted_{len(self.saved)}"

    async def upload_file(self, file_id: str, content_type: str, data: bytes) -> None:
        return None


class PlannedEngineA(EngineA):
    """``EngineA`` with the plan's tools pinned on the spec, as ``PlannedEngine`` does."""

    def __init__(self, pins: Sequence[ToolPin], runner: Any, **kw: Any) -> None:
        super().__init__(**kw)
        self._pins = tuple(pins)
        self._runner = runner

    def _pinned(self, spec: EngineRunSpec) -> EngineRunSpec:
        from oaf_kernel.contracts.m06_agents import PinnedAgentTool

        tools = tuple(PinnedAgentTool(pin=pin) for pin in self._pins)
        definition = spec.definition.model_copy(update={"tools": tools})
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
        from tests.conformance.test_minimal_conformance import STEP_TOOL

        return [call.tool_id for call in self._runner.calls if call.tool_id != STEP_TOOL]


class EngineAHarness(MinimalEngineHarness):
    """The box harness around a real ``EngineA`` and a fake opencode."""

    def __init__(self) -> None:
        super().__init__()
        self.clis: list[FakeCli] = []

    def engine(
        self,
        plan: Sequence[PlanStep],
        *,
        optional_events: frozenset[str] = OPTIONAL_EVENTS,
        can_resume: bool = True,
        supported_settings: frozenset[str] = frozenset({DEFAULT_SETTING}),
        supported_provider_protocols: frozenset[ProviderProtocol] = frozenset({PROTOCOL}),
    ) -> PlannedEngineA:
        descriptor = EngineDescriptor(
            engine_id=ENGINE_ID,
            version="0.1.0-conformance",
            image_digest=IMAGE_DIGEST_UNSET,
            optional_events=optional_events,
            can_resume=can_resume,
            supported_settings=supported_settings,
            supported_provider_protocols=supported_provider_protocols,
            needs_workspace=True,
        )
        steps, descriptors, runner = self.plant_tools(plan)
        script, repair = script_of(plan)
        cli = FakeCli(script, repair)
        self.clis.append(cli)

        async def prepare(runner: ToolRunner, pins: Sequence[ToolPin]) -> list[ToolDescriptor]:
            return descriptors

        return PlannedEngineA(
            [_pin(tool_id) for tool_id in steps],
            runner,
            descriptor=descriptor,
            launcher=cli,
            platform_factory=lambda spec: _HarnessPlatform(self.boxes[spec.run_id]),
            gate_transport=mock_provider(),
            box_env={"PATH": "/usr/bin:/bin"},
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
        built = super().spec(fencing=fencing, max_steps=max_steps, fallback=fallback, memory=memory)
        definition = built.definition.model_copy(
            update={"output_schema": SCHEMA, "engine_id": ENGINE_ID}
        )
        workspace = tempfile.mkdtemp(prefix="oaf-opencode-conformance-")
        return built.model_copy(update={"definition": definition, "workspace_path": workspace})

    async def _recover(self, spec: EngineRunSpec) -> RunRecord:
        record = await super()._recover(spec)
        events = [
            event.model_dump(mode="json")
            for sink in self.sinks.get(spec.run_id, [])
            for event in sink.events
        ]
        return RunRecord(
            steps=record.steps, writes=record.writes, effects=tuple(read_effects(events))
        )


class TestM07EngineOnEngineA(M07EngineSuite):
    @pytest.fixture
    def harness(self) -> EngineAHarness:
        return EngineAHarness()


# --- what this file claims about itself -------------------------------------------------------


def test_the_suite_this_runs_is_the_kernels_and_its_harness_is_a_fake_one() -> None:
    assert SUITES[ENGINE_SUITE] is M07EngineSuite
    assert REAL_ONLY == frozenset({"test_no_secret_value_in_events_or_logs"})
    assert EngineAHarness.kind == "fake"


def test_each_engine_a_deferred_name_is_a_real_test_of_the_suite() -> None:
    """A deselection that matches nothing deselects nothing and reads as a pass. Each name here
    must be a real test of the suite, and the count must be the number deselected."""
    from tests.conformance.conftest import ENGINE_A_DEFERRED, ENGINE_A_DEFERRED_COUNT

    names = {name for name in dir(M07EngineSuite) if name.startswith("test_")}
    assert set(ENGINE_A_DEFERRED) <= names, set(ENGINE_A_DEFERRED) - names
    assert len(ENGINE_A_DEFERRED) == ENGINE_A_DEFERRED_COUNT


async def test_this_engine_supplies_every_optional_event_its_descriptor_declares() -> None:
    """The descriptor's four optional events, driven in one run of this engine: the step gate's
    ``run.llm_call.completed``, the toolset's ``run.progress.reported``, and
    ``run.tool_call.started`` / ``.completed`` for a pinned tool run through the toolset into M09's
    ledger. A descriptor that declares an event the engine cannot produce is a promise to the run
    page that nothing will keep, so this is the measurement behind
    ``EngineA.SUPPLIED_OPTIONAL_EVENTS``."""
    from oaf_engines.engine_a.adapter import SUPPLIED_OPTIONAL_EVENTS

    harness = EngineAHarness()
    plan: list[PlanStep] = [
        PlanReport("run.progress.reported"),
        PlanCallTool("tool.read"),
        PlanFinish({"answer": "done"}, tokens=(31, 12)),
    ]
    engine = harness.engine(plan)
    spec = harness.spec(max_steps=20)
    sink = harness.sink_for(spec)
    outcome = await engine.start(spec, sink, harness.inputs_for(spec))
    assert outcome.outcome == "finished", outcome
    sent = set(sink.types) & SUPPLIED_OPTIONAL_EVENTS
    assert sent == SUPPLIED_OPTIONAL_EVENTS, SUPPLIED_OPTIONAL_EVENTS - sent
    assert engine.tool_executions == ["tool.read"]
