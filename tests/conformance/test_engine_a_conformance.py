# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``M07EngineSuite`` against ``EngineA``, with a recorded CLI output stream in place of the CLI.

The harness is the minimal engine's (``MinimalEngineHarness``): a real ``FakeOrchestrator`` per run,
the kernel's ``FakeBox`` as the engine's M09 client, M05's ``FakeToolRunner`` for the pinned tools.
What changes is what drives the engine. A plan becomes a **script for the fake CLI**
(``tests.engine_a.fake_cli``) — the stream the real CLI writes, interleaved with the calls it makes:

=====================================  ==========================================================
plan step                              what the CLI does
=====================================  ==========================================================
``PlanLog(line)``                      an assistant text line
``PlanReport("run.progress.reported")``  calls the toolset's ``report_progress``
``PlanCallTool(tool_id)``              a model call, then calls that pinned tool through the toolset
``PlanCallModel()``                    a model call (``fails``: the provider route answers 500;
                                       ``spend_refused``: the broker's max-spend refusal)
``PlanFinish(output, tokens)``         a model call, then a result holding the output as JSON
``PlanFail("engine.llm_error")``       a model call the provider route fails
``PlanFail("engine.output_invalid")``  a model call and an answer that is not JSON, again after
                                       the repair turn
``PlanHitLimit("max_steps")``          model calls until the step gate refuses one
=====================================  ==========================================================

Every model call goes through the engine's real step gate to a mock provider route, and every tool
call through the engine's real toolset socket. The suite's provider protocol is ``openai_chat``, so
this file is also where the engine is measured end to end on a protocol that is not the pinned
CLI's own (``coding.protocols``); the unit tests of each protocol are in ``tests/coding``.

Each spec carries a workspace and the output schema ``{"type": "object"}``: engine A's answer is
the CLI's text, and the schema is how a plan can make that answer invalid.

Ten names are deselected (``ENGINE_A_DEFERRED`` in ``conftest.py``), each with its reason; the one
``REAL_ONLY`` name is skipped, as for the minimal engine.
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
from oaf_kernel.fakes.m05_tools import FakeToolRunner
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

from oaf_engines.coding.protocols import GATE_PROTOCOLS
from oaf_engines.engine_a import ENGINE_ID, EngineA
from oaf_engines.harness.record import RunRecord, read_effects, read_markers
from oaf_engines.minimal.engine import IMAGE_DIGEST_UNSET
from oaf_engines.minimal.tools import wire_name
from tests.conformance.conftest import ENGINE_A_DEFERRED, ENGINE_A_DEFERRED_COUNT
from tests.conformance.test_minimal_conformance import (
    CALL_INPUT,
    STEP_TOOL,
    MinimalEngineHarness,
    _pin,
)
from tests.engine_a.fake_cli import Crash, FakeCli, Finish, Model, Say, Step, Tool, mock_provider

#: The output schema every spec here carries (module docstring).
SCHEMA: dict[str, Any] = {"type": "object"}


def script_of(plan: Sequence[PlanStep]) -> tuple[list[Step], list[Step]]:
    """The fake CLI's script for a plan, and its script for a repair turn."""
    script: list[Step] = []
    repair: list[Step] = []
    for step in plan:
        match step:
            case PlanLog(line=line):
                script.append(Say(line))
            case PlanReport(event_type="run.progress.reported"):
                script.append(Tool("report_progress", {"message": "planted progress"}))
            case PlanCallTool(tool_id=tool_id):
                script += [Model(), Tool(wire_name(tool_id), dict(CALL_INPUT))]
            case PlanCallModel(fails=None):
                script.append(Model())
            case PlanCallModel(fails="spend_refused"):
                script.append(Model(spend_refused=True))
            case PlanCallModel():
                script.append(Model(fails=True))
            case PlanFinish(output=output, tokens=tokens):
                usage = (
                    None
                    if tokens is None
                    else {"input_tokens": tokens[0], "output_tokens": tokens[1]}
                )
                script += [Model(), Finish(json.dumps(output), usage)]
            case PlanFail(code="engine.llm_error"):
                script.append(Model(fails=True))
            case PlanFail(code="engine.output_invalid"):
                script += [Model(), Finish("not json")]
                repair += [Model(), Finish("still not json")]
            case PlanFail(code=code):
                raise NotImplementedError(f"no CLI stream for {code}")
            case PlanHitLimit(limit="max_steps"):
                script += [Model()] * 100
            case _:
                # Input, knowledge and child agents: names this file deselects.
                continue
    if not script or not isinstance(script[-1], Finish):
        # A CLI whose model stops without an answer ends without a result line.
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

    def __init__(self, pins: Sequence[ToolPin], runner: FakeToolRunner, **kw: Any) -> None:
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
        return [call.tool_id for call in self._runner.calls if call.tool_id != STEP_TOOL]


class EngineAHarness(MinimalEngineHarness):
    """The box harness around a real ``EngineA`` and a fake CLI."""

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
        # The suite's protocol is ``openai_chat``, so the step gate serves this run on that
        # protocol's path and the fake CLI posts there: a CLI that spoke another protocol's path
        # would be answered 404 by the gate, as a real one would.
        cli = FakeCli(script, repair, call_path=GATE_PROTOCOLS[PROTOCOL].call_path)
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
        workspace = tempfile.mkdtemp(prefix="oaf-engine-a-conformance-")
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
    assert len(ENGINE_A_DEFERRED) == ENGINE_A_DEFERRED_COUNT
    for name, deferred in ENGINE_A_DEFERRED.items():
        assert callable(getattr(M07EngineSuite, name, None)), name
        assert deferred.owner.strip() and deferred.reason.strip(), name
        assert name not in REAL_ONLY, name


async def test_every_model_call_of_the_suite_went_through_the_gate_with_a_marker_first() -> None:
    """The step markers are what a later box counts: one per model call, written before it."""
    harness = EngineAHarness()
    plan: list[PlanStep] = [PlanCallModel(), PlanCallModel(), PlanFinish({"answer": "x"})]
    engine = harness.engine(plan)
    spec = harness.spec(max_steps=10)
    sink = harness.sink_for(spec)
    outcome = await engine.start(spec, sink, harness.inputs_for(spec))
    assert outcome.outcome == "finished"
    steps, _ = read_markers([e.model_dump(mode="json") for e in sink.events])
    assert steps == len(engine.llm_calls) == 3
