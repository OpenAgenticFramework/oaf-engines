# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``M07EngineSuite`` against ``AcpEngine``, with ``tests/acp/fake_agent.py`` as the ACP tool.

The twin of ``test_engine_a_conformance.py``: the same harness one level up, and a plan becomes a
script for the fake ACP tool, which is a real child process speaking ACP to the engine:

=======================================  =======================================================
plan step                                what the tool does
=======================================  =======================================================
``PlanLog(line)``                        a thought (a message would be taken for the answer)
``PlanReport("run.progress.reported")``  calls the toolset's ``report_progress``
``PlanCallTool(tool_id)``                a model call, then that pinned tool through the toolset
``PlanCallModel()``                      a model call (``fails``, ``spend_refused`` as engine A)
``PlanFinish(output, tokens)``           a model call, then the answer as its last message
``PlanFail("engine.llm_error")``         a model call the provider route fails
``PlanFail("engine.output_invalid")``    an answer that is not JSON, again after the repair turn
``PlanHitLimit("max_steps")``            model calls until the step gate refuses one
=======================================  =======================================================

The deselected names are engine A's ten, for the same reasons, plus one of its own
(``ACP_DEFERRED`` in ``conftest.py``): ACP reports no token counts, so a run's usage is unknown.
"""

import json
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from oaf_kernel.contracts.m05_tools import ToolDescriptor, ToolRunner
from oaf_kernel.contracts.m07_engines import (
    OPTIONAL_EVENTS,
    BoxRoute,
    EngineOutcome,
    EngineRunSpec,
    EventSink,
    InputSource,
    SnapshotRef,
)
from oaf_kernel.contracts.m09_orchestrator import ToolPin
from oaf_kernel.providers import ProviderProtocol
from oaf_kernel.testing.harness import SUITES
from oaf_kernel.testing.m07_engines import (
    DEFAULT_SETTING,
    ENGINE_SUITE,
    PROTOCOL,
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

from oaf_engines.acp.engine import AcpEngine
from oaf_engines.acp.settings import AcpTool
from oaf_engines.harness.record import RunRecord, read_effects
from oaf_engines.minimal.tools import wire_name
from tests.acp.conftest import fake_tool
from tests.coding.provider import mock_provider
from tests.conformance.test_engine_a_conformance import SCHEMA, _HarnessPlatform
from tests.conformance.test_minimal_conformance import (
    CALL_INPUT,
    MinimalEngineHarness,
    _pin,
)

MODEL: dict[str, Any] = {"model": {}}


def script_of(plan: Sequence[PlanStep]) -> dict[str, Any]:
    """The fake ACP tool's script for a plan."""
    steps: list[dict[str, Any]] = []
    repair: list[dict[str, Any]] = []
    finished = False
    for step in plan:
        match step:
            case PlanLog(line=line):
                steps.append({"think": line})
            case PlanReport(event_type="run.progress.reported"):
                steps.append(
                    {"tool": {"name": "report_progress", "arguments": {"message": "planted"}}}
                )
            case PlanCallTool(tool_id=tool_id):
                steps += [MODEL, {"tool": {"name": wire_name(tool_id), "arguments": CALL_INPUT}}]
            case PlanCallModel(fails=None):
                steps.append(MODEL)
            case PlanCallModel(fails="spend_refused"):
                steps.append({"model": {"spend_refused": True}})
            case PlanCallModel():
                steps.append({"model": {"fails": True}})
            case PlanFinish(output=output):
                steps += [MODEL, {"say": json.dumps(output)}]
                finished = True
            case PlanFail(code="engine.llm_error"):
                steps.append({"model": {"fails": True}})
            case PlanFail(code="engine.output_invalid"):
                steps += [MODEL, {"say": "not json"}]
                repair += [MODEL, {"say": "still not json"}]
                finished = True
            case PlanFail(code=code):
                raise NotImplementedError(f"no ACP script for {code}")
            case PlanHitLimit(limit="max_steps"):
                steps += [MODEL] * 100
            case _:
                continue
    if not finished:
        steps.append({"exit": 1})
    return {"load_session": True, "steps": steps, "repair": repair}


class PlannedAcpEngine(AcpEngine):
    """``AcpEngine`` with the plan's tools pinned on the spec, as ``PlannedEngineA`` does."""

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


class AcpHarness(MinimalEngineHarness):
    """The box harness around a real ``AcpEngine`` and the fake ACP tool."""

    def __init__(self, protocol: ProviderProtocol = PROTOCOL) -> None:
        super().__init__()
        self.protocol = protocol
        self.scripts = Path(tempfile.mkdtemp(prefix="oaf-acp-conformance-scripts-"))
        self.tools: list[AcpTool] = []

    def engine(
        self,
        plan: Sequence[PlanStep],
        *,
        optional_events: frozenset[str] = OPTIONAL_EVENTS,
        can_resume: bool = True,
        supported_settings: frozenset[str] = frozenset({DEFAULT_SETTING}),
        supported_provider_protocols: frozenset[ProviderProtocol] | None = None,
    ) -> PlannedAcpEngine:
        tool = fake_tool(
            self.scripts,
            script_of(plan),
            protocol=self.protocol,
            name=f"fake-acp-{len(self.tools)}",
        )
        self.tools.append(tool)
        descriptor = tool.descriptor().model_copy(
            update={
                "engine_id": "engine_a.fake_acp",
                "version": "0.1.0-conformance",
                "optional_events": optional_events,
                "can_resume": can_resume,
                "supported_settings": supported_settings,
                "supported_provider_protocols": supported_provider_protocols
                or frozenset({self.protocol}),
            }
        )
        steps, descriptors, runner = self.plant_tools(plan)

        async def prepare(runner: ToolRunner, pins: Sequence[ToolPin]) -> list[ToolDescriptor]:
            return descriptors

        return PlannedAcpEngine(
            [_pin(tool_id) for tool_id in steps],
            runner,
            tool=tool,
            descriptor=descriptor,
            platform_factory=lambda spec: _HarnessPlatform(self.boxes[spec.run_id]),
            gate_transport=mock_provider(),
            box_env={"PATH": "/usr/bin:/bin"},
            python=sys.executable,
            protocol_for=lambda spec: self.protocol,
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
            update={"output_schema": SCHEMA, "engine_id": "engine_a.fake_acp"}
        )
        workspace = tempfile.mkdtemp(prefix="oaf-acp-conformance-")
        routes = tuple(
            route.model_copy(update={"protocol": self.protocol})
            if isinstance(route, BoxRoute)
            else route
            for route in built.routes
        )
        return built.model_copy(
            update={"definition": definition, "workspace_path": workspace, "routes": routes}
        )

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


class TestM07EngineOnAcp(M07EngineSuite):
    @pytest.fixture
    def harness(self) -> AcpHarness:
        return AcpHarness()


# --- what this file claims about itself -------------------------------------------------------


def test_the_suite_this_runs_is_the_kernels_and_its_harness_is_a_fake_one() -> None:
    assert SUITES[ENGINE_SUITE] is M07EngineSuite
    assert AcpHarness.kind == "fake"


def test_each_acp_deferred_name_is_a_real_test_of_the_suite() -> None:
    from tests.conformance.conftest import ACP_DEFERRED, ACP_DEFERRED_COUNT

    names = {name for name in dir(M07EngineSuite) if name.startswith("test_")}
    assert set(ACP_DEFERRED) <= names, set(ACP_DEFERRED) - names
    assert len(ACP_DEFERRED) == ACP_DEFERRED_COUNT


@pytest.mark.parametrize("protocol", ["openai_chat", "anthropic_messages"])
async def test_this_engine_supplies_every_optional_event_its_descriptor_declares(
    protocol: ProviderProtocol,
) -> None:
    """The descriptor's four optional events, driven in one run of this engine, on each protocol a
    settings file may name: the measurement behind ``AcpTool.descriptor``'s optional events."""
    harness = AcpHarness(protocol)
    plan: list[PlanStep] = [
        PlanReport("run.progress.reported"),
        PlanCallTool("tool.read"),
        PlanFinish({"answer": "done"}, tokens=(31, 12)),
    ]
    engine = harness.engine(plan)
    declared = harness.tools[-1].descriptor().optional_events
    spec = harness.spec(max_steps=20)
    sink = harness.sink_for(spec)
    outcome = await engine.start(spec, sink, harness.inputs_for(spec))
    assert outcome.outcome == "finished", outcome
    sent = set(sink.types) & declared
    assert sent == declared, declared - sent
    assert engine.tool_executions == ["tool.read"]
