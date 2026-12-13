# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The four engine invariants, each with a **mutated** test beside it.

The engine's docstrings name four rules it must never drift off, whichever CLI it runs:

1. no model call past ``max_steps``;
2. no silent model switch;
3. no write and no toolset effect sent again after an unknown outcome;
4. one approval gate, and it is M09's ``beginOperation`` (C44).

Each is written here as a ``check_`` coroutine, and each is used **twice**: once against the engine
as it is, and once against the engine with the one place that holds the rule taken away. The second
test passes only when the check *fails* — which is the only way to know the check can see the rule
broken. A check that passes both ways proves nothing, and that is not a theoretical worry: the
conformance suite's "the engine creates no approval of its own" read a list of pending actions the
engine had no code path to fill, so it held for a coding engine by accident until this split made
the toolset's own ``form`` action record itself.

The mutation is always a **single** guard, named in the base's docstring table, so a reader can see
which line each invariant hangs on:

* ``ModelGate._step_allowed`` (1), ``ModelGate._model_allowed`` (2);
* ``CodingCliEngine._unsettled_item`` (3);
* ``coding.adapter.PENDING_ACTION_KIND`` and ``OfferedTool.writes`` (4, its two halves).
"""

import asyncio
from pathlib import Path
from typing import Any

import pytest
from oaf_kernel.contracts.m07_engines import EngineRunSpec, LimitReached
from oaf_kernel.fakes.m07_engines import FakeInputSource
from oaf_kernel.testing.m07_engines import PlanCallTool, PlanFinish, PlanStep

from oaf_engines.coding import adapter as base
from oaf_engines.coding.adapter import CodingCliEngine
from oaf_engines.coding.gate import ModelGate
from oaf_engines.harness.record import RunRecord, read_effects, read_markers
from oaf_engines.minimal.tools import OfferedTool
from tests.conformance.test_engine_a_conformance import EngineAHarness
from tests.engine_a.conftest import RecordingPlatform, build_engine, engine_a_spec, unknown_outcome
from tests.engine_a.fake_cli import FakeCli, Finish, Model, Tool
from tests.minimal.conftest import RecordingSink

_WAIT_S = 10.0


async def _run(engine: Any, spec: EngineRunSpec) -> tuple[Any, RecordingSink]:
    sink = RecordingSink(spec)
    outcome = await engine.start(spec, sink, FakeInputSource(spec.fencing, ()))
    return outcome, sink


async def _until(condition: Any, running: "asyncio.Task[Any]| None" = None) -> None:
    """Wait for ``condition()``, asserting rather than hanging: a mutated engine that never gets
    there must fail the check, not stall the suite."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + _WAIT_S
    while not condition():
        assert running is None or not running.done(), "the engine ended before it got there"
        assert loop.time() < deadline, "the engine never got there"
        await asyncio.sleep(0.002)


# --- 1. no model call past max_steps ----------------------------------------------------------


async def check_no_model_call_past_max_steps(workspace: Path) -> None:
    """With two steps left and a CLI that tries three calls, the third never reaches the provider
    and the run ends ``limit_reached(max_steps)``."""
    seen: list[dict[str, Any]] = []
    cli = FakeCli([Model(), Model(), Model(), Finish("too late")])
    spec = engine_a_spec(workspace)
    spec = spec.model_copy(update={"limits": spec.limits.model_copy(update={"max_steps": 2})})
    outcome, sink = await _run(build_engine(cli, seen=seen), spec)
    assert outcome == LimitReached(limit="max_steps")
    assert len(seen) == 2, "a model call was sent past max_steps"
    assert cli.processes[0].model_answers == [200, 200, 400]
    steps, _ = read_markers([e.model_dump(mode="json") for e in sink.events])
    assert steps == 2


async def test_no_model_call_past_max_steps(tmp_path: Path) -> None:
    await check_no_model_call_past_max_steps(tmp_path)


async def test_the_max_steps_check_fails_without_the_gates_step_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ModelGate, "_step_allowed", lambda self: True)
    with pytest.raises(AssertionError):
        await check_no_model_call_past_max_steps(tmp_path)


# --- 2. no silent model switch ----------------------------------------------------------------


async def check_no_silent_model_switch(workspace: Path) -> None:
    """A CLI that names a model other than the pinned one is refused locally: nothing reaches the
    provider route, and the run fails ``engine.llm_error``."""
    seen: list[dict[str, Any]] = []
    cli = FakeCli([Model(model="another-model"), Finish("x")])
    outcome, _ = await _run(build_engine(cli, seen=seen), engine_a_spec(workspace))
    assert seen == [], "a call naming another model was forwarded to the provider"
    assert outcome.outcome == "failed" and outcome.code == "engine.llm_error"


async def test_no_silent_model_switch(tmp_path: Path) -> None:
    await check_no_silent_model_switch(tmp_path)


async def test_the_model_switch_check_fails_without_the_gates_model_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ModelGate, "_model_allowed", lambda self, named: True)
    with pytest.raises(AssertionError):
        await check_no_silent_model_switch(tmp_path)


# --- 3. nothing sent again after an unknown outcome -------------------------------------------


async def check_an_unknown_effect_is_never_sent_again(workspace: Path) -> None:
    """A ``save_artifact`` whose outcome is unknown is not sent again — not by the same box when
    the agent asks for it again, and not by a box started afterwards from the run's record."""
    (workspace / "out.txt").write_text("result")
    attempts: list[str] = []
    platform = RecordingPlatform()

    async def flaky(name: str, content_type: str, size: int) -> str:
        attempts.append(name)
        raise unknown_outcome()

    platform.create_file = flaky  # type: ignore[method-assign]
    save = Tool("save_artifact", {"path": "out.txt"})
    cli = FakeCli([Model(), save, Model(), save, Model(), Finish("gave up")])
    spec = engine_a_spec(workspace)
    outcome, sink = await _run(build_engine(cli, platform), spec)
    assert outcome.outcome == "finished"
    assert attempts == ["out.txt"], "the unknown effect was sent again in the same box"
    assert [a["is_error"] for a in cli.processes[0].tool_answers] == [True, True]

    events = [e.model_dump(mode="json") for e in sink.events]
    steps, _ = read_markers(events)
    record = RunRecord(steps=steps, effects=tuple(read_effects(events)))
    assert [(e.item, e.settled) for e in record.effects] == [(0, False)]

    async def recover(spec: EngineRunSpec) -> RunRecord:
        return record

    later = RecordingPlatform()
    again = FakeCli([Model(), save, Model(), Finish("x")])
    await _run(build_engine(again, later, recover=recover), spec)
    assert later.created == [], "a later box sent the unknown effect again"


async def test_an_unknown_effect_is_never_sent_again(tmp_path: Path) -> None:
    await check_an_unknown_effect_is_never_sent_again(tmp_path)


async def test_the_unknown_effect_check_fails_without_the_unsettled_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(CodingCliEngine, "_unsettled_item", lambda self, content: None)
    with pytest.raises(AssertionError):
        await check_an_unknown_effect_is_never_sent_again(tmp_path)


# --- 4. one approval gate, and it is M09's ----------------------------------------------------


async def check_the_engines_own_action_is_a_question_never_an_approval(workspace: Path) -> None:
    """The only pending action a coding engine creates is the ``form`` behind "ask the human".
    Never an approval: M09's ``beginOperation`` is the one gate, and an approval the engine made
    itself would be a second gate nobody else can see."""
    platform = RecordingPlatform()
    question = {"question": "Which branch?", "choices": ["main", "dev"]}
    cli = FakeCli([Model(), Tool("ask_human", question), Model(), Finish("used dev")])
    engine = build_engine(cli, platform)
    spec = engine_a_spec(workspace)
    running = asyncio.create_task(_run(engine, spec))
    try:
        await _until(lambda: platform.waits, running)
        platform.answer("pac_planted_1", {"answer": "dev"})
        outcome, _ = await asyncio.wait_for(running, _WAIT_S)
    finally:
        running.cancel()
    assert outcome.outcome == "finished"
    assert [a.kind for a in platform.asked] == ["form"]
    assert [a.kind for a in engine.created_actions] == ["form"]
    assert not [a for a in engine.created_actions if a.kind == "tool_approval"]


async def test_the_engines_own_action_is_a_question_never_an_approval(tmp_path: Path) -> None:
    await check_the_engines_own_action_is_a_question_never_an_approval(tmp_path)


async def test_the_approval_check_fails_when_the_engine_creates_an_approval_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(base, "PENDING_ACTION_KIND", "tool_approval")
    with pytest.raises(AssertionError):
        await check_the_engines_own_action_is_a_question_never_an_approval(tmp_path)


async def check_a_write_is_gated_by_m09_and_nothing_else() -> None:
    """A pinned write/act tool the CLI calls through the toolset reaches M09's ledger first: with
    approval required the engine executes nothing and waits for a person, M09 holds the
    ``tool_approval``, and the call runs once the answer arrives."""
    harness = EngineAHarness()
    plan: list[PlanStep] = [
        PlanCallTool("tool.gated", needs_approval=True),
        PlanFinish({"answer": "done"}),
    ]
    engine = harness.engine(plan)
    spec = harness.spec(max_steps=20)
    sink = harness.sink_for(spec)
    running = asyncio.create_task(engine.start(spec, sink, harness.inputs_for(spec)))
    try:
        held: list[Any] = []

        async def opened() -> bool:
            held[:] = [
                a
                for a in await harness.pending_actions(spec)
                if a.kind == "tool_approval" and a.status == "open"
            ]
            return bool(held)

        loop = asyncio.get_running_loop()
        deadline = loop.time() + _WAIT_S
        while not await opened():
            assert not running.done(), "the engine ended without meeting M09's gate"
            assert loop.time() < deadline, "M09 never held an approval for the write"
            await asyncio.sleep(0.002)
        assert engine.tool_executions == [], "the write ran before anyone approved it"
        assert [i.tool.tool_id for i in engine.ledger_calls] == ["tool.gated"]
        await harness.answer(spec, held[0].id, "approve")
        outcome = await asyncio.wait_for(running, _WAIT_S)
    finally:
        running.cancel()
    assert outcome.outcome == "finished"
    assert engine.tool_executions == ["tool.gated"]
    assert not [a for a in engine.created_actions if a.kind == "tool_approval"]


async def test_a_write_is_gated_by_m09_and_nothing_else() -> None:
    await check_a_write_is_gated_by_m09_and_nothing_else()


async def test_the_gate_check_fails_when_a_write_does_not_reach_the_ledger(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mutation is the engine deciding a write/act call is not one: it then runs directly, so
    it never meets M09's gate and no approval is ever held."""
    monkeypatch.setattr(OfferedTool, "writes", property(lambda self: False))
    with pytest.raises(AssertionError):
        await check_a_write_is_gated_by_m09_and_nothing_else()
