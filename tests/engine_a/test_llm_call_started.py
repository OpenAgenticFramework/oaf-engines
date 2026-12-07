# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Engine A: ``run.llm_call.started`` before every model call the CLI makes (M07 section 2).

The CLI makes its model calls itself, so the event comes from the step gate, which takes the step
and sends it **before** the request leaves the box (``engine_a.gate``). A failed call, a retry and
the structured repair turn are model calls too. A call the gate refuses (another model, no step
left, not the CLI's token) is never sent and gets no event.
"""

from pathlib import Path

from oaf_kernel.contracts.m06_agents import pinned_models
from oaf_kernel.contracts.m07_engines import EngineRunSpec, LimitReached
from oaf_kernel.contracts.m09_orchestrator import (
    LlmCallStartedPayload,
    llm_call_started_names_a_pinned_model,
)
from oaf_kernel.fakes.m07_engines import FakeInputSource

from oaf_engines.harness.record import read_markers
from tests.engine_a.conftest import build_engine, engine_a_spec
from tests.engine_a.fake_cli import FakeCli, Finish, Model
from tests.fixtures import MODEL_NAME, PROVIDER
from tests.minimal.conftest import RecordingSink


async def _run(cli: FakeCli, spec: EngineRunSpec) -> tuple[object, RecordingSink, int]:
    engine = build_engine(cli)
    sink = RecordingSink(spec)
    outcome = await engine.start(spec, sink, FakeInputSource(spec.fencing, ()))
    return outcome, sink, len(engine.llm_calls)


def _started(sink: RecordingSink) -> list[dict[str, object]]:
    return [e.payload for e in sink.events if e.type == "run.llm_call.started"]


async def test_each_model_call_through_the_gate_is_announced_first_with_the_pinned_pair(
    tmp_path: Path,
) -> None:
    """Three calls, the last failing (the provider answers 500, and the session ends): three
    events, the failed call's included because each goes out before its request; valid closed
    payloads naming the pinned provider and model, steps 1..3; and the count a resumed box reads
    back is three."""
    spec = engine_a_spec(tmp_path)
    cli = FakeCli([Model(), Model(), Model(fails=True), Finish("done")])
    outcome, sink, calls = await _run(cli, spec)
    assert outcome.outcome == "failed", outcome  # type: ignore[attr-defined]
    started = _started(sink)
    assert calls == 3 and len(started) == 3
    pinned = pinned_models(spec.definition)
    for n, payload in enumerate(started, start=1):
        LlmCallStartedPayload.model_validate(payload)
        assert llm_call_started_names_a_pinned_model(payload, pinned)
        assert payload == {"provider": PROVIDER, "requested_model": MODEL_NAME, "step": n}
    steps, _ = read_markers([e.model_dump(mode="json") for e in sink.events])
    assert steps == 3


async def test_a_call_refused_by_the_gate_is_never_announced(tmp_path: Path) -> None:
    """Another model than the pinned one is refused before a step is taken: no event; and the call
    past ``max_steps`` is not sent, so the events stop at the limit."""
    spec = engine_a_spec(tmp_path)
    outcome, sink, _ = await _run(FakeCli([Model(model="another-model"), Finish("x")]), spec)
    assert outcome.outcome == "failed"  # type: ignore[attr-defined]
    assert _started(sink) == []

    spec = spec.model_copy(update={"limits": spec.limits.model_copy(update={"max_steps": 2})})
    outcome, sink, _ = await _run(FakeCli([Model(), Model(), Model(), Finish("x")]), spec)
    assert outcome == LimitReached(limit="max_steps")
    assert [p["step"] for p in _started(sink)] == [1, 2]
