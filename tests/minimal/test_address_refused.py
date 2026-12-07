# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""One refused provider address is tried once more; nothing else is (OpenAgenticFramework#704)."""

from typing import Any

import pytest
from oaf_kernel.errors import ApiError
from oaf_kernel.fakes.m05_tools import FakeToolRunner

from oaf_engines.minimal import engine as minimal
from tests.minimal.conftest import NoInputs, RecordingSink, answer
from tests.minimal.planted import engine, spec_for

REFUSED = ApiError("broker.upstream_refused", status=403, details={"provider_status": 403})


class Script:
    """Raises or answers, one entry a call."""

    def __init__(self, *entries: Any) -> None:
        self.entries = list(entries)
        self.calls = 0

    async def chat(self, req: Any) -> Any:
        entry = self.entries[self.calls]
        self.calls += 1
        if isinstance(entry, Exception):
            raise entry
        return entry


@pytest.fixture(autouse=True)
def _no_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(minimal, "REFUSED_RETRY_S", 0.0)


async def _run(provider: Script) -> tuple[Any, RecordingSink, Any]:
    built, _, _ = engine([provider], FakeToolRunner([]), [])
    spec = spec_for([])
    sink = RecordingSink(spec)
    return await built.start(spec, sink, NoInputs(spec)), sink, built


async def test_one_refused_address_does_not_end_the_run():
    provider = Script(REFUSED, answer("made it"))
    outcome, sink, _ = await _run(provider)
    assert outcome.outcome == "finished"
    assert provider.calls == 2
    # One step, one announced call, and a line that says what happened.
    assert len([e for e in sink.events if e.type == "run.llm_call.started"]) == 1
    lines = [e.payload["line"] for e in sink.events if e.type == "run.log.appended"]
    assert any("broker.upstream_refused" in line for line in lines)


async def test_a_second_refusal_ends_the_run_with_its_reason():
    provider = Script(REFUSED, REFUSED)
    outcome, sink, _ = await _run(provider)
    assert (outcome.outcome, outcome.code) == ("failed", "engine.llm_error")
    assert provider.calls == 2
    failed = next(e for e in sink.events if e.type == "run.engine.failed")
    assert "broker.upstream_refused" in failed.payload["message"]
    assert "provider_status=403" in failed.payload["message"]


@pytest.mark.parametrize(
    "error",
    [
        ApiError("provider.key_rejected", status=400, details={"provider_status": 401}),
        ApiError("provider.key_rejected", status=400, details={"provider_status": 403}),
        ApiError("broker.token_invalid", status=401),
        ApiError("broker.model_not_pinned", status=403),
        ApiError("broker.max_spend_reached", status=403),
        RuntimeError("anything else"),
    ],
    ids=lambda e: getattr(e, "code", "exception"),
)
async def test_no_other_failure_is_tried_again(error: Exception):
    provider = Script(error, answer("never asked"))
    outcome, _, _ = await _run(provider)
    assert outcome.outcome != "finished"
    assert provider.calls == 1
