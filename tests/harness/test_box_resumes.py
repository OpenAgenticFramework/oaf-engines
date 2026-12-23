# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A re-claimed box resumes from the run's record, not from nothing (OpenAgenticFramework#76).

The harness called ``engine.start`` on every box, so ``resume`` and the record it reads ran only in
tests. On a live assistant build each box re-claimed after an approval re-accepted inputs 1 to 4
(``run.input.accepted`` 119 against ``run.input.received`` 49), restarted the step count at 1, and
never ran the call the approval was for. These drive ``run_box`` from the box's files, with only
the relay faked, so the dispatch itself is what is under test.
"""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from oaf_kernel.contracts.m07_engines import BoxRoute

import oaf_engines.harness.main as harness_main
from oaf_engines.harness.main import EXIT_TEMPFAIL, run_box
from oaf_engines.harness.record import recover_run
from oaf_engines.harness.spec import BROKER_TOKEN_ENV
from oaf_engines.minimal import MinimalEngine
from tests.fixtures import BROKER_BASE_URL, BROKER_TOKEN, PROVIDER, run_spec, write_box_files
from tests.minimal.conftest import ProviderFactory, answer, scripted

#: The record an earlier box left: inputs 1 to 3 answered and the run paused idle after input 3,
#: and two model calls spent.
EARLIER_EVENTS: list[dict[str, Any]] = [
    {"epoch": 1, "seq": 1, "type": "run.input.accepted", "payload": {"seq": 1}},
    {"epoch": 1, "seq": 2, "type": "run.llm_call.started", "payload": {"step": 1}},
    {"epoch": 1, "seq": 3, "type": "run.input.accepted", "payload": {"seq": 2}},
    {"epoch": 1, "seq": 4, "type": "run.input.accepted", "payload": {"seq": 3}},
    {"epoch": 1, "seq": 5, "type": "run.llm_call.started", "payload": {"step": 2}},
    {"epoch": 1, "seq": 6, "type": "run.output.produced", "payload": {"answer": "three"}},
    {"epoch": 1, "seq": 7, "type": "run.run.paused", "payload": {}},
]


def _message(seq: int) -> dict[str, Any]:
    return {"seq": seq, "payload": {"kind": "message", "text": f"message {seq}"}}


class _RunStream:
    """The box client's one read the record needs: the run's own events. ``recover_run`` builds
    its own client from the spec's API address, which the relay fake does not reach, so the real
    reader is given this one; what it makes of the events is the production code."""

    def __init__(self, reads: list[str]) -> None:
        self._reads = reads

    async def read_own_events(self) -> list[dict[str, Any]]:
        self._reads.append("events")
        return list(EARLIER_EVENTS)


def _box(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reads: list[str],
    *,
    fencing: int,
    can_resume: bool,
) -> None:
    factory = ProviderFactory(providers=[scripted(*[answer("answered")] * 4)])

    async def recover(spec: Any) -> Any:
        return await recover_run(spec, client=_RunStream(reads))  # type: ignore[arg-type]

    class WiredEngine(MinimalEngine):
        def __init__(self, **kwargs: Any) -> None:
            descriptor = kwargs.pop("descriptor")
            kwargs["descriptor"] = descriptor.model_copy(update={"can_resume": can_resume})
            super().__init__(provider_factory=factory, recover_run=recover, **kwargs)

    monkeypatch.setattr(harness_main, "ENGINES", {"minimal": WiredEngine})
    spec = run_spec(fencing=fencing)
    spec = spec.model_copy(
        update={
            "definition": spec.definition.model_copy(update={"long_lived": True}),
            "routes": (
                BoxRoute(
                    route="r-provider",
                    base_url=BROKER_BASE_URL,
                    provider_id=PROVIDER,
                    protocol="anthropic_messages",
                ),
            ),
        }
    )
    write_box_files(tmp_path, spec)


def _relay() -> tuple[httpx.AsyncClient, list[dict[str, Any]]]:
    """The run's queue holds inputs 1 to 4; the second queue read ends the claim, so the box exits
    once it has worked through what it was given."""
    sent: list[dict[str, Any]] = []
    queue_reads = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal queue_reads
        path = request.url.path
        if path.endswith("/events"):
            events = json.loads(request.content)["events"]
            sent.extend(events)
            return httpx.Response(
                200, json={"items": [{"id": f"evt_{len(sent)}_{i}"} for i in range(len(events))]}
            )
        if path.endswith("/inputs"):
            queue_reads += 1
            if queue_reads == 1:
                return httpx.Response(200, json={"items": [_message(s) for s in (1, 2, 3, 4)]})
            return httpx.Response(
                409, json={"error": {"code": "run_operation.stale_fencing", "message": "x"}}
            )
        return httpx.Response(404, json={"detail": "Not Found"})

    return httpx.AsyncClient(transport=httpx.MockTransport(handle)), sent


def _accepted(sent: list[dict[str, Any]]) -> list[int]:
    return [e["payload"]["seq"] for e in sent if e["type"] == "run.input.accepted"]


def _steps(sent: list[dict[str, Any]]) -> list[int]:
    return [e["payload"]["step"] for e in sent if e["type"] == "run.llm_call.started"]


async def test_a_reclaimed_box_skips_the_inputs_earlier_boxes_answered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads: list[str] = []
    _box(tmp_path, monkeypatch, reads, fencing=2, can_resume=True)
    client, sent = _relay()

    status = await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN}, client=client)

    assert status == EXIT_TEMPFAIL  # the planted end of the claim, after the work
    assert reads == ["events"], "a re-claimed box must read the run's record"
    assert _accepted(sent) == [4], "inputs 1 to 3 were answered by the earlier box"
    # The step count carries on from the record (two spent) rather than starting at 1 again.
    assert _steps(sent) == [3]


async def test_a_first_claim_starts_and_reads_no_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The control: the same queue on fencing 1 is a fresh run, which owes every input."""
    reads: list[str] = []
    _box(tmp_path, monkeypatch, reads, fencing=1, can_resume=True)
    client, sent = _relay()

    await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN}, client=client)

    assert reads == []
    assert _accepted(sent) == [1, 2, 3, 4]
    assert _steps(sent)[0] == 1


async def test_an_engine_that_cannot_resume_starts_even_when_reclaimed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Engine A declares ``can_resume: false``: its resume would refuse ``engine.cannot_resume``,
    so a re-claimed box of it starts, as every box did before."""
    reads: list[str] = []
    _box(tmp_path, monkeypatch, reads, fencing=2, can_resume=False)
    client, sent = _relay()

    await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN}, client=client)

    assert reads == []
    assert _accepted(sent) == [1, 2, 3, 4]
