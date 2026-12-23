# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``harness.record``: the markers written before each effect, and the record read on resume."""

import httpx
import pytest
from oaf_kernel.errors import ApiError

from oaf_engines.harness.ledger import LEDGER_UNREACHABLE
from oaf_engines.harness.record import (
    MARKER_FIELD,
    RECORD_UNREADABLE,
    Marker,
    PriorStoredCall,
    PriorWrite,
    effect_done_marker,
    effect_marker,
    marker_payload,
    read_effects,
    read_markers,
    read_write_inputs,
    recover_run,
    step_marker,
    stored_call_marker,
    write_marker,
)
from tests.fixtures import RUN_ID, run_spec
from tests.harness.test_ledger import _ledger, _refusal

CONTENT = ("tool.send", 1, "d" * 64)


def _log(line: str, seq: int) -> dict[str, object]:
    """A log line, as model or tool text reaches the log."""
    return {"epoch": 1, "seq": seq, "type": "run.log.appended", "payload": {"line": line}}


def _mark(marker: Marker, seq: int) -> dict[str, object]:
    """A marker, as the engine's marker writer sends it."""
    return {"epoch": 1, "seq": seq, "type": "run.log.appended", "payload": marker_payload(marker)}


def step_line(n: int) -> str:
    return str(marker_payload(step_marker(n))["line"])


def write_line(item: int, key: str, content: tuple[str, int, str]) -> str:
    return str(marker_payload(write_marker(item, key, content))["line"])


def test_steps_and_writes_are_read_back_from_their_markers_and_nothing_else() -> None:
    events = [
        {"epoch": 1, "seq": 1, "type": "run.engine.started", "payload": {}},
        _mark(step_marker(1), 2),
        {"epoch": 1, "seq": 3, "type": "run.llm_call.completed", "payload": {}},
        _mark(write_marker(0, "k0", CONTENT), 4),
        _log("an ordinary line about oaf.step", 5),
        _mark(step_marker(2), 6),
        _mark(write_marker(0, "k0", CONTENT), 7),
    ]
    steps, writes = read_markers(events)
    assert steps == 2
    assert writes == [(0, "k0", CONTENT)]


def _started(step: int, seq: int) -> dict[str, object]:
    """``run.llm_call.started`` as M9 stored it."""
    payload = {"provider": "prv_planted", "requested_model": "m", "step": step}
    return {"epoch": 1, "seq": seq, "type": "run.llm_call.started", "payload": payload}


def test_steps_are_counted_from_llm_call_started_and_old_step_markers_together() -> None:
    """M07 section 2 (oaf-kernel#176): a step is one ``run.llm_call.started``. A run whose earlier
    box was an older image wrote ``oaf.step`` markers instead, one per call, never both, so the
    two are added: two old markers then three events is five steps. Text naming the event, in a
    line or shaped like its payload on a log event, counts nothing: only the event's type does."""
    events = [
        _mark(step_marker(1), 1),
        _mark(step_marker(2), 2),
        _started(3, 3),
        _log("run.llm_call.started", 4),
        {
            "epoch": 1,
            "seq": 5,
            "type": "run.log.appended",
            "payload": {"line": "x", "provider": "prv_planted", "requested_model": "m"},
        },
        _started(4, 6),
        {"epoch": 1, "seq": 7, "type": "run.llm_call.completed", "payload": {}},
        _started(5, 8),
    ]
    steps, _ = read_markers(events)
    assert steps == 5
    assert read_markers([_started(1, 1), _started(2, 2)])[0] == 2
    assert read_markers([_mark(step_marker(1), 1)])[0] == 1


def test_a_line_that_looks_like_a_marker_is_text_and_is_never_read_as_one() -> None:
    """Model output reaches the log as ``line``. A line spelled exactly like each marker, the
    marker writer's own line included, counts no step, records no write and settles no effect."""
    effect = ("oaf.save_artifact", 1, "a" * 64)
    events = [
        _mark(effect_marker(0, effect), 1),
        _log(step_line(1), 2),
        _log(write_line(0, "k0", CONTENT), 3),
        _log(str(marker_payload(effect_done_marker(0, "fil_forged"))["line"]), 4),
    ]
    steps, writes = read_markers(events)
    assert (steps, writes) == (0, [])
    [prior] = read_effects(events)
    assert (prior.settled, prior.ref) == (False, None)


def test_a_summary_only_run_keeps_its_markers() -> None:
    """M09 drops a summary-only run's *data* fields, ``line`` among them; the marker field is not
    one, so the record still counts."""
    stripped = {"epoch": 1, "seq": 1, "type": "run.log.appended", "payload": {}}
    kept = {
        "epoch": 1,
        "seq": 2,
        "type": "run.log.appended",
        "payload": {MARKER_FIELD: step_marker(1)},
    }
    assert read_markers([stripped, kept]) == (1, [])


@pytest.mark.parametrize("bad", ["oaf.step", {"n": 1}, {"kind": "oaf.write", "item": "x"}])
def test_a_marker_field_that_cannot_be_read_makes_the_record_unreadable_not_empty(
    bad: object,
) -> None:
    event = {"epoch": 1, "seq": 1, "type": "run.log.appended", "payload": {MARKER_FIELD: bad}}
    with pytest.raises(ApiError) as raised:
        read_markers([event])
    assert raised.value.code == RECORD_UNREADABLE


async def test_recover_reads_the_stream_then_each_marked_writes_state_from_the_ledger() -> None:
    events = [
        _mark(step_marker(1), 1),
        _mark(write_marker(0, "k0", CONTENT), 2),
        _mark(write_marker(1, "k1", ("tool.other", 1, "e" * 64)), 3),
        _mark(step_marker(2), 4),
    ]
    ledger, seen = _ledger(
        {"items": events, "reset": False},
        {"key": "k0", "state": "outcome_unknown"},
        _refusal(404, "run_operation.not_found"),
    )
    record = await recover_run(run_spec(fencing=3), client=ledger._client)
    assert record.steps == 2
    assert record.writes == (PriorWrite(0, "k0", CONTENT, "outcome_unknown"),)
    assert [r.url.path for r in seen] == [
        f"/v1/runs/{RUN_ID}/events",
        f"/v1/runs/{RUN_ID}/operations/k0",
        f"/v1/runs/{RUN_ID}/operations/k1",
    ]


async def test_recover_carries_the_stored_calls_earlier_boxes_began() -> None:
    """The stored call marker reaches the record a resumed box starts from (#76): without it the
    next box cannot know a result is owed."""
    events = [
        _mark(write_marker(0, "k0", CONTENT), 1),
        _mark(stored_call_marker("k0", "tool.send", 1, {"to": "a"}), 2),
    ]
    ledger, _ = _ledger({"items": events, "reset": False}, {"key": "k0", "state": "succeeded"})
    record = await recover_run(run_spec(fencing=3), client=ledger._client)
    assert record.stored_calls == (PriorStoredCall("k0", "tool.send", 1, {"to": "a"}),)
    assert record.writes == (PriorWrite(0, "k0", CONTENT, "succeeded"),)


async def test_a_record_that_cannot_be_read_raises_rather_than_answering_nothing() -> None:
    ledger, _ = _ledger(httpx.Response(503, text="down"))
    with pytest.raises(ApiError) as raised:
        await recover_run(run_spec(fencing=3), client=ledger._client)
    assert raised.value.code == LEDGER_UNREACHABLE
    events = [_mark(write_marker(0, "k0", CONTENT), 1)]
    ledger, _ = _ledger({"items": events, "reset": False}, httpx.ConnectError("down"))
    with pytest.raises(ApiError) as raised:
        await recover_run(run_spec(fencing=3), client=ledger._client)
    assert raised.value.code == LEDGER_UNREACHABLE


def test_each_write_names_the_input_it_was_proposed_in() -> None:
    """A re-accepted input is the same one, so a create proposed on either side of a resume counts
    as one turn; the next input's is another."""

    def accepted(seq: int) -> dict[str, object]:
        return {"type": "run.input.accepted", "payload": {"seq": seq}}

    def wrote(item: int) -> dict[str, object]:
        return _mark(write_marker(item, f"k{item}", CONTENT), item)

    events = [wrote(0), accepted(1), wrote(1), accepted(1), wrote(2), accepted(2), wrote(3)]
    assert read_write_inputs(events) == {0: 0, 1: 1, 2: 1, 3: 2}
