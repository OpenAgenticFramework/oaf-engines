# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A resumed box learns the calls M09 holds that its own markers do not name (oaf-engines#42).

**The phase 3 agents blocker.** ``_adopt_record`` rebuilds a run's items from its write markers, and
a marker is written only after ``beginOperation`` returned the key. A box that died in that window
left a row no marker names, so the next box landed back on that index with a differently-worded
answer and M09 refused ``run_operation.intent_mismatch``. Three live assistant builds died there.

The fix matches by **content**, not by moving past indexes. An earlier draft did the latter and a
kernel conformance test caught it sending the same email twice across a resume: landing back on a
taken index is exactly how M09 recognises a call by its tool and digest and returns the stored
result, so an engine that moves off the key gives that protection up.
"""

from typing import Any

import pytest
from oaf_kernel.errors import ApiError

from oaf_engines.minimal.engine import _row_content
from tests.fixtures import run_spec
from tests.minimal.conftest import ProceedingLedger
from tests.minimal.test_tool_loop import Engine

pytestmark = pytest.mark.anyio

DIGEST = "sha256:" + "a" * 64
#: One spec for these tests, because ``run_spec()`` mints a new run id on each call and the step a
#: row must match is derived from it. ``step_id`` is unset, so the engine uses the run id.
SPEC = run_spec(fencing=2)
STEP = SPEC.step_id or SPEC.run_id


def _row(
    item: int,
    *,
    state: str = "intended",
    tool: str = "files.write",
    digest: str = DIGEST,
    step: str | None = None,
) -> dict[str, Any]:
    """A ledger row as M09 returns it. ``step`` defaults to the spec's own step id."""
    return {
        "item_index": item,
        "step_id": step if step is not None else STEP,
        "state": state,
        "args_digest": digest,
        "tool": {"tool_id": tool, "schema_version": 1},
    }


class PagingLedger(ProceedingLedger):
    """A ledger whose rows come back one page at a time, like the real one."""

    def __init__(self, rows: list[dict[str, Any]], *, per_page: int = 1) -> None:
        super().__init__()
        self.rows = rows
        self.per_page = per_page
        self.pages = 0

    async def list_run_operations(self, cursor: str | None = None) -> dict[str, Any]:
        self.pages += 1
        start = int(cursor) if cursor is not None else 0
        window = self.rows[start : start + self.per_page]
        nxt = start + self.per_page
        return {
            "items": window,
            "next_cursor": str(nxt) if nxt < len(self.rows) else None,
        }


def test_a_row_reads_as_the_same_content_a_marker_would() -> None:
    """One comparison, not two: a row and a marker must describe a call identically."""
    assert _row_content(_row(0)) == ("files.write", 1, DIGEST)


@pytest.mark.parametrize(
    "row",
    [
        {"item_index": 0, "state": "intended", "args_digest": DIGEST},  # no tool
        {"item_index": 0, "state": "intended", "tool": {"tool_id": "x", "schema_version": 1}},
        {"item_index": 0, "args_digest": DIGEST, "tool": {"tool_id": "x"}},  # no version
        {"item_index": 0, "args_digest": 7, "tool": {"tool_id": "x", "schema_version": 1}},
    ],
)
def test_a_row_that_cannot_be_read_is_not_guessed_at(row: dict[str, Any]) -> None:
    assert _row_content(row) is None


@pytest.fixture
def engine_only() -> Any:
    """Just the ``MinimalEngine``: these tests drive ``_adopt_ledger_items`` directly, because
    what is under test is what a resumed box learns, not how the tool loop then uses it."""
    return Engine().engine


async def _adopt(engine: Any, ledger: Any, *, fencing: int = 2) -> None:
    engine._ledger = ledger
    engine._read_ledger_items = fencing > 1
    await engine._adopt_ledger_items(SPEC if fencing > 1 else run_spec(fencing=fencing))


async def test_an_unmarked_row_is_matched_by_content_not_stepped_over(engine_only: Any) -> None:
    """**The blocker.** The index is reusable because the row says it is this very call."""
    ledger = PagingLedger([_row(2)])
    await _adopt(engine_only, ledger)

    assert engine_only._unsettled[("files.write", 1, DIGEST)] == 2, engine_only._unsettled
    assert engine_only._next_item >= 3, engine_only._next_item


async def test_a_settled_row_goes_to_replay_so_its_result_comes_back(engine_only: Any) -> None:
    """A settled row must return its stored result, which is what ``_replay`` is for."""
    ledger = PagingLedger([_row(0, state="succeeded"), _row(1, state="succeeded")])
    await _adopt(engine_only, ledger)

    assert engine_only._replay[("files.write", 1, DIGEST)] == [0, 1]
    assert ("files.write", 1, DIGEST) not in engine_only._unsettled


async def test_this_boxs_own_marker_wins_over_a_row(engine_only: Any) -> None:
    """A marker says more than a row -- it is this box's own record of its own call."""
    engine_only._marked_items = {4}
    engine_only._unsettled = {("files.write", 1, DIGEST): 4}
    ledger = PagingLedger([_row(4, state="succeeded")])
    await _adopt(engine_only, ledger)

    assert engine_only._unsettled[("files.write", 1, DIGEST)] == 4
    assert ("files.write", 1, DIGEST) not in engine_only._replay


async def test_every_page_is_read(engine_only: Any) -> None:
    """A partial answer is the dangerous one, so paging must reach the end."""
    ledger = PagingLedger([_row(i) for i in range(5)], per_page=1)
    await _adopt(engine_only, ledger)

    assert ledger.pages == 5, ledger.pages
    assert engine_only._next_item >= 5


async def test_a_cursor_that_does_not_advance_stops_the_run(engine_only: Any) -> None:
    """Rather than returning what it has: that is the partial answer, with nothing looking wrong."""

    class Stuck(PagingLedger):
        async def list_run_operations(self, cursor: str | None = None) -> dict[str, Any]:
            self.pages += 1
            return {"items": [_row(0)], "next_cursor": "always-the-same"}

    with pytest.raises(ApiError) as refused:
        await _adopt(engine_only, Stuck([]))

    assert refused.value.details.get("reason") == "cursor_did_not_advance"


async def test_a_fresh_claim_does_not_read_at_all(engine_only: Any) -> None:
    """A first claim has no predecessor, so there is no row it did not write."""
    ledger = PagingLedger([_row(9)])
    await _adopt(engine_only, ledger, fencing=1)

    assert ledger.pages == 0
    assert engine_only._next_item == 0


async def test_the_read_happens_once(engine_only: Any) -> None:
    """It is lazy, so it must not fire again on the next call that needs an index."""
    ledger = PagingLedger([_row(0)])
    await _adopt(engine_only, ledger)
    pages_after_first = ledger.pages

    await engine_only._adopt_ledger_items(None)  # a second call, as the tool loop makes

    assert ledger.pages == pages_after_first


async def test_another_steps_row_is_neither_matched_nor_counted(engine_only: Any) -> None:
    """The ledger key is ``(run_id, step_id, item_index)``.

    So another step's index addresses nothing from here -- proposing under this step's id makes a
    different key -- and it must not move ``_next_item`` either, which would push this step past
    indexes it never took.
    """
    ledger = PagingLedger([_row(9, step="some-other-step")])
    await _adopt(engine_only, ledger)

    assert ("files.write", 1, DIGEST) not in engine_only._unsettled
    assert ("files.write", 1, DIGEST) not in engine_only._replay
    assert engine_only._next_item == 0, engine_only._next_item


@pytest.mark.parametrize("state", ["", "a_state_a_later_release_adds", None])
async def test_a_row_in_an_unknown_state_stops_the_run(engine_only: Any, state: Any) -> None:
    """Not treated as settled: that would hand back a stored result for a call that never ran."""
    ledger = PagingLedger([{**_row(0), "state": state}])

    with pytest.raises(ApiError) as refused:
        await _adopt(engine_only, ledger)

    assert refused.value.details.get("reason") == "unreadable_row"


# ---------------------------------------------------------------- which index a call goes under
#
# These are the controls that matter, and they exist because the ones above do not reach the
# decision. ``_adopt_ledger_items`` only fills the maps; what the rejected version of this change
# got wrong was the step AFTER that -- it read the rows and then allocated a fresh index anyway.
#
# Nothing in this repository's suites caught that. The tool loop's own harness keeps write/act
# calls off the ledger by design (S10-5), and the kernel's M07 conformance resume carries its
# markers, so its ``_unsettled`` is populated and the ledger read never fires. Both passed with the
# bug. So the index choice is extracted as ``_item_for`` and driven here directly.


async def test_a_lost_marker_sends_the_call_to_the_ledgers_own_index(engine_only: Any) -> None:
    """**The blocker, at the decision.** No marker, a row the ledger holds: same index, not fresh.

    If this returns a fresh index, M09 sees a new key, answers ``proceed``, and the write happens a
    second time. That is the whole incident.
    """
    content = ("files.write", 1, DIGEST)
    engine_only._ledger = PagingLedger([_row(3)])
    engine_only._read_ledger_items = True

    item, fresh = await engine_only._item_for(SPEC, content)

    assert (item, fresh) == (3, False), f"the call went under {item} (fresh={fresh}), not 3"


async def test_a_settled_row_replays_under_its_own_index(engine_only: Any) -> None:
    """So M09 hands back the stored result rather than running the tool again."""
    content = ("files.write", 1, DIGEST)
    engine_only._ledger = PagingLedger([_row(5, state="succeeded")])
    engine_only._read_ledger_items = True

    item, fresh = await engine_only._item_for(SPEC, content)

    assert (item, fresh) == (5, False)


async def test_content_matching_nothing_gets_a_fresh_index_past_the_ledger(
    engine_only: Any,
) -> None:
    """A genuinely new call must not land on an index the ledger already holds."""
    engine_only._ledger = PagingLedger([_row(0), _row(1)])
    engine_only._read_ledger_items = True

    item, fresh = await engine_only._item_for(SPEC, ("files.read", 1, "sha256:" + "b" * 64))

    assert fresh is True
    assert item >= 2, f"a new call took index {item}, which the ledger holds"


async def test_the_record_is_preferred_to_the_ledger_and_reads_nothing(engine_only: Any) -> None:
    """This box's own marker answers without a read at all: the read is for what it cannot see."""
    content = ("files.write", 1, DIGEST)
    engine_only._unsettled = {content: 7}
    ledger = PagingLedger([_row(3)])
    engine_only._ledger = ledger
    engine_only._read_ledger_items = True

    item, fresh = await engine_only._item_for(SPEC, content)

    assert (item, fresh) == (7, False)
    assert ledger.pages == 0, "it read the ledger for something its own record already knew"


async def test_a_replayed_index_is_consumed_once(engine_only: Any) -> None:
    """Two identical writes the agent means to make are two items, not one replayed twice."""
    content = ("files.write", 1, DIGEST)
    engine_only._ledger = PagingLedger([_row(0, state="succeeded")])
    engine_only._read_ledger_items = True

    first = await engine_only._item_for(SPEC, content)
    second = await engine_only._item_for(SPEC, content)

    assert first == (0, False)
    assert second[1] is True and second[0] >= 1, second


async def test_a_read_that_raised_is_tried_again(engine_only: Any) -> None:
    """**The guard must not fail open.**

    The flag said "the read is done" before the read had done anything. So a read that raised was
    never retried, and the next call allocated from a stale ``_next_item`` -- straight back onto an
    occupied index, with nothing looking wrong.
    """

    class FailsOnce(PagingLedger):
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            super().__init__(rows)
            self.attempts = 0

        async def list_run_operations(self, cursor: str | None = None) -> dict[str, Any]:
            self.attempts += 1
            if self.attempts == 1:
                raise ApiError("platform.unavailable", status=503)
            return await super().list_run_operations(cursor)

    ledger = FailsOnce([_row(4)])
    engine_only._ledger = ledger
    engine_only._read_ledger_items = True

    with pytest.raises(ApiError):
        await engine_only._item_for(SPEC, ("files.write", 1, DIGEST))

    # The turn goes on, and the index must still be found rather than freshly allocated.
    item, fresh = await engine_only._item_for(SPEC, ("files.write", 1, DIGEST))

    assert ledger.attempts == 2, "the read was never tried again"
    assert (item, fresh) == (4, False)


@pytest.mark.parametrize("step", [None, 7, ""])
async def test_a_row_with_no_readable_step_stops_the_run(engine_only: Any, step: Any) -> None:
    """It must not fall through the step filter and disappear.

    A dropped row leaves its index looking free, so the next fresh call takes it -- which is the
    collision this whole read exists to prevent, reintroduced by a silent skip.
    """
    row = {**_row(0), "step_id": step}
    if step is None:
        del row["step_id"]
    engine_only._ledger = PagingLedger([row])
    engine_only._read_ledger_items = True

    with pytest.raises(ApiError) as refused:
        await _adopt(engine_only, engine_only._ledger)

    assert refused.value.details.get("reason") == "unreadable_row"
