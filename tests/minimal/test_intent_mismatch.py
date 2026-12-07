# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A taken item index stops the run, and says what holds it.

**The step-over this file first tested is gone, and two review rounds are why.** Taking the next
index when M09 refused looked safe and was not: `through_ledger` writes the marker, runs the tool
and completes the operation, so a mismatch raised anywhere in there would have re-run the tool; two
boxes on one run collide on an index *by design*, and answering that by taking the next index lets
both proceed; and `fresh` only means this box has no local entry, which says nothing about what M09
has seen.

oaf-engines#42. A resumed box rebuilds its item indexes from its own `oaf.write` markers
(`harness.record`), and a marker can only be written **after** `beginOperation` returns the key. A
box that dies in that window leaves M09 holding an `intended` row with no marker, so `_next_item`
lands back on a taken index, the model's new answer digests differently, and M09 refuses -- a
recorded intent may not be rewritten.

Measured live before this: `the box could not go on: run_operation.intent_mismatch (http=409)`, the
ledger holding `item_index 2` at `intended`, and the run on attempt 4.

**Skipping is safe only for a FRESH index.** The row holds a different call, and the call being made
now has never been proposed, so proposing it under a fresh index cannot double-write it. A mismatch
on an index this box reused for its *own* content means its record disagrees with M09, which is not
something to retry past -- that stays fatal, and the second test is what holds that line.

What these do NOT cover: the run still asks the model again on resume, so it can still diverge; and
the engine still learns an index is taken only by being refused. The platform read that would fix
both is the follow-up named on the issue.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from oaf_box.agent.client import args_digest
from oaf_kernel.contracts.m05_tools import ToolCall
from oaf_kernel.contracts.m09_orchestrator import LedgerDecision, OperationIntent, OperationOutcome
from oaf_kernel.errors import ApiError

from oaf_engines.minimal.engine import INTENT_MISMATCH
from oaf_engines.minimal.tools import BUILTIN_TOOLS
from tests.fixtures import SLICE_TOOL_IDS, pinned
from tests.minimal.conftest import RecordingSink
from tests.minimal.test_tool_loop import Engine, spec_with

#: A pin for a tool that is NOT the one under test.
OTHER_TOOL = {
    "package": None,
    "package_version": None,
    "tool_id": "files.read",
    "schema_version": 1,
    "identity_digest": None,
}


class RefusingLedger:
    """M09's ledger with some item indexes already spoken for, and a row to read for each.

    The refusal carries the **key** (M09's ``error("run_operation.intent_mismatch", key=key)``),
    and the engine reads the row under it to see whose call holds the index.
    """

    def __init__(
        self,
        taken: set[int],
        *,
        held_by: Any = OTHER_TOOL,
        readable: bool = True,
    ) -> None:
        self.taken = taken
        #: The tool the recorded intent names: another tool is safe to step over, the SAME tool is
        #: not, because its effect may already have happened.
        self.held_by = held_by
        self.readable = readable
        self.intents: list[OperationIntent] = []
        self.reads: list[str] = []
        self.completions: list[tuple[str, int, OperationOutcome]] = []

    def _key(self, intent: OperationIntent) -> str:
        return f"{intent.run_id}:{intent.step_id}:{intent.item_index}"

    async def begin_operation(self, intent: OperationIntent) -> LedgerDecision:
        self.intents.append(intent)
        if intent.item_index in self.taken:
            raise ApiError(INTENT_MISMATCH, status=409, details={"key": self._key(intent)})
        return LedgerDecision(
            key=self._key(intent), action="proceed", entry=None, pending_action_id=None
        )

    async def get_operation(self, key: str) -> dict[str, Any] | None:
        self.reads.append(key)
        if not self.readable:
            return None
        return {"key": key, "state": "intended", "tool": self.held_by}

    async def complete_operation(self, key: str, fencing: int, outcome: OperationOutcome) -> None:
        self.completions.append((key, fencing, outcome))

    async def list_run_operations(self, cursor: str | None = None) -> dict[str, Any]:
        return {"items": [], "next_cursor": None}

    async def wait_for_answer(self, action_id: str) -> None:
        raise AssertionError("nothing in this test waits for a person")


async def propose(e: Engine, *, item: int, fresh: bool, taken: set[int], limit_set: bool = False):
    """Drive the engine's own ``_propose`` with a planted write/act tool.

    Driven directly rather than through a full run: which builtin tools are write/act is not what
    this is about, and the tool loop's own harness deliberately uses a ledger that never refuses.
    """
    spec = spec_with(*SLICE_TOOL_IDS)
    tool = SimpleNamespace(
        pin=pinned("files.write")[0].pin, descriptor=_descriptor_of(e, "files.write")
    )
    call = ToolCall(
        tool_id="files.write",
        schema_version=1,
        input={"path": "HELLO.md", "content": "hello\n"},
    )
    e.runner.script_result("files.write", {"path": "HELLO.md"})
    e.engine._ledger = e.ledger  # type: ignore[assignment]
    e.engine._next_item = max(taken, default=item) + 1
    return await e.engine._propose(
        spec=spec,
        sink=RecordingSink(spec),
        runner=e.runner,
        tool=tool,
        tool_call=call,
        # **The digest of the call actually being made**, not a stand-in. Production always
        # computes it from `tool_call.input`, and the contract now refuses an intent whose
        # `proposed_call` hashes to something else -- so a fixture that invents a digest is
        # asserting a state this code cannot produce. It said `"d" * 64` until the kernel started
        # checking, which is the validator earning its place in a file it does not appear in.
        digest=args_digest(call.input),
        content=("files.write", 1, args_digest(call.input)),
        item=item,
        fresh=fresh,
    )


def _descriptor_of(e: Engine, tool_id: str):
    for d in BUILTIN_TOOLS:
        if d.tool_id == tool_id:
            return d
    raise AssertionError(f"no descriptor for {tool_id}")


async def test_a_mismatch_names_the_row_that_holds_the_index() -> None:
    """The run still stops -- but the reason says whose row it is, by the key M09 sent."""
    e = Engine([])
    e.ledger = RefusingLedger({0})
    with pytest.raises(ApiError) as caught:
        await propose(e, item=0, fresh=True, taken={0})
    d = caught.value.details
    assert caught.value.code == INTENT_MISMATCH
    assert d.get("reason") == "another_tools_row", d
    assert d.get("key") == e.ledger._key(e.ledger.intents[0]), d
    assert d.get("state") == "intended", d
    assert e.ledger.reads == [d["key"]], e.ledger.reads


async def test_the_same_tool_is_named_as_such() -> None:
    """The doubling case the step-over would have caused: its effect may already have happened."""
    e = Engine([])
    mine = pinned("files.write")[0].pin.model_dump(mode="json")
    e.ledger = RefusingLedger({0}, held_by=mine)
    with pytest.raises(ApiError) as caught:
        await propose(e, item=0, fresh=True, taken={0})
    assert caught.value.details.get("reason") == "same_tool_may_have_run", caught.value.details


async def test_an_unreadable_row_is_not_reported_as_absent() -> None:
    """``None`` from the read is "I could not establish what is there"."""
    e = Engine([])
    e.ledger = RefusingLedger({0}, readable=False)
    with pytest.raises(ApiError) as caught:
        await propose(e, item=0, fresh=True, taken={0})
    assert caught.value.details.get("reason") == "unreadable_row", caught.value.details


async def test_exactly_one_proposal_is_made() -> None:
    """**The point of dropping the step-over.** One refusal, one proposal, no second index tried --
    so a mismatch raised after the tool ran can never run it again."""
    e = Engine([])
    e.ledger = RefusingLedger({0, 1, 2, 3})
    with pytest.raises(ApiError):
        await propose(e, item=0, fresh=True, taken={0})
    assert [i.item_index for i in e.ledger.intents] == [0], e.ledger.intents


async def test_a_reused_index_is_said_to_be_reused() -> None:
    """``fresh=False`` is what the engine passes when the index came from its own bookkeeping."""
    e = Engine([])
    e.ledger = RefusingLedger({3})
    with pytest.raises(ApiError) as caught:
        await propose(e, item=3, fresh=False, taken={3})
    assert caught.value.details.get("reused_index") is True, caught.value.details


async def test_an_untaken_index_proceeds_unchanged() -> None:
    """The ordinary path is not touched."""
    e = Engine([])
    e.ledger = RefusingLedger(set())
    result, key, settled, used = await propose(e, item=5, fresh=True, taken=set())
    assert used == 5
    assert [i.item_index for i in e.ledger.intents] == [5]
    assert e.ledger.reads == [], "an accepted proposal read a row it did not need"
    # The call actually happened and its answer came back, not just the index.
    assert e.runner.calls, "the tool never ran on the ordinary path"
    assert result is not None and key and settled is True
    assert e.ledger.completions, "the operation was never completed"


async def test_every_reason_reaches_the_sentence_a_customer_reads() -> None:
    """**The control for a diagnostic that cannot be printed.**

    ``harness.main`` prints a ``reason`` only when this release publishes it (#39), and withholds
    anything else. All four of these were withheld when they were written as bare strings in this
    module: the change passed its whole suite and said nothing where it was meant to help. They are
    published in ``harness.ledger.LEDGER_REASONS`` for exactly this reason, and this test fails if
    one is ever added without being published.
    """
    from oaf_engines.harness.ledger import LEDGER_REASONS
    from oaf_engines.harness.main import _known_reasons

    printable = _known_reasons()
    unsayable = sorted(r for r in LEDGER_REASONS if r not in printable)
    assert not unsayable, f"withheld from the customer sentence: {unsayable}"


async def test_a_row_whose_tool_cannot_be_read_is_called_unknown() -> None:
    """Not "another tool": a row that cannot be compared is said to be uncompared."""
    e = Engine([])
    e.ledger = RefusingLedger({0}, held_by={"no_tool_id_here": True})
    with pytest.raises(ApiError) as caught:
        await propose(e, item=0, fresh=True, taken={0})
    assert caught.value.details.get("reason") == "unknown_tool_row", caught.value.details


async def test_the_same_tool_is_seen_through_a_different_encoding() -> None:
    """A pin is compared field by field, so one tool in two encodings is still one tool.

    ``==`` on the serialised dicts would call this another tool -- the reading that matters most,
    reported backwards, because a later release added a field or omitted an optional.
    """
    e = Engine([])
    mine = pinned("files.write")[0].pin.model_dump(mode="json")
    e.ledger = RefusingLedger({0}, held_by={**mine, "a_field_a_later_release_added": "x"})
    with pytest.raises(ApiError) as caught:
        await propose(e, item=0, fresh=True, taken={0})
    assert caught.value.details.get("reason") == "same_tool_may_have_run", caught.value.details


async def test_a_read_that_raises_does_not_mask_the_refusal() -> None:
    """The diagnostic is on an error path: it may never replace the fault it explains."""

    class Exploding(RefusingLedger):
        async def get_operation(self, key: str) -> dict[str, Any] | None:
            raise ApiError("platform.unavailable", status=503)

    e = Engine([])
    e.ledger = Exploding({0})
    with pytest.raises(ApiError) as caught:
        await propose(e, item=0, fresh=True, taken={0})
    assert caught.value.code == INTENT_MISMATCH, "the read's own error replaced the mismatch"
    assert caught.value.details.get("reason") == "unreadable_row", caught.value.details


async def test_an_older_ledger_without_the_read_still_refuses_cleanly() -> None:
    """A ``RunLedger`` from before this change has no ``get_operation``: no AttributeError."""

    class Older(RefusingLedger):
        get_operation = None  # type: ignore[assignment]

    e = Engine([])
    e.ledger = Older({0})
    with pytest.raises(ApiError) as caught:
        await propose(e, item=0, fresh=True, taken={0})
    assert caught.value.code == INTENT_MISMATCH
    assert caught.value.details.get("reason") == "unreadable_row", caught.value.details


async def test_the_original_details_are_kept() -> None:
    """M09's own details are added to, never replaced."""
    e = Engine([])
    e.ledger = RefusingLedger({0})
    with pytest.raises(ApiError) as caught:
        await propose(e, item=0, fresh=True, taken={0})
    assert caught.value.details.get("key") == e.ledger._key(e.ledger.intents[0])
