# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""One *unexamined* dispatch per ledger key.

**The control the ledger exists for.** A dispatched call whose outcome could not be
read is completed ``outcome_unknown`` and ``through_ledger`` goes round again --
correctly, because M09 decides what happens to an unknown outcome. But ``proceed``
means "make this call", and making it twice doubles a write that may already have
happened.

A review round found exactly that shape in this repository: an ``except`` that
wrapped the marker write, the tool run *and* the completion, so a refusal raised
after the tool ran was read as a fresh-index collision and the tool ran again.

So these tests do not ask whether M09 behaves. They ask whether the engine would
double a write if it did not -- and, just as importantly, whether it still makes the
call M09 legitimately asks for after a reconcile says the effect never landed.

**The guard is narrow on purpose.** It is per invocation and per key: it does not
survive the box, says nothing about a later ``through_ledger`` call or the same
logical call under another key, and leaves ``runner.reconcile`` alone, that being
the call which asks whether the effect landed.
"""

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from oaf_kernel.contracts.m05_tools import ToolCall, ToolError, ToolResult
from oaf_kernel.contracts.m09_orchestrator import (
    LedgerDecision,
    LedgerEntry,
    OperationIntent,
    OperationOutcome,
)
from oaf_kernel.errors import ApiError

from oaf_engines.minimal.ledger import (
    MAX_LEDGER_ROUNDS,
    LedgerRecords,
    stored_result,
    through_ledger,
)
from oaf_engines.minimal.tools import BUILTIN_TOOLS
from tests.fixtures import pinned

pytestmark = pytest.mark.anyio

KEY = "run_x:step_y:0"


class AlwaysProceed:
    """A ledger that says ``proceed`` every round -- the fault this guards against."""

    def __init__(self) -> None:
        self.rounds = 0
        self.completions: list[OperationOutcome] = []

    async def begin_operation(self, intent: OperationIntent) -> LedgerDecision:
        self.rounds += 1
        return LedgerDecision(key=KEY, action="proceed", entry=None, pending_action_id=None)

    async def complete_operation(self, key: str, fencing: int, outcome: Any) -> Any:
        self.completions.append(outcome)
        return {}

    async def list_run_operations(self, cursor: str | None = None) -> dict[str, Any]:
        return {"items": [], "next_cursor": None}

    async def wait_for_answer(self, action_id: str) -> Any:  # pragma: no cover - not reached
        raise AssertionError("no approval in these tests")

    async def get_operation(self, key: str) -> dict[str, Any] | None:  # pragma: no cover
        return None


class RunnerThatCannotSay:
    """A runner whose call may or may not have landed: it raises rather than answering."""

    def __init__(self) -> None:
        self.dispatches: list[Any] = []

    async def execute(self, call: Any) -> Any:
        self.dispatches.append(call)
        raise TimeoutError("the tool was killed mid-call")

    async def reconcile(self, call: Any) -> Any:  # pragma: no cover - not reached here
        raise AssertionError("not reconciling in these tests")


def _descriptor() -> Any:
    """The real built-in descriptor: a fake would decide ``_from_outside`` for us."""
    for d in BUILTIN_TOOLS:
        if d.tool_id == "files.write":
            return d
    raise AssertionError("files.write is not a built-in any more")


def _intent() -> OperationIntent:
    return OperationIntent(
        run_id="run_x",
        step_id="step_y",
        item_index=0,
        tool=pinned("files.write")[0].pin,
        fencing=1,
        args_digest="d" * 64,
    )


async def test_a_second_proceed_does_not_dispatch_the_tool_again() -> None:
    """The whole point: an unknown outcome may be retried by M09, the EFFECT may not."""
    ledger, runner = AlwaysProceed(), RunnerThatCannotSay()
    with pytest.raises(ApiError) as caught:
        await through_ledger(
            ledger=ledger,
            runner=runner,
            descriptor=_descriptor(),
            intent=_intent(),
            call=ToolCall(tool_id="files.write", schema_version=1, input={"path": "A.md"}),
            records=LedgerRecords([], []),
            on_decided=None,
        )
    assert len(runner.dispatches) == 1, (
        f"the tool was dispatched {len(runner.dispatches)} times for one logical call"
    )
    assert caught.value.code == "platform.internal"
    assert caught.value.details.get("reason") == "dispatched_once_already"
    # It did go round again -- the guard is what stopped it, not an absence of retrying.
    assert ledger.rounds >= 2, ledger.rounds
    # And the unknown outcome was recorded before the guard fired, so M09 knows what happened.
    assert [o.state for o in ledger.completions] == ["outcome_unknown"], ledger.completions


class ReconcilesNotDone(AlwaysProceed):
    """M09's documented recovery: an unknown outcome, reconciled as never having happened.

    ``proceed`` -> the call cannot say -> ``outcome_unknown`` -> ``reconcile`` -> ``not_done`` ->
    ``proceed``. That last one is how the call finally gets made, and a guard that refuses it breaks
    the recovery rather than protecting it.
    """

    async def begin_operation(self, intent: OperationIntent) -> LedgerDecision:
        self.rounds += 1
        action = "reconcile" if self.rounds == 2 else "proceed"
        return LedgerDecision(key=KEY, action=action, entry=None, pending_action_id=None)


class RunnerLandsOnRetry:
    """Cannot say the first time, reconciles as not-done, then succeeds."""

    def __init__(self) -> None:
        self.dispatches: list[Any] = []
        self.reconciles: list[Any] = []

    async def execute(self, call: Any) -> Any:
        self.dispatches.append(call)
        if len(self.dispatches) == 1:
            raise TimeoutError("the tool was killed mid-call")
        return ToolResult(output={"ok": True}, untrusted=False)

    async def reconcile(self, call: Any) -> Any:
        self.reconciles.append(call)
        # ``through_ledger`` reads ``.outcome``/``.result`` off whatever the runner returns.
        return SimpleNamespace(outcome="not_done", result=None)


async def test_a_reconciled_not_done_lets_the_call_be_made() -> None:
    """**The regression this guard nearly introduced.**

    The guard blocks a second ``proceed`` for a key it dispatched. But M09's own recovery ends in a
    ``proceed`` after a reconcile reports the effect never landed -- and refusing that would leave
    the call never made, which is the opposite of the fault being guarded against.
    """
    ledger, runner = ReconcilesNotDone(), RunnerLandsOnRetry()
    result, _key, settled = await through_ledger(
        ledger=ledger,
        runner=runner,
        descriptor=_descriptor(),
        intent=_intent(),
        call=ToolCall(tool_id="files.write", schema_version=1, input={"path": "A.md"}),
        records=LedgerRecords([], []),
        on_decided=None,
    )
    assert len(runner.reconciles) == 1, "the reconcile never happened"
    assert len(runner.dispatches) == 2, (
        f"the call was dispatched {len(runner.dispatches)} times; after a not_done reconcile it "
        "must be made exactly once more"
    )
    assert result.output == {"ok": True} and settled is True


async def test_the_refusal_reaches_the_sentence_a_customer_reads() -> None:
    """Not that the registry contains the reason -- that the formatter prints it.

    Asserting the reason is in the set the formatter consults is circular: it passes because
    ``_known_reasons()`` unions that very set. So this drives the real refusal through the real
    formatter and reads the sentence.
    """
    from oaf_engines.harness.main import _as_line

    ledger, runner = AlwaysProceed(), RunnerThatCannotSay()
    with pytest.raises(ApiError) as caught:
        await through_ledger(
            ledger=ledger,
            runner=runner,
            descriptor=_descriptor(),
            intent=_intent(),
            call=ToolCall(tool_id="files.write", schema_version=1, input={"path": "A.md"}),
            records=LedgerRecords([], []),
            on_decided=None,
        )
    sentence = _as_line(caught.value)
    assert "dispatched_once_already" in sentence, sentence


# --- an unknown outcome the runner returns (OpenAgenticFramework#629) ----------------------------


def _unknown(message: str = "") -> ToolResult:
    return ToolResult(
        error=ToolError(code="tool.outcome_unknown", message=message),
        outcome_unknown=True,
        untrusted=False,
    )


class ReturnsUnknown(RunnerThatCannotSay):
    """Says in the field that it could not establish the outcome, rather than raising."""

    def __init__(self) -> None:
        super().__init__()
        self.reconciles = 0

    async def execute(self, call: Any) -> Any:
        self.dispatches.append(call)
        return _unknown("no answer from the platform")

    async def reconcile(self, call: Any) -> Any:
        """``done``, with a result that itself does not know: nothing was found out."""
        self.reconciles += 1
        return SimpleNamespace(outcome="done", result=_unknown())


class ProceedThenReconcile(AlwaysProceed):
    async def begin_operation(self, intent: OperationIntent) -> LedgerDecision:
        self.rounds += 1
        action = "proceed" if self.rounds == 1 else "reconcile"
        return LedgerDecision(key=KEY, action=action, entry=None, pending_action_id=None)


async def _drive(ledger: Any, runner: Any) -> tuple[ToolResult, str, bool]:
    return await through_ledger(
        ledger=ledger,
        runner=runner,
        descriptor=_descriptor(),
        intent=_intent(),
        call=ToolCall(tool_id="files.write", schema_version=1, input={"path": "A.md"}),
        records=LedgerRecords([], []),
        on_decided=None,
    )


async def test_a_second_proceed_after_a_returned_unknown_does_not_dispatch_again() -> None:
    """The same guard as for a runner that raised: the field and the raise are one fact."""
    ledger, runner = AlwaysProceed(), ReturnsUnknown()
    with pytest.raises(ApiError) as caught:
        await _drive(ledger, runner)
    assert caught.value.details.get("reason") == "dispatched_once_already"
    assert len(runner.dispatches) == 1
    assert [o.state for o in ledger.completions] == ["outcome_unknown"]


async def test_when_no_round_settles_the_agent_is_told_the_outcome_is_unknown() -> None:
    """The catalogued code and the runner's own message, not a generic platform error, and the
    call is reported unsettled. A reconcile whose result does not know either settles nothing."""
    ledger, runner = ProceedThenReconcile(), ReturnsUnknown()
    result, key, settled = await _drive(ledger, runner)
    assert (key, settled, result.outcome_unknown) == (KEY, False, True)
    assert result.error is not None and result.error.code == "tool.outcome_unknown"
    assert result.error.message == "no answer from the platform"
    assert [o.state for o in ledger.completions] == ["outcome_unknown"]
    assert len(runner.dispatches) == 1 and runner.reconciles == MAX_LEDGER_ROUNDS - 1

    # The runner that raised said nothing, and the agent is told in the engine's own words.
    class Raises(ReturnsUnknown):
        async def execute(self, call: Any) -> Any:
            raise TimeoutError("killed")

    result, _, settled = await _drive(ProceedThenReconcile(), Raises())
    assert settled is False and result.outcome_unknown is True
    assert result.error is not None and result.error.code == "tool.outcome_unknown"
    assert "not sent again" in result.error.message


def test_a_stored_error_of_an_unknown_outcome_reads_back_with_its_field() -> None:
    """The code and the field are one fact, so reading a stored one back must carry both."""
    read = stored_result(None, {"code": "tool.outcome_unknown", "message": "m"}, False)
    assert read.outcome_unknown is True
    plain = stored_result(None, {"code": "platform.internal", "message": "m"}, False)
    assert plain.outcome_unknown is False


class Replays(AlwaysProceed):
    """``return_result`` for an entry an older box settled with the code and no field."""

    async def begin_operation(self, intent: OperationIntent) -> LedgerDecision:
        self.rounds += 1
        now = datetime(2026, 11, 28, tzinfo=UTC)
        entry = LedgerEntry(
            key=KEY,
            run_id=intent.run_id,
            step_id=intent.step_id,
            item_index=intent.item_index,
            tool=intent.tool,
            state="reconciled",
            fencing=1,
            result=None,
            error={"code": "tool.outcome_unknown", "message": "no answer"},
            created_at=now,
            updated_at=now,
            args_digest=intent.args_digest,
        )
        return LedgerDecision(key=KEY, action="return_result", entry=entry, pending_action_id=None)


async def test_a_replayed_entry_with_the_code_and_no_field_reads_back_whole() -> None:
    runner = ReturnsUnknown()
    result, _, settled = await _drive(Replays(), runner)
    # Read back whole, never sent, and unsettled: its item is kept for an identical write.
    assert settled is False and runner.dispatches == []
    assert result.outcome_unknown is True
    assert result.error is not None and result.error.code == "tool.outcome_unknown"


class Rejects(AlwaysProceed):
    """A person declined to let the call be made at all: M9 holds no entry for it."""

    async def begin_operation(self, intent: OperationIntent) -> LedgerDecision:
        self.rounds += 1
        return LedgerDecision(key=KEY, action="rejected", entry=None, pending_action_id="pact_x")


async def test_a_declined_approval_settles_because_nothing_was_ever_dispatched() -> None:
    """The other ``rejected``: no entry, so no unknown outcome to hold the item for."""
    runner = ReturnsUnknown()
    result, _, settled = await _drive(Rejects(), runner)
    assert settled is True and runner.dispatches == []
    assert result.error is not None and result.error.code == "pending_action.not_approved"
    assert result.outcome_unknown is False
