# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""One write/act tool call through M09's operation ledger (M07 rule 4, ADR 0013).

``beginOperation`` first, and M09's answer decides:

==================  ===============================================================================
``proceed``         execute once with M09's key as the idempotency key, then ``completeOperation``
                    with the result; if the call ends with no known outcome (a runner that raised,
                    or a result whose ``outcome_unknown`` is true), complete it
                    ``outcome_unknown``, never ``failed``, and ask M09 again
``return_result``   the call already happened (a replay): hand the agent the stored result and
                    execute nothing
``reconcile``       ask the tool's reconcile operation; ``done`` completes ``reconciled`` with what
                    it found, ``not_done`` completes ``reconciled`` with no result (M09 then lets
                    the call happen once, now), ``unknown`` settles nothing and asks M09 again
``await_approval``  M09 has created the pending action; wait until a person answers, then ask again
                    with the same step and item
``rejected``        a tool error back to the agent (rule 3), ``pending_action.not_approved``;
                    **unsettled** when the entry is ``outcome_unknown`` (a person declined to send
                    it again, and nobody established that it did not happen)
``refused_stale``   this claim is over: ``run_operation.stale_fencing``, which ends the box
==================  ===============================================================================

**An unknown outcome is never retried blindly.** The one path that executes again after an unknown
outcome is M09 answering ``proceed`` for that key — after a reconcile found nothing, or after a
person approved "send it again" — and that is M09's decision, not this module's.

**It is read from the field, never from the message** (OpenAgenticFramework#629). A runner may
return an unknown outcome rather than raise one, as an error result whose message asks the model to
check first. Recorded ``failed`` it settled, the same write proposed again got a fresh item and key,
and M09 answered ``proceed``: the write happened twice, with a sentence to the model as the only
guard. While a call is unsettled the caller keeps its item, so an identical write asks about the
same entry.
"""

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from oaf_box.assistant_tools.executor import PACKAGE_NAME as ASSISTANT_PACKAGE
from oaf_box.assistant_tools.executor import UNTRUSTED_TOOLS as ASSISTANT_UNTRUSTED_TOOLS
from oaf_kernel.contracts.m05_tools import (
    OUTCOME_UNKNOWN,
    UNTRUSTED_RESULT_TOOLS,
    ToolCall,
    ToolDescriptor,
    ToolError,
    ToolResult,
    ToolRunner,
)
from oaf_kernel.contracts.m09_orchestrator import (
    LedgerDecision,
    OperationIntent,
    OperationOutcome,
)
from oaf_kernel.errors import ApiError

from oaf_engines.harness.ledger import RunLedger

__all__ = [
    "MAX_LEDGER_ROUNDS",
    "REJECTED_CODE",
    "Completion",
    "LedgerRecords",
    "from_outside",
    "outcome_of",
    "stored_result",
    "through_ledger",
]

#: M07 rule 4 says a rejected call goes back "as a tool error" and names no code; the nearest
#: catalogued one, as oaf-kernel#166 ruled for the conformance suite (its ruling 3).
REJECTED_CODE = "pending_action.not_approved"

#: The most ``beginOperation`` rounds one call may take. Each round is a real answer from M09, so a
#: call that keeps getting ``reconcile`` with a reconcile that keeps answering ``unknown`` would
#: otherwise spin. Approval waits are inside a round, so a slow person never counts against it.
MAX_LEDGER_ROUNDS = 8


@dataclass(frozen=True)
class Completion:
    """One ``completeOperation`` the engine sent: the shape the conformance suite reads."""

    key: str
    fencing: int
    outcome: OperationOutcome


@dataclass
class LedgerRecords:
    """What the engine sent to M09 for its write/act calls, kept for the run's own tests."""

    intents: list[OperationIntent]
    completions: list[Completion]


def outcome_of(result: ToolResult) -> OperationOutcome:
    """A tool result as the ledger records it. ``ToolResult.outcome_unknown`` is the one thing read
    to tell an unknown outcome from a failure (M07 rule 4)."""
    if result.outcome_unknown:
        return OperationOutcome(state="outcome_unknown")
    if result.error is not None:
        return OperationOutcome(state="failed", error=result.error.model_dump(mode="json"))
    return OperationOutcome(state="succeeded", result=result.output)


def _from_outside(descriptor: ToolDescriptor) -> bool:
    """Whether this tool's results are outside content (rule 7), from its descriptor alone: a
    stored result handed back on a replay has no runner verdict to read."""
    return (
        descriptor.connection_kind is not None
        or bool(descriptor.hosts)
        or descriptor.tool_id in UNTRUSTED_RESULT_TOOLS
        or descriptor.source in ("mcp", "openapi")
        # The assistant's executor keeps its own list (oaf-box ``UNTRUSTED_TOOLS``), which no
        # descriptor field carries. Read here too, so a result read back from the ledger -- and
        # now stored with that verdict in memory -- can never be recorded inside for a tool the
        # executor marks outside.
        or (
            descriptor.package == ASSISTANT_PACKAGE
            and descriptor.tool_id in ASSISTANT_UNTRUSTED_TOOLS
        )
    )


def _stored(decision: LedgerDecision, untrusted: bool) -> ToolResult:
    entry = decision.entry
    if entry is None:
        return stored_result(None, None, untrusted)
    return stored_result(entry.result, entry.error, untrusted)


def stored_result(output: Any, error: Any, untrusted: bool) -> ToolResult:
    """The result M09 stored for a call, as the agent reads it: its error if it failed, else its
    output. Shared by a replay (``return_result``) and a resumed box showing a stored call's result
    an earlier box never remembered."""
    if isinstance(error, Mapping):
        code = str(error.get("code"))
        return ToolResult(
            error=ToolError(code=code, message=str(error.get("message") or "")),
            outcome_unknown=code == OUTCOME_UNKNOWN,  # one fact (M05)
            untrusted=untrusted,
        )
    return ToolResult(output=dict(output) if isinstance(output, dict) else {}, untrusted=untrusted)


def from_outside(descriptor: ToolDescriptor) -> bool:
    """Whether a tool's results are outside content (rule 7), for a result read from the ledger."""
    return _from_outside(descriptor)


async def through_ledger(
    *,
    ledger: RunLedger,
    runner: ToolRunner,
    descriptor: ToolDescriptor,
    intent: OperationIntent,
    call: ToolCall,
    records: LedgerRecords,
    on_decided: Callable[[str], Awaitable[None]] | None = None,
) -> tuple[ToolResult, str, bool]:
    """Run one write/act call as M09 decides; answer what goes back to the agent, the key, and
    whether the call settled (``False`` only when its outcome is still unknown, a person's reject
    of sending it again included).

    Never raises for the tool's sake (rule 3). What does leave is M09 refusing this claim
    (``run_operation.stale_fencing``) or the box's credential (``auth.unauthenticated``): both
    mean this box must stop, not that the call failed.
    """
    untrusted = _from_outside(descriptor)
    key = ""

    async def complete(outcome: OperationOutcome) -> None:
        records.completions.append(Completion(key, intent.fencing, outcome))
        await ledger.complete_operation(key, intent.fencing, outcome)

    #: Keys this call has handed to ``runner.execute``, within this call only.
    #:
    #: **What this is and is not.** It stops a second ``proceed`` for a key this invocation already
    #: dispatched and has not since reconciled. It is not an exactly-once guarantee: it does not
    #: survive the box, it says nothing about a later ``through_ledger`` call or the same logical
    #: call under another key, and ``runner.reconcile`` is deliberately outside it, being the call
    #: that asks whether the effect landed.
    #:
    #: Why it exists at all: a dispatched call whose outcome could not be read is completed
    #: ``outcome_unknown``, and such a row's write may already have landed. M09 should answer
    #: ``reconcile`` or ``await_approval`` for it, not ``proceed`` -- and if it ever does answer
    #: ``proceed``, dispatching would double that write. The ledger exists to make effects exactly
    #: once; this is the engine declining to be the component that breaks it.
    #:
    #: **A key leaves the set when reconciliation establishes the effect never happened**, because
    #: the next ``proceed`` is then the documented way the call gets made.
    dispatched: set[str] = set()
    #: What the runner itself said when it could not establish the outcome, for the agent.
    unknown: ToolResult | None = None
    for _ in range(MAX_LEDGER_ROUNDS):
        records.intents.append(intent)
        decision = await ledger.begin_operation(intent)
        key = decision.key
        if on_decided is not None:
            # Once M09 has answered and before anything runs: the caller writes down which call
            # this item is, so a later box can find it (``harness.record``).
            await on_decided(key)
        match decision.action:
            case "proceed":
                if key in dispatched:
                    # Not ``already_completed``: nothing is known to have completed. This box
                    # dispatched the call, could not read its outcome, and has been told to make
                    # it again without the reconcile that would say whether it landed. That is the
                    # ledger answering something it should not, which this file already treats as
                    # a platform fault (see ``await_approval`` with no pending action).
                    raise ApiError(
                        "platform.internal",
                        status=500,
                        details={"reason": "dispatched_once_already", "key": key},
                    )
                dispatched.add(key)
                keyed = call.model_copy(update={"idempotency_key": key})
                try:
                    result = await runner.execute(keyed)
                except Exception:  # noqa: BLE001 - the effect may or may not have happened
                    # A runner returns tool failures as results and raises only when it cannot
                    # say what happened (oaf-box: a timeout kills the tool mid-call). So this is
                    # an unknown outcome, recorded as one, and M09 decides what comes next.
                    await complete(OperationOutcome(state="outcome_unknown"))
                    continue
                await complete(outcome_of(result))
                if result.outcome_unknown:
                    # The same fact, returned instead of raised: not settled, so M09 is asked again
                    # and answers for this entry (reconcile, or a person), never ``proceed``.
                    unknown = result
                    continue
                return result, key, True
            case "return_result":
                # An entry that reads back as an unknown outcome is not evidence the call is done
                # with: the item is kept, so an identical write asks about this entry again.
                stored = _stored(decision, untrusted)
                return stored, key, not stored.outcome_unknown
            case "reconcile":
                try:
                    found = await runner.reconcile(call.model_copy(update={"idempotency_key": key}))
                except Exception:  # noqa: BLE001 - a reconcile that could not answer knows nothing
                    continue
                if (
                    found.outcome == "done"
                    and found.result is not None
                    and not found.result.outcome_unknown
                ):
                    settled = outcome_of(found.result)
                    await complete(settled.model_copy(update={"state": "reconciled"}))
                    return found.result, key, True
                if found.outcome == "not_done":
                    # The effect never happened: M09 puts the entry back to intended and the next
                    # round's ``proceed`` makes the call, once. So the dispatch guard must let that
                    # one through -- reconciliation is exactly the evidence it was waiting for.
                    dispatched.discard(key)
                    await complete(OperationOutcome(state="reconciled", result=None))
                continue
            case "await_approval":
                # M09 created the pending action (a tool approval, or a person to decide an unknown
                # outcome). Nothing is created or reported here; the run is ``waiting``.
                if decision.pending_action_id is None:
                    raise ApiError("platform.internal", status=500)
                await ledger.wait_for_answer(decision.pending_action_id)
                continue
            case "rejected":
                # An entry a person declined to send again stays ``outcome_unknown``: still
                # unsettled, so an identical write keeps its item and is answered ``rejected``
                # again, never sent under a new key. A declined approval has no entry: nothing was
                # ever dispatched, so there is nothing unknown to hold on to.
                entry = decision.entry
                still_unknown = entry is not None and entry.state == "outcome_unknown"
                return (
                    ToolResult(
                        error=ToolError(
                            code=REJECTED_CODE,
                            message=(
                                "the outcome of this call is unknown and a person declined to "
                                "send it again"
                                if still_unknown
                                else "a person did not approve this call"
                            ),
                        ),
                        untrusted=False,
                    ),
                    key,
                    not still_unknown,
                )
            case _:  # refused_stale
                raise ApiError("run_operation.stale_fencing", status=409)
    # Still unsettled after every round M09 was asked. Not executed again and not reported as done:
    # the agent is told the outcome is unknown, and the entry stays as M09 holds it.
    if unknown is None:
        unknown = ToolResult(
            error=ToolError(
                code=OUTCOME_UNKNOWN,
                message="the outcome of this call is unknown; it was not sent again",
            ),
            outcome_unknown=True,
            untrusted=untrusted,
        )
    return unknown, key, False
