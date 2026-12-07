# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""An approved call is made under the key the approval was given for.

**The loop this guards against, measured on glue#76 on 2026-11-23.** One live assistant build
raised **78** `tool_approval` actions for `agents.request_test_run` in 24 minutes -- 77 approved,
**1 spent**, every one pointing at a ledger row still `intended`, one cycle every 18.8 s. Each call
carried a *different* `args_digest`, so the model was proposing a new call each time rather than the
same one being retried: the approval it had just been given belonged to a key nobody asked about
again.

M09 spends a `tool_approval` in `_through_gate`, and it spends it **before** deciding whether the
call may still go ahead. So `used_at IS NULL` on 77 of 78 is evidence that branch was never reached
with the action approved -- the engine did not ask again after the answer, or the answer arrived
after it had given up. Which of those it was cannot be read from the ledger rows, and the box logs
that would say are gone.

**What was missing here, and is the reason this file exists.** Nothing in this repository drove the
`await_approval` path at all: `tests/minimal/conftest.py` says the ledger's own paths are driven
"against M09's fake in ``tests/minimal/test_ledger.py``" and **that file does not exist**. So the
engine's side of an approval -- wait, then ask again under the same key -- was asserted by no test,
and a comment claiming coverage is how it stayed that way.

These tests do not ask whether M09 behaves. They ask whether the engine, given the answers M09's
contract says it gives, makes the approved call **once**, under the **same key**, with the **same
intent** -- and reports a refusal as a refusal rather than as an unknown outcome.

**What a one-box fake cannot show, stated here because a review round had to point it out.**
`GatesThenAnswersInOneBox` lets `wait_for_answer` return into the same `through_ledger` invocation.
**Production does not do that:** `oaf-orchestrator/ledger/service.py` says in its own comments that
"the run is ``waiting`` and its box will be stopped" and that "a wait stops the box, which only an
engine that can resume survives". So the real sequence ends the box mid-wait and the **next** box
prompts the model again. No unit test here stages that stop: the last test drives only the **error**
a stopped box delivers, and the three before it are one uninterrupted settlement.

So these tests do **not** support "the engine is not where the fault is" on their own. **All they
support** is that the engine's same-intent retry is correct within one invocation. That the live
loop happens *across* invocations, with no component holding the proposed call, comes from the
ledger rows and from `oaf-orchestrator`'s own comments -- not from anything asserted here.
"""

from typing import Any

import pytest
from oaf_kernel.contracts.m05_tools import ToolCall, ToolResult
from oaf_kernel.contracts.m09_orchestrator import (
    LedgerDecision,
    OperationIntent,
    OperationOutcome,
)
from oaf_kernel.errors import ApiError

from oaf_engines.minimal.ledger import REJECTED_CODE, LedgerRecords, through_ledger
from oaf_engines.minimal.tools import BUILTIN_TOOLS
from tests.fixtures import pinned

pytestmark = pytest.mark.anyio

KEY = "run_x:step_y:0"
ACTION = "pact_01"


class GatesThenAnswersInOneBox:
    """M09's answers to one uninterrupted settlement: ``await_approval``, then the answer decides.

    **Not a faithful box lifecycle.** A real wait stops the box; this fake returns into the same
    invocation, so it exercises the engine's retry and not the stop. See the module docstring.

    ``answer`` is what the person did. ``proceed_after`` is whether M09 then lets the call happen,
    which is the real sequence for an approval: open -> approved -> proceed, spent once.
    """

    def __init__(
        self,
        answer: str = "approved",
        proceed_after: bool = True,
        wait_raises: Exception | None = None,
    ) -> None:
        self.answer = answer
        self.proceed_after = proceed_after
        #: What a real wait does when the box is stopped under it (M09 *Waiting*).
        self.wait_raises = wait_raises
        self.rounds = 0
        self.waits: list[str] = []
        self.keys: list[str] = []
        self.completions: list[OperationOutcome] = []
        self.completed_keys: list[str] = []
        self.answered = False

    async def begin_operation(self, intent: OperationIntent) -> LedgerDecision:
        self.rounds += 1
        # **The key follows the intent, as M09's does.** A fake returning a constant would let an
        # engine that re-asked with a changed intent still look like it kept its key -- which a
        # review round found this file doing, and it is the exact property under test.
        key = f"{intent.run_id}:{intent.step_id}:{intent.item_index}:{intent.args_digest[:8]}"
        self.keys.append(key)
        if not self.answered:
            return LedgerDecision(
                key=key, action="await_approval", entry=None, pending_action_id=ACTION
            )
        if self.answer == "approved" and self.proceed_after:
            return LedgerDecision(key=key, action="proceed", entry=None, pending_action_id=ACTION)
        return LedgerDecision(key=key, action="rejected", entry=None, pending_action_id=ACTION)

    async def wait_for_answer(self, action_id: str) -> Any:
        self.waits.append(action_id)
        if self.wait_raises is not None:
            raise self.wait_raises
        self.answered = True
        return {"id": action_id, "status": self.answer}

    async def complete_operation(self, key: str, fencing: int, outcome: Any) -> Any:
        # The key matters as much as the outcome: completing under a different one settles
        # somebody else's row, which a count of completions cannot see.
        self.completed_keys.append(key)
        self.completions.append(outcome)
        return {}

    async def list_run_operations(self, cursor: str | None = None) -> dict[str, Any]:
        return {"items": [], "next_cursor": None}

    async def get_operation(self, key: str) -> dict[str, Any] | None:  # pragma: no cover
        return None


class Runner:
    def __init__(self) -> None:
        self.dispatches: list[Any] = []

    async def execute(self, call: Any) -> Any:
        self.dispatches.append(call)
        return ToolResult(output={"ok": True}, untrusted=False)

    async def reconcile(self, call: Any) -> Any:  # pragma: no cover - not reached
        raise AssertionError("not reconciling in these tests")


def _descriptor() -> Any:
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


async def _settle(ledger: Any, runner: Any) -> Any:
    records = LedgerRecords([], [])
    result, key, settled = await through_ledger(
        ledger=ledger,
        runner=runner,
        descriptor=_descriptor(),
        intent=_intent(),
        call=ToolCall(tool_id="files.write", schema_version=1, input={"path": "A.md"}),
        records=records,
        on_decided=None,
    )
    return result, key, settled, records


async def test_an_approved_call_is_made_once_under_the_same_key() -> None:
    """The sequence the live loop never completed: wait, ask again, proceed, dispatch once."""
    ledger, runner = GatesThenAnswersInOneBox(), Runner()
    result, key, settled, records = await _settle(ledger, runner)
    assert ledger.waits == [ACTION], f"the engine did not wait for the answer: {ledger.waits}"
    assert ledger.rounds >= 2, f"it never asked again after the answer: {ledger.rounds} round(s)"
    assert len(runner.dispatches) == 1, f"dispatched {len(runner.dispatches)} times for one call"
    # Every round asked under ONE key, and it is the key the intent derives -- not a constant the
    # fake handed back whatever it was sent.
    assert len(set(ledger.keys)) == 1, f"the key moved between rounds: {ledger.keys}"
    assert key == ledger.keys[0]
    # Completed under the SAME key it was begun under. A round found this test counting dispatches
    # and never looking at the completion's key, so an outcome written against another row would
    # have passed.
    assert ledger.completed_keys == [key], ledger.completed_keys
    # And the call that went out is the call that was approved, not merely one call.
    assert runner.dispatches[0].input == {"path": "A.md"}, runner.dispatches[0]
    assert settled is True
    assert result.error is None, result.error


async def test_asking_again_carries_the_same_intent_the_approval_was_given_for() -> None:
    """**The heart of it.** An approval is bound to one key and one `args_digest`.

    If the engine asked again with anything else -- a new `item_index`, a recomputed digest -- the
    grant would belong to a call nobody makes, which is the live symptom: 77 approvals against
    rows that stayed `intended`. So every intent of one settlement must be identical.
    """
    ledger, runner = GatesThenAnswersInOneBox(), Runner()
    _, _, _, records = await _settle(ledger, runner)
    assert len(records.intents) >= 2, records.intents
    first = records.intents[0]
    for later in records.intents[1:]:
        # The WHOLE intent, not a chosen four fields: a round found this comparing run, step,
        # item and digest while leaving `tool` and `fencing` free to move, either of which
        # breaks the property the name claims.
        assert later == first, f"the intent changed under the approval: {first} -> {later}"
    assert len(set(ledger.keys)) == 1, ledger.keys


async def test_a_refusal_is_reported_as_a_refusal_and_dispatches_nothing() -> None:
    """A no stays a no, and the model is told that rather than "outcome unknown".

    An unknown outcome invites the model to propose the call again, which is the shape of the live
    loop. **No refusal was observed in that run** -- its 78 actions were 77 approved and 1
    cancelled -- so this is a property worth holding, not a description of what happened.
    """
    ledger, runner = GatesThenAnswersInOneBox(answer="rejected"), Runner()
    result, _, settled, _ = await _settle(ledger, runner)
    assert runner.dispatches == [], "a refused call was dispatched"
    assert settled is True, "a refusal is a settled outcome, not an unknown one"
    assert result.error is not None and result.error.code == REJECTED_CODE, result.error


async def test_the_error_a_stopped_box_delivers_ends_the_call_without_an_outcome() -> None:
    """The **error** a stopped box delivers -- not the stop itself, which no unit test can stage.

    A real wait stops the box: M09 sets the run `waiting`, the credential is revoked, and the
    harness says that arrives as `auth.unauthenticated` and ends the box. The engine must let that
    end the box -- not swallow it into a tool result, because a *settled* answer here would tell the
    model something about a call whose approval is still open, and an `outcome_unknown` would invite
    it to propose the call again.

    **What this does and does not stage.** The fake raises an `auth.unauthenticated` the caller
    handed it. No run is set to `waiting`, no box is stopped and no credential is revoked -- a round
    was right that calling this "the production sequence" overstated it. What it establishes is
    narrower and still worth holding: given that error mid-wait, the engine makes no call and
    settles nothing, so no outcome is written for a call whose approval is still open.
    """
    stopped = ApiError("auth.unauthenticated", status=401)
    ledger = GatesThenAnswersInOneBox(wait_raises=stopped)
    runner = Runner()
    with pytest.raises(ApiError) as caught:
        await _settle(ledger, runner)
    assert caught.value.code == "auth.unauthenticated"
    assert ledger.waits == [ACTION], "it did not get as far as waiting"
    assert runner.dispatches == [], "a call was made for an approval still open"
    assert ledger.completions == [], f"an outcome was written anyway: {ledger.completions}"
    assert ledger.completed_keys == [], ledger.completed_keys
    assert len(set(ledger.keys)) == 1, ledger.keys
