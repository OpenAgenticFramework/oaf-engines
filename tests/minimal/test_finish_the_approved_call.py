# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A resumed box runs the call M9 holds an unspent approval for, from M9's own copy of it.

**The defect** (oaf-orchestrator#135). A run waiting on a `tool_approval` has its box stopped. The
proposed call lived only in that box, and the digest on the ledger row **identifies** arguments
without reproducing them -- so the next box asked the model again, got a similar call in different
words, and the approval that had been granted belonged to a key nobody would ask about again.
Measured on glue#76 across two models: 15 rows / 15 distinct digests on one, 18 / 18 on the other,
22 approvals granted and **1** spent, and the build then died of `provider.key_rejected` after 253
model calls.

**What changed here.** The engine now sends the call with its intent, M9 stores it, and a resumed
box fetches it by key and runs **that**. The previous attempt matched the call in the replayed
conversation by digest, which could only act when exactly one content was unsettled and
unambiguous -- and it fired **zero** times in a real run, because arguments cannot say which
occurrence of a repeated call a row belongs to and a real run has several writes in flight.

These tests use a fake ledger and no model.
"""

from typing import Any

import pytest
from oaf_box.agent.client import args_digest
from oaf_kernel.errors import ApiError
from oaf_kernel.providers.types import Message, TextPart, ToolCallPart, ToolResultPart

from oaf_engines.harness.record import (
    MARKER_FIELD,
    RECORD_UNREADABLE,
    STORED_CALL_MARKER,
    PriorStoredCall,
    PriorWrite,
    RunRecord,
    read_stored_calls,
)
from oaf_engines.minimal.engine import _TurnState
from oaf_engines.minimal.limits import StepBudget
from oaf_engines.minimal.memory import stored_call_id
from oaf_engines.minimal.tools import BUILTIN_TOOLS, OfferedTool
from tests.fixtures import pinned, run_spec
from tests.minimal.conftest import ProceedingLedger, RecordingSink
from tests.minimal.test_tool_loop import Engine

pytestmark = pytest.mark.anyio

SPEC = run_spec(fencing=2)
STEP = SPEC.step_id or SPEC.run_id
ARGS = {"number": 7, "verdict": "comment", "body": "as discussed"}


def _offered() -> dict[str, OfferedTool]:
    """The real built-in descriptors. `github.post_pull_request_review` and `git.open_pull_request`
    are the write/act ones -- `files.write` is `effect=read` and never reaches the ledger at all.
    The review is the stored call these tests run: the pull request is built from the box's working
    tree and is never run from a stored copy (`test_a_pull_request_is_left_to_the_model`)."""
    by_id = {d.tool_id: d for d in BUILTIN_TOOLS}
    tools = {}
    for use in pinned("github.post_pull_request_review", "git.open_pull_request", "files.read"):
        tool = OfferedTool(pin=use.pin, descriptor=by_id[use.pin.tool_id])
        tools[tool.name] = tool
    return tools


def _digest_of(args: dict[str, Any]) -> str:
    return args_digest(_offered()["github_post_pull_request_review"].call(dict(args)).input)


def _key(item: int) -> str:
    return f"{SPEC.run_id}:{STEP}:{item}"


def _row(item: int, digest: str, *, state: str = "intended") -> dict[str, Any]:
    """A ledger row as M9 serves it -- **including its `key`**.

    The engine asks about a row by the key the row carries, not by one composed from the run, step
    and item: the key's string form is M9's, and a fixture that composed it the same way the engine
    did could not catch a disagreement. A round pointed that out, and the first version of this
    helper left `key` out entirely -- which is why the loop skipped every row until it was added.
    """
    return {
        "key": _key(item),
        "item_index": item,
        "step_id": STEP,
        "state": state,
        "args_digest": digest,
        "tool": {"tool_id": "github.post_pull_request_review", "schema_version": 1},
    }


class ServingLedger(ProceedingLedger):
    """M9 as the contract describes it: the list carries no call, `getOperation` serves one.

    `served` maps a key to what `getOperation` returns for it. A key absent from it answers a row
    with **no** `proposed_call`, which is what M9 does for any row that is not `intended` and still
    gated with an approved, unspent action.
    """

    def __init__(self, served: dict[str, dict[str, Any]] | None = None) -> None:
        super().__init__()
        self.served = served or {}
        self.fetched: list[str] = []

    async def get_operation(self, key: str) -> dict[str, Any] | None:
        self.fetched.append(key)
        return self.served.get(key)


def _state(history: list[Message], runner: Any) -> Any:
    return _TurnState(
        budget=StepBudget.for_run(SPEC),
        history=history,
        tool_specs=[],
        tool_ids={},
        runner=runner,
        offered=_offered(),
    )


async def _finish(
    rows: list[dict[str, Any]],
    served: dict[str, dict[str, Any]] | None = None,
    history: list[Message] | None = None,
) -> Any:
    engine = Engine().engine
    ledger = ServingLedger(served)
    ledger.held_rows = rows
    engine._ledger = ledger
    engine._read_ledger_items = True
    await engine._adopt_ledger_items(SPEC)
    harness = Engine()
    state = _state(history if history is not None else [], harness.runner)
    recorded: list[Message] = []
    finished = await engine._finish_unanswered_calls(SPEC, RecordingSink(SPEC), state, recorded)
    return finished, ledger, harness, recorded


async def test_the_stored_call_is_run_without_asking_the_model() -> None:
    """**The fix.** M9 serves the call for the gated row and the box runs it under that key."""
    digest = _digest_of(ARGS)
    finished, ledger, harness, recorded = await _finish(
        [_row(3, digest)],
        {_key(3): {**_row(3, digest), "proposed_call": {"schema_version": 1, "input": ARGS}}},
    )
    # A **pair**: the assistant turn carrying the call, then its result. A tool result whose call
    # appears in no preceding message is one a provider refuses, which a round caught.
    assert isinstance(finished, list) and len(finished) == 2, finished
    assert [m.role for m in finished] == ["assistant", "tool"]
    assert recorded is finished or recorded == finished
    assert [i.item_index for i in ledger.intents] == [3], ledger.intents
    # Under the taken key, which is what spends the approval rather than making a new one.
    assert ledger.fetched == [_key(3)], ledger.fetched
    assert harness.provider.requests == [], "the model was asked for a replacement call"


async def test_several_unsettled_rows_are_each_run() -> None:
    """**What the previous version could not do, and the reason it fired zero times.**

    It required exactly one unsettled content, so a real run -- which always has several writes in
    flight -- was never acted on. With the call stored per key there is nothing to disambiguate.
    """
    first, second = ARGS, {"number": 8, "verdict": "comment", "body": "b"}
    d1, d2 = _digest_of(first), _digest_of(second)
    finished, ledger, _, recorded = await _finish(
        [_row(3, d1), _row(4, d2)],
        {
            _key(3): {**_row(3, d1), "proposed_call": {"schema_version": 1, "input": first}},
            _key(4): {**_row(4, d2), "proposed_call": {"schema_version": 1, "input": second}},
        },
    )
    # Two calls, each as its own well-formed pair, in item order.
    assert isinstance(finished, list) and len(finished) == 4, finished
    assert [m.role for m in finished] == ["assistant", "tool", "assistant", "tool"]
    assert sorted(i.item_index for i in ledger.intents) == [3, 4], ledger.intents


PR_ARGS = {"title": "Add HELLO.md", "body": "says hello"}


def _pr_row(item: int) -> dict[str, Any]:
    digest = args_digest(_offered()["git_open_pull_request"].call(dict(PR_ARGS)).input)
    return {**_row(item, digest), "tool": {"tool_id": "git.open_pull_request", "schema_version": 1}}


async def test_a_pull_request_is_left_to_the_model() -> None:
    """**The phase 3 exit regression** (glue 1ac02ae). A re-claimed box clones the checkout afresh,
    so the `files.write` calls an earlier box made are gone, and the stored `git.open_pull_request`
    answered `git.nothing_to_commit`, spent the approval, and the run asked a person again. The
    row is left unsettled and unrun, and the box says why."""
    row = _pr_row(3)
    sink = RecordingSink(SPEC)
    engine = Engine().engine
    ledger = ServingLedger(
        {_key(3): {**row, "proposed_call": {"schema_version": 1, "input": PR_ARGS}}}
    )
    ledger.held_rows = [row]
    engine._ledger = ledger
    engine._read_ledger_items = True
    await engine._adopt_ledger_items(SPEC)
    state = _state([], Engine().runner)
    recorded: list[Message] = []
    finished = await engine._finish_unanswered_calls(SPEC, sink, state, recorded)
    assert finished == [], finished
    assert ledger.intents == [], "the pull request was opened from a checkout with no commit"
    assert ledger.fetched == [], "its stored call was fetched, and so could have been run"
    said = [e.payload.get("message", "") for e in sink.events if e.type == "run.progress.reported"]
    assert any("git.open_pull_request" in m and "afresh" in m for m in said), said


async def test_the_models_pull_request_reuses_the_approved_row() -> None:
    """**And the approval is still spent by the same call.** The model proposes the same pull
    request again; it goes under the row's own item, so M9 answers for the approved row rather
    than opening a new approval."""
    row = _pr_row(3)
    engine = Engine().engine
    ledger = ServingLedger()
    ledger.held_rows = [row]
    engine._ledger = ledger
    engine._read_ledger_items = True
    content = ("git.open_pull_request", 1, row["args_digest"])
    item, fresh = await engine._item_for(SPEC, content)
    assert (item, fresh) == (3, False)


async def test_a_row_m9_serves_no_call_for_is_left_alone() -> None:
    """M9 withholds the call for any row that is not gated with an approved, unspent action --
    including an `intended` row whose `proceeded` is true, which may already have dispatched. The
    box must not invent one, and must not ask the model for one either."""
    digest = _digest_of(ARGS)
    finished, ledger, harness, recorded = await _finish(
        [_row(3, digest)], {_key(3): _row(3, digest)}
    )
    assert finished == [], finished
    assert ledger.intents == [], "a call was made for a row M9 served none for"
    assert ledger.fetched == [_key(3)], "it should still have asked"


async def test_a_served_call_whose_digest_disagrees_is_refused() -> None:
    """**The guard that holds if either side is wrong.**

    The row records a digest; the served input must hash to it. A mismatch is not executed, and it
    is reported rather than skipped silently -- a silent skip reads as "nothing was waiting".
    """
    digest = _digest_of(ARGS)
    wrong = {"number": 7, "verdict": "approve", "body": "not approved"}
    finished, ledger, _, recorded = await _finish(
        [_row(3, digest)],
        {_key(3): {**_row(3, digest), "proposed_call": {"schema_version": 1, "input": wrong}}},
    )
    assert finished == [], finished
    assert ledger.intents == [], "a call nobody approved was executed"


async def test_a_settled_row_is_not_run_again() -> None:
    """Only an unsettled row is a candidate: a settled one's content is in `_replay`, and its
    effect has already happened."""
    digest = _digest_of(ARGS)
    finished, ledger, _, recorded = await _finish(
        [_row(3, digest, state="succeeded")],
        {_key(3): {**_row(3, digest), "proposed_call": {"schema_version": 1, "input": ARGS}}},
    )
    assert finished == [], finished
    assert ledger.fetched == [], "a settled row was fetched, which it need not be"


async def test_a_tool_no_longer_offered_is_not_run() -> None:
    """A row for a tool this run does not pin any more: nothing here may call it."""
    digest = _digest_of(ARGS)
    row = {**_row(3, digest), "tool": {"tool_id": "connections.create", "schema_version": 1}}
    finished, ledger, _, recorded = await _finish(
        [row], {_key(3): {**row, "proposed_call": {"schema_version": 1, "input": ARGS}}}
    )
    assert finished == [], finished
    assert ledger.intents == []


async def test_a_call_already_answered_in_the_history_is_not_repeated() -> None:
    """If this box has already answered that stored call in this turn, it is not sent twice."""
    digest = _digest_of(ARGS)
    history = [
        Message(role="user", parts=[TextPart(text="open it")]),
        Message(
            role="tool", parts=[ToolResultPart(tool_call_id=f"stored:{_key(3)}", content="ok")]
        ),
    ]
    finished, ledger, _, recorded = await _finish(
        [_row(3, digest)],
        {_key(3): {**_row(3, digest), "proposed_call": {"schema_version": 1, "input": ARGS}}},
        history=history,
    )
    assert finished == [], finished
    assert ledger.intents == []


async def test_the_intent_carries_the_call_so_m9_can_store_it() -> None:
    """The inbound half: without it M9 is never told the call and could serve nothing back."""
    harness = Engine()
    engine = harness.engine
    ledger = ServingLedger()
    engine._ledger = ledger
    call = ToolCallPart(id="c1", name="github_post_pull_request_review", arguments=ARGS)
    state = _state([], harness.runner)
    await engine._run_call(RecordingSink(SPEC), SPEC, harness.runner, state.offered, call)
    assert ledger.intents, "no intent was recorded"
    sent = ledger.intents[-1]
    assert sent.proposed_call is not None, "the intent carried no call"
    assert sent.proposed_call.input == ARGS
    assert sent.args_digest == args_digest(ARGS)


async def test_a_tool_at_another_schema_version_is_not_run() -> None:
    """**A round's P1.** Matching on `tool_id` alone allows two faults.

    A tool now offered at a different schema version makes different *content*, so `_item_for`
    would allocate a second key while this approved row stayed available -- the same logical effect
    twice once both proceed. And a tool id whose current descriptor no longer writes would be run
    by `_run_call` directly, with no ledger and therefore no authorisation at all.
    """
    digest = _digest_of(ARGS)
    row = {
        **_row(3, digest),
        "tool": {"tool_id": "github.post_pull_request_review", "schema_version": 7},
    }
    finished, ledger, _, _ = await _finish(
        [row],
        {_key(3): {**row, "proposed_call": {"schema_version": 7, "input": ARGS}}},
    )
    assert finished == [], finished
    assert ledger.intents == [], "a call was run for a version this run does not offer"


async def test_a_served_call_for_another_schema_version_is_refused() -> None:
    """The row's version and the served call's version must agree too.

    The digest is over the arguments only, so it cannot tell two versions of one call apart.
    """
    digest = _digest_of(ARGS)
    finished, ledger, _, _ = await _finish(
        [_row(3, digest)],
        {_key(3): {**_row(3, digest), "proposed_call": {"schema_version": 2, "input": ARGS}}},
    )
    assert finished == [], finished
    assert ledger.intents == []


async def test_a_row_with_no_key_is_not_asked_about() -> None:
    """No key, no question -- and none is composed from the run, step and item.

    The key's string form is M9's. Composing one here would be an assumption, and a row M9 did not
    name is one this box cannot ask about.
    """
    digest = _digest_of(ARGS)
    row = {k: v for k, v in _row(3, digest).items() if k != "key"}
    finished, ledger, _, _ = await _finish(
        [row], {_key(3): {**row, "proposed_call": {"schema_version": 1, "input": ARGS}}}
    )
    assert finished == [], finished
    assert ledger.fetched == [], "it composed a key for a row that did not carry one"


async def test_results_are_recorded_as_each_call_completes() -> None:
    """**Exception safety.** The list is handed in, so a later failure cannot discard earlier work.

    A round found the results living only inside the helper: if a second call raised, the first
    call's effect had happened and its result went out with the exception. They are appended as
    each completes, which is also what keeps each pair adjacent.
    """
    first, second = ARGS, {"number": 8, "verdict": "comment", "body": "b"}
    d1, d2 = _digest_of(first), _digest_of(second)
    engine = Engine().engine
    ledger = ServingLedger(
        {
            _key(3): {**_row(3, d1), "proposed_call": {"schema_version": 1, "input": first}},
            _key(4): {**_row(4, d2), "proposed_call": {"schema_version": 1, "input": second}},
        }
    )
    ledger.held_rows = [_row(3, d1), _row(4, d2)]
    engine._ledger = ledger
    engine._read_ledger_items = True
    await engine._adopt_ledger_items(SPEC)
    harness = Engine()
    state = _state([], harness.runner)
    recorded: list[Message] = []

    calls = {"n": 0}
    original = engine._run_call

    async def fail_on_the_second(*a: Any, **k: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 2:
            raise ApiError("platform.internal", status=500)
        return await original(*a, **k)

    engine._run_call = fail_on_the_second  # type: ignore[method-assign]
    with pytest.raises(ApiError):
        await engine._finish_unanswered_calls(SPEC, RecordingSink(SPEC), state, recorded)
    # The first call's pair survived the exception, because it was appended before the second ran.
    assert [m.role for m in recorded] == ["assistant", "tool"], recorded


async def test_a_row_for_a_tool_that_no_longer_writes_is_not_run() -> None:
    """**The unguarded half of a round's P1**, found by a mutation surviving.

    `test_a_tool_at_another_schema_version_is_not_run` catches the version, not this: a tool offered
    at the **right** version whose current descriptor is `effect=read` would be run by `_run_call`
    **directly**, with no ledger call and therefore no authorisation at all. `files.read` is such a
    tool, offered to this run and non-writing.
    """
    args = {"path": "A.md"}
    read_tool = _offered()["files_read"]
    digest = args_digest(read_tool.call(dict(args)).input)
    row = {
        "key": _key(5),
        "item_index": 5,
        "step_id": STEP,
        "state": "intended",
        "args_digest": digest,
        "tool": {"tool_id": "files.read", "schema_version": 1},
    }
    finished, ledger, _, _ = await _finish(
        [row], {_key(5): {**row, "proposed_call": {"schema_version": 1, "input": args}}}
    )
    assert finished == [], finished
    assert ledger.intents == [], "a non-writing tool was run with no ledger call"
    assert ledger.fetched == [], "it should not even ask about a tool that does not write"


# --- a result an earlier box got and never remembered (OpenAgenticFramework#76) ------------------
#
# Measured on glue 7551221, oaf-engines#74 in the image: a resumed box ran the stored
# `agents.request_test_run`; that call asked the person to approve the test, the run went back to
# `waiting`, and the box was stopped before its turn reached memory. The result ("waiting for
# approval, action pact_...") was in M9's ledger and nowhere else, so the next box asked the model
# again, got the call reworded, and went round once per approval.


WAITING = {"status": "waiting_for_approval", "revision": 4, "action_id": "pact_test_plan"}


def _settled_row(state: str = "succeeded", **extra: Any) -> dict[str, Any]:
    return {**_row(3, _digest_of(ARGS), state=state), **extra}


async def _show(
    write_state: str,
    served: dict[str, dict[str, Any]],
    history: list[Message] | None = None,
    cut: bool = False,
) -> Any:
    """A box whose record says an earlier box began the stored call for row 3, and that the row
    is now ``write_state``."""
    engine = Engine().engine
    ledger = ServingLedger(served)
    engine._ledger = ledger
    engine._adopt_record(
        SPEC,
        RunRecord(
            writes=(
                PriorWrite(
                    3,
                    _key(3),
                    ("github.post_pull_request_review", 1, _digest_of(ARGS)),
                    write_state,
                ),
            ),
            stored_calls=(
                PriorStoredCall(_key(3), "github.post_pull_request_review", 1, ARGS, cut=cut),
            ),
        ),
    )
    harness = Engine()
    state = _state(history if history is not None else [], harness.runner)
    recorded: list[Message] = []
    finished = await engine._finish_unanswered_calls(SPEC, RecordingSink(SPEC), state, recorded)
    return finished, ledger, harness


async def test_a_settled_stored_call_is_shown_from_the_ledger_and_not_run_again() -> None:
    finished, ledger, harness = await _show("succeeded", {_key(3): _settled_row(result=WAITING)})
    assert isinstance(finished, list) and [m.role for m in finished] == ["assistant", "tool"]
    call = finished[0].parts[0]
    assert isinstance(call, ToolCallPart)
    assert call.id == stored_call_id(_key(3)) and call.arguments == ARGS
    result = finished[1].parts[0]
    assert isinstance(result, ToolResultPart) and result.tool_call_id == call.id
    assert "pact_test_plan" in str(result.content) and not result.is_error
    # Read, not run: no intent, so no second effect and no new approval.
    assert ledger.intents == [], ledger.intents
    assert ledger.fetched == [_key(3)]
    assert harness.provider.requests == []


async def test_a_stored_error_is_shown_as_the_error() -> None:
    finished, _, _ = await _show(
        "failed",
        {
            _key(3): _settled_row(
                "failed", error={"code": "pending_action.not_approved", "message": "no"}
            )
        },
    )
    assert isinstance(finished, list) and len(finished) == 2
    result = finished[1].parts[0]
    assert isinstance(result, ToolResultPart) and result.is_error


async def test_an_older_boxs_stored_unknown_outcome_is_shown_not_a_crash() -> None:
    """A row an older box wrote ``failed`` with the code and no field (OpenAgenticFramework#629).
    The kernel admits that code only with ``ToolResult.outcome_unknown``, so a rebuild that dropped
    the field would raise here and end the resumed box."""
    error = {"code": "tool.outcome_unknown", "message": "no answer"}
    finished, ledger, _ = await _show("failed", {_key(3): _settled_row("failed", error=error)})
    assert isinstance(finished, list) and len(finished) == 2
    result = finished[1].parts[0]
    assert isinstance(result, ToolResultPart) and result.is_error
    assert "tool.outcome_unknown" in str(result.content)
    assert ledger.intents == []


async def test_a_result_already_remembered_is_not_shown_twice() -> None:
    """The control: the turn did reach memory, so there is nothing owed and nothing is fetched."""
    history = [
        Message(
            role="assistant", parts=[ToolCallPart(id=f"stored:{_key(3)}", name="x", arguments={})]
        ),
        Message(
            role="tool", parts=[ToolResultPart(tool_call_id=f"stored:{_key(3)}", content="ok")]
        ),
    ]
    finished, ledger, _ = await _show(
        "succeeded", {_key(3): _settled_row(result=WAITING)}, history=history
    )
    assert finished == [], finished
    assert ledger.fetched == []


async def test_an_unsettled_stored_call_is_asked_about_under_its_own_key() -> None:
    """A row still ``intended`` has no result to show. The box was stopped in that call, so the
    same call goes to M9 again under its own item, and M9 decides (oaf-engines#29)."""
    _, ledger, _ = await _show("intended", {_key(3): _row(3, _digest_of(ARGS))})
    assert [(i.item_index, i.args_digest) for i in ledger.intents] == [(3, _digest_of(ARGS))]


async def test_a_shortened_stored_call_is_never_sent() -> None:
    """The marker of a large write holds a shortened copy: shown when settled, never made."""
    finished, ledger, _ = await _show("intended", {_key(3): _row(3, _digest_of(ARGS))}, cut=True)
    assert ledger.intents == []
    assert "may or may not have been made" in finished[1].parts[0].content
    finished, ledger, _ = await _show("succeeded", {_key(3): _settled_row()}, cut=True)
    assert [m.role for m in finished] == ["assistant", "tool"]
    assert ledger.intents == []


async def test_a_row_the_ledger_still_holds_unsettled_is_not_shown() -> None:
    """The record said settled, M9 now says otherwise: M9's answer wins."""
    finished, _, _ = await _show("succeeded", {_key(3): _settled_row("outcome_unknown")})
    assert finished == [], finished


async def test_the_box_that_runs_a_stored_call_marks_it_first_and_the_next_box_reads_it() -> None:
    """The round trip, both halves from production code: the marker the running box writes is
    the one the next box's record is read from."""
    digest = _digest_of(ARGS)
    engine = Engine().engine
    ledger = ServingLedger(
        {_key(3): {**_row(3, digest), "proposed_call": {"schema_version": 1, "input": ARGS}}}
    )
    ledger.held_rows = [_row(3, digest)]
    engine._ledger = ledger
    engine._read_ledger_items = True
    await engine._adopt_ledger_items(SPEC)
    harness = Engine()
    sink = RecordingSink(SPEC)
    await engine._finish_unanswered_calls(SPEC, sink, _state([], harness.runner), [])
    events = [{"type": e.type, "payload": e.payload} for e in sink.events]
    kinds = [
        e["payload"][MARKER_FIELD]["kind"]
        for e in events
        if e["type"] == "run.log.appended" and MARKER_FIELD in e["payload"]
    ]
    assert STORED_CALL_MARKER in kinds, kinds
    # Before the call: the marker precedes the call's own report.
    first_marker = next(
        i
        for i, e in enumerate(events)
        if e["type"] == "run.log.appended"
        and e["payload"].get(MARKER_FIELD, {}).get("kind") == STORED_CALL_MARKER
    )
    first_call = next(i for i, e in enumerate(events) if e["type"] == "run.tool_call.started")
    assert first_marker < first_call
    assert read_stored_calls(events) == [
        PriorStoredCall(_key(3), "github.post_pull_request_review", 1, ARGS)
    ]


def _marker_event(**body: Any) -> dict[str, Any]:
    return {"type": "run.log.appended", "payload": {"line": "x", MARKER_FIELD: body}}


def test_a_key_marked_twice_is_one_stored_call() -> None:
    marker = {"kind": STORED_CALL_MARKER, "key": "k1", "tool_id": "t", "schema_version": 1}
    events = [
        _marker_event(**marker, input={"a": 1}),
        _marker_event(**marker, input={"a": 1}),
    ]
    assert read_stored_calls(events) == [PriorStoredCall("k1", "t", 1, {"a": 1})]


@pytest.mark.parametrize(
    "body",
    [
        {"key": "k1", "tool_id": "t", "schema_version": 1},
        {"key": "", "tool_id": "t", "schema_version": 1, "input": {}},
        {"key": "k1", "tool_id": "t", "schema_version": "1", "input": {}},
        {"key": "k1", "tool_id": "t", "schema_version": 1, "input": "not an object"},
    ],
)
def test_an_unreadable_stored_call_marker_is_refused_not_skipped(body: dict[str, Any]) -> None:
    with pytest.raises(ApiError) as caught:
        read_stored_calls([_marker_event(kind=STORED_CALL_MARKER, **body)])
    assert caught.value.code == RECORD_UNREADABLE


# --- the same create, approved twice (oaf-engines#26) --------------------------------------------

CREATE = "agents.create"
NEW_AGENT = {"name": "Support assistant"}
MADE = {"agent": {"id": "agt_1"}, "changed": True}


async def _second_create(
    first: dict[str, Any] | None,
    given: dict[str, Any] = NEW_AGENT,
    asked_in: int = 1,
    history: list[Message] | None = None,
) -> Any:
    """Row 3 is a create M9 holds as ``first``, proposed in input 1; row 4 is an approved one an
    earlier box never ran, proposed in input ``asked_in``."""
    descriptor = next(iter(_offered().values())).descriptor.model_copy(
        update={"tool_id": CREATE, "name": CREATE, "effect": "write_act"}
    )
    pin = next(iter(_offered().values())).pin.model_copy(update={"tool_id": CREATE})
    tool = OfferedTool(pin=pin, descriptor=descriptor)
    version = pin.schema_version
    old, new = args_digest(NEW_AGENT), args_digest(given)
    call = {"schema_version": version, "input": given}
    served = {_key(4): {**_row(4, new), "proposed_call": call}}
    writes = [PriorWrite(4, _key(4), (CREATE, version, new), "intended", asked_in)]
    if first is not None:
        served[_key(3)] = {**_row(3, old), **first}
        writes.append(PriorWrite(3, _key(3), (CREATE, version, old), first["state"], 1))
    engine = Engine().engine
    ledger = ServingLedger(served)
    engine._ledger = ledger
    engine._adopt_record(SPEC, RunRecord(writes=tuple(writes)))
    state = _state(history or [], Engine().runner)
    state.offered = {tool.name: tool}
    sink = RecordingSink(SPEC)
    finished = await engine._finish_unanswered_calls(SPEC, sink, state, [])
    return engine, finished, ledger, sink


async def test_a_second_approved_identical_create_is_not_run() -> None:
    """The model proposed the same create twice and both were approved; the next box ran the
    leftover one and made a duplicate agent. It is answered with what the first one made."""
    _, finished, ledger, sink = await _second_create({"state": "succeeded", "result": MADE})
    assert ledger.intents == [], "the duplicate was created"
    assert [m.role for m in finished] == ["assistant", "tool"]
    assert "agt_1" in finished[1].parts[0].content
    said = [e.payload.get("message", "") for e in sink.events]
    assert any("already made" in m for m in said), said


@pytest.mark.parametrize("shown_before", [False, True])
async def test_the_same_create_asked_again_replays_the_first_one(shown_before: bool) -> None:
    """Not the leftover approval, which would make the duplicate with nobody asked; also in a
    later box, whose memory already holds the answer."""
    history = [
        Message(
            role="tool", parts=[ToolResultPart(tool_call_id=stored_call_id(_key(4)), content="ok")]
        )
    ]
    engine, finished, ledger, _ = await _second_create(
        {"state": "succeeded", "result": MADE}, history=history if shown_before else None
    )
    assert ledger.intents == []
    assert len(finished) == (0 if shown_before else 2)
    content = (CREATE, 1, args_digest(NEW_AGENT))
    assert await engine._item_for(SPEC, content) == (3, False)


@pytest.mark.parametrize(
    ("first", "given", "asked_in"),
    [
        (None, NEW_AGENT, 1),
        ({"state": "failed", "error": {"code": "platform.internal"}}, NEW_AGENT, 1),
        ({"state": "succeeded", "result": MADE}, {"name": "Another assistant"}, 1),
        # A copy the person asked for in a later message, and approved.
        ({"state": "succeeded", "result": MADE}, NEW_AGENT, 2),
    ],
)
async def test_an_approved_create_that_is_not_a_repeat_is_still_run(
    first: dict[str, Any] | None, given: dict[str, Any], asked_in: int
) -> None:
    _, _, ledger, _ = await _second_create(first, given, asked_in)
    assert [i.item_index for i in ledger.intents] == [4]


async def test_two_identical_approved_writes_that_are_not_creates_both_run() -> None:
    """The control: a person approved two identical comments, and both are posted as before."""
    digest = _digest_of(ARGS)
    call = {"schema_version": 1, "input": ARGS}
    _, ledger, _, _ = await _finish(
        [_row(3, digest, state="succeeded"), _row(4, digest)],
        {_key(4): {**_row(4, digest), "proposed_call": call}},
    )
    assert [i.item_index for i in ledger.intents] == [4]
