# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The assistant's per-turn guard (OpenAgenticFramework#637; M15 *Amendments (2026-11-28, #637)*).

Measured with the beta tester on 2026-11-28: a workflow step failed with a bare ``box_exited`` and
no reason, and the assistant kept adding and removing nodes and testing again, without end. With no
cause to read, every turn was another random change. This module is what stops that, for a run
whose memory binding is ``assistant_conversation`` only. A turn is one input of the long-lived run,
the unit ``max_steps`` already counts per (M07 rule 2).

1. **A budget per turn.** At most ``TURN_TEST_RUN_BUDGET`` test-run requests
   (``TURN_TEST_RUN_TOOLS`` without ``action_id``: the call that asks; the call that carries out an
   approved action is that same test run), and at most ``TURN_DRAFT_EDIT_BUDGET`` calls of
   ``TURN_DRAFT_EDIT_TOOLS`` **once the turn is fixing**: from the first failed test run it reads
   with ``runs.get``, until it reads a test run that passed after it. Building is not counted: the
   three recorded sample builds make 7 to 9 edits in their one turn, and a budget of 8 from the
   first edit refused two of them. Nor is a change after a passing test: a test can pass with
   output that is still wrong (no items, the wrong fields), and fixing that is the work the person
   asked for. Counting from the first test request instead refused the last edit of a workflow
   built after its agent's passing test, and the model stopped to ask how to go on. The loop this
   exists for is test, fail, change, test; its edits all follow a failed test, and the test budget
   bounds it however the edits are counted. A call past either number is **not made**: ``admit``
   answers it as the tool's error ``assistant.turn_budget_reached``, whose message tells the model
   to end the turn, say what is still wrong and what it would change next, and ask whether to go
   on. Every admitted call counts, whatever it answers: a failing edit is still an attempt.
2. **Repeated failures are named.** A ``runs.get`` result showing a failed test run with the same
   ``failed_step`` and ``status_reason`` as an earlier failed test run of the same definition gets a
   ``platform_note`` (a passing test run of that definition in between starts the count again).
   This count spans turns: "consecutive test runs" is what it measures, and those are often one per
   turn. A tool error with the same tool and code as an earlier one in the same turn gets the note
   in its message.
3. **A failure with no cause is not guessed at.** A failed test run whose ``status_reason`` is
   ``box_exited``, an ``exit_<n>`` code or none gets a note: read ``runs.events`` once, and if no
   cause is there, say so and stop.
4. **No add-then-remove churn.** Removing a workflow node or an agent tool the same turn added (or
   adding back one it removed that way) gets a note: stop and ask the person. A node whose add was
   answered with its settings refused (``settings_invalid``) is not counted as added: replacing a
   step the platform refused is a fix (OpenAgenticFramework#733).

5. **An approval is used before the draft changes** (OpenAgenticFramework#29). An approval of a
   publish or a test run holds only for the draft the person saw. Some models edited the draft
   between the approval and the call that uses it, so the approval matched nothing and a new card
   appeared; one build took five. When a turn's input is an approval, a draft edit or a request for
   another card is answered ``pending_action.changed_since_approval`` and not made until the model
   has called a request tool with that ``action_id``. Whatever that call answers, edits are open
   again, so an approval the platform refuses never blocks the fix it needs; so does the person's
   next message. A box resumed after a card was answered holds to this from the start, before it
   reaches the input that carries the approval.

**What it does not survive.** The counts live in this box. A box resumed in the middle of a turn
(after a gated call's approval, which is not an input) starts them again; a resumed turn is already
one a person stepped into. The prompt states the same rules, so an engine without this guard still
asks the model to follow them.
"""

from collections import Counter
from collections.abc import Mapping
from typing import Any

from oaf_kernel.contracts.m05_tools import ToolError, ToolResult
from oaf_kernel.contracts.m15_assistant import (
    TURN_DRAFT_EDIT_BUDGET,
    TURN_DRAFT_EDIT_TOOLS,
    TURN_TEST_RUN_BUDGET,
    TURN_TEST_RUN_TOOLS,
)

__all__ = ["APPROVAL_FIRST_CODE", "BUDGET_CODE", "CARD_TOOLS", "NOTE_FIELD", "TurnGuard"]

BUDGET_CODE = "assistant.turn_budget_reached"
#: The code of a call that would leave an approval the person just gave matching nothing.
APPROVAL_FIRST_CODE = "pending_action.changed_since_approval"
#: The request tools whose card holds only for the draft it shows.
CARD_TOOLS = TURN_TEST_RUN_TOOLS | {"agents.request_publish", "workflows.request_publish"}
#: The key the guard adds to a successful result's output.
NOTE_FIELD = "platform_note"

_EDITS_SPENT = (
    "this turn has made its {n} draft edits since a test failed, the most one message allows, so "
    "this edit was not made. Make no more changes now: end this turn, tell the person what is "
    "still wrong, what you changed, and the one change you would make next, and ask whether to go "
    "on with it"
)
_TESTS_SPENT = (
    "this turn has asked for its {n} test runs, the most one message allows, so no test was asked "
    "for. Do not test again now: end this turn, tell the person what the last test showed is "
    "still wrong and what you would change next, and ask whether to go on with it"
)
_APPROVAL_FIRST = (
    "this call was not made: the person has answered {action}. If they approved it, a change now "
    "would make that approval useless and they would have to approve again. First call the "
    "request tool that asked for it, with action_id {action}; after that you can go on"
)
_SAME_ERROR = (
    " This call has now failed {n} times in this turn with {code}. Stop changing things: tell the "
    "person what failed, what you already tried and what you would try next, and ask whether to "
    "go on."
)
_SAME_FAILURE = (
    "step {step} has now failed {n} test runs in a row with {code}. Stop changing the {kind}: tell "
    "the person which step fails, with which code, what you already tried and what you would try "
    "next, and ask whether to go on."
)
_NO_CAUSE = (
    "this test run failed and the platform recorded no cause ({code}). Read runs.events for this "
    "run once; if no cause is there, tell the person you cannot see why it failed and stop. Do "
    "not change the {kind} to guess."
)
_CHURN_REMOVED = (
    "you added {what} earlier in this turn and have now removed it again. Do not add it back in "
    "this turn: stop, tell the person what you are trying to fix, and ask whether to go on."
)
_CHURN_READDED = (
    "you added and removed {what} earlier in this turn, and have now added it again. Stop "
    "changing it: tell the person what you are trying to fix, and ask whether to go on."
)

#: Each churn-tracked tool: the argument naming the target and the one naming what was added.
_ADDS = {
    "workflows.add_node": ("workflow_id", "node_id"),
    "agents.add_tool": ("agent_id", "tool_id"),
}
_REMOVES = {
    "workflows.remove_node": ("workflow_id", "node_id"),
    "agents.remove_tool": ("agent_id", "tool_id"),
}


class TurnGuard:
    """One assistant run's guard. ``restart`` at each new input; ``admit`` before a call;
    ``annotate`` on the result the model is shown."""

    def __init__(
        self,
        edit_budget: int = TURN_DRAFT_EDIT_BUDGET,
        test_budget: int = TURN_TEST_RUN_BUDGET,
    ) -> None:
        self._edit_budget = edit_budget
        self._test_budget = test_budget
        self._edits = 0
        self._tests = 0
        #: The approval this turn's input brought, until a call uses it (rule 5).
        self._approved: str | None = None
        #: The approvals this box's calls already used, which their own input may still name.
        self._used: set[str] = set()
        #: Whether this turn is fixing: it read a failed test run and no later passing one.
        self._fixing = False
        #: ``started_at`` of the newest failed test run this turn read (``""`` when unknown).
        self._failed_at = ""
        self._errors: Counter[tuple[str, str]] = Counter()
        self._added: set[tuple[str, str, str]] = set()
        self._churned: set[tuple[str, str, str]] = set()
        #: (definition id, failed step, status reason) -> the failed test runs seen with them.
        #: Each run's ``started_at`` (ISO text as M9 serialises it, ``""`` when absent), so a
        #: passing run clears only the failures that started before it.
        self._failures: dict[tuple[str, str, str], dict[str, str]] = {}

    def restart(self, approved: object = None) -> None:
        """A new input: a new turn. The test-run failures are kept (rule 2 spans turns).
        ``approved`` is the action the input says a person approved, if it is one."""
        self._approved = None
        self.answered(approved)
        self._edits = 0
        self._tests = 0
        self._fixing = False
        self._failed_at = ""
        self._errors.clear()
        self._added.clear()
        self._churned.clear()

    def answered(self, action: object) -> None:
        """A person answered the card ``action``: its request tool is called before any edit."""
        if isinstance(action, str) and action not in self._used:
            self._approved = action

    def used(self, action: object) -> None:
        """A call already carried ``action``: its approval is spent and holds nothing back."""
        if isinstance(action, str):
            self._used.add(action)
            if action == self._approved:
                self._approved = None

    def admit(self, tool_id: str, args: Mapping[str, Any]) -> ToolResult | None:
        """``None`` to make the call (and count it), else the error the model is answered with."""
        action = args.get("action_id")
        if isinstance(action, str):
            self.used(action)
        elif self._approved is not None and (
            tool_id in TURN_DRAFT_EDIT_TOOLS or tool_id in CARD_TOOLS
        ):
            return _refused(_APPROVAL_FIRST.format(action=self._approved), code=APPROVAL_FIRST_CODE)
        if tool_id in TURN_DRAFT_EDIT_TOOLS:
            if not self._fixing:
                return None
            if self._edits >= self._edit_budget:
                return _refused(_EDITS_SPENT.format(n=self._edit_budget))
            self._edits += 1
        elif tool_id in TURN_TEST_RUN_TOOLS and "action_id" not in args:
            if self._tests >= self._test_budget:
                return _refused(_TESTS_SPENT.format(n=self._test_budget))
            self._tests += 1
        return None

    def annotate(self, tool_id: str, args: Mapping[str, Any], result: ToolResult) -> ToolResult:
        """``result`` as the model is shown it: with a note when rules 2 to 4 have one."""
        if result.error is not None:
            key = (tool_id, result.error.code)
            self._errors[key] += 1
            seen = self._errors[key]
            if seen < 2:
                return result
            message = result.error.message + _SAME_ERROR.format(n=seen, code=result.error.code)
            error = ToolError(code=result.error.code, message=message.strip())
            return result.model_copy(update={"error": error})
        notes: list[str] = []
        if tool_id == "runs.get":
            notes.extend(self._run_notes(result.output))
        notes.extend(self._churn_notes(tool_id, args, result.output))
        if not notes:
            return result
        output = dict(result.output or {})
        output[NOTE_FIELD] = " ".join(notes)
        return result.model_copy(update={"output": output})

    def _run_notes(self, output: Mapping[str, Any] | None) -> list[str]:
        run = (output or {}).get("run")
        if not isinstance(run, Mapping) or run.get("test") is not True:
            return []
        definition = run.get("definition")
        definition = definition if isinstance(definition, Mapping) else {}
        definition_id = str(definition.get("id") or "")
        kind = "workflow" if definition.get("kind") == "workflow" else "agent"
        status = run.get("status")
        started = run.get("started_at")
        started_at = started if isinstance(started, str) else ""
        if status == "succeeded":
            if self._fixing and started_at and started_at > self._failed_at:
                # A pass after the failure: what follows is building or fixing output the
                # test showed was wrong, not the failure loop. An older pass read again is not.
                self._fixing = False
                self._edits = 0
            # Only a pass that started after a failure ends its streak: re-reading an older
            # passing run between two failures must not hide the second one.
            for key in [k for k in self._failures if k[0] == definition_id]:
                kept = {
                    r: at
                    for r, at in self._failures[key].items()
                    if started_at and at and at > started_at
                }
                if kept:
                    self._failures[key] = kept
                else:
                    del self._failures[key]
            return []
        if status != "failed":
            return []
        self._fixing = True
        self._failed_at = max(self._failed_at, started_at)
        reason = run.get("status_reason")
        code = reason if isinstance(reason, str) and reason else "no reason"
        step = run.get("failed_step")
        step_name = step if isinstance(step, str) and step else "(none named)"
        notes: list[str] = []
        runs = self._failures.setdefault((definition_id, step_name, code), {})
        runs[str(run.get("id") or len(runs))] = started_at
        if len(runs) >= 2:
            notes.append(_SAME_FAILURE.format(step=step_name, n=len(runs), code=code, kind=kind))
        if _no_cause(reason):
            notes.append(_NO_CAUSE.format(code=code, kind=kind))
        return notes

    def _churn_notes(
        self, tool_id: str, args: Mapping[str, Any], output: Mapping[str, Any] | None
    ) -> list[str]:
        if tool_id in _ADDS:
            target, item = _ADDS[tool_id]
            key = (tool_id.split(".", 1)[0], str(args.get(target)), str(args.get(item)))
            if key not in self._churned and _refused_settings(output, str(args.get(item))):
                # A step the platform refused was never working: removing it to put a
                # replacement in its place is a fix, not churn (OpenAgenticFramework#733).
                return []
            self._added.add(key)
            if key in self._churned:
                return [_CHURN_READDED.format(what=_what(tool_id, args.get(item)))]
            return []
        if tool_id in _REMOVES:
            target, item = _REMOVES[tool_id]
            key = (tool_id.split(".", 1)[0], str(args.get(target)), str(args.get(item)))
            if key in self._added:
                self._added.discard(key)
                self._churned.add(key)
                return [_CHURN_REMOVED.format(what=_what(tool_id, args.get(item)))]
        return []


def _refused_settings(output: Mapping[str, Any] | None, node_id: str) -> bool:
    """Whether an added node's answer reports its settings refused (``settings_invalid``)."""
    workflow = (output or {}).get("workflow")
    problems = workflow.get("problems") if isinstance(workflow, Mapping) else None
    if not isinstance(problems, list):
        return False
    return any(
        isinstance(p, Mapping)
        and p.get("node_id") == node_id
        and p.get("reason") == "settings_invalid"
        for p in problems
    )


def _refused(message: str, code: str = BUDGET_CODE) -> ToolResult:
    return ToolResult(error=ToolError(code=code, message=message), untrusted=False)


def _no_cause(reason: object) -> bool:
    """No cause the model could act on: none, ``box_exited``, or a bare exit code."""
    if not isinstance(reason, str) or not reason:
        return True
    return reason == "box_exited" or (reason.startswith("exit_") and reason[5:].isdigit())


def _what(tool_id: str, item: object) -> str:
    return f"node {item}" if tool_id.startswith("workflows.") else f"tool {item}"
