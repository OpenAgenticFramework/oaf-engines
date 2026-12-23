# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The assistant's per-turn guard (OpenAgenticFramework#637).

Beta tester, 2026-11-28: a workflow step failed with a bare ``box_exited`` and the assistant kept
adding and removing nodes and testing again without end. These tests hold the budget (at most 8
draft edits and 3 test-run requests per turn, a call past either never made), the notes on a
repeated failure, a failure with no cause and add-then-remove churn, and that the engine applies
the guard to an assistant run, per input.
"""

import json
from datetime import UTC, datetime
from typing import Any

import pytest
from oaf_kernel.contracts.m05_tools import ToolCall, ToolDescriptor, ToolError, ToolResult
from oaf_kernel.contracts.m06_agents import AgentLimits, PinnedAgentTool
from oaf_kernel.contracts.m07_engines import EngineRunSpec, MemoryBinding
from oaf_kernel.contracts.m09_orchestrator import (
    LedgerDecision,
    OperationIntent,
    OperationOutcome,
    ToolPin,
)
from oaf_kernel.contracts.m15_assistant import TURN_DRAFT_EDIT_BUDGET, TURN_TEST_RUN_BUDGET
from oaf_kernel.fakes.m07_engines import FakeInputSource
from oaf_kernel.providers import Message, ToolCallPart, ToolResultPart
from oaf_kernel.providers.types import ChatResponse

from oaf_engines.minimal import MinimalEngine
from oaf_engines.minimal.tools import ASSISTANT_PACKAGE, wire_name
from oaf_engines.minimal.turn_guard import APPROVAL_FIRST_CODE, BUDGET_CODE, NOTE_FIELD, TurnGuard
from tests.fixtures import frozen_agent, run_spec
from tests.minimal.conftest import ProviderFactory, RecordingSink, answer
from tests.minimal.services import Services

pytestmark = pytest.mark.anyio

WF = "wf_01JD0000000000000000000001"
OK = ToolResult(output={"changed": True}, untrusted=False)


def _failed_run(
    run_id: str, reason: str | None, step: str | None = "n_artifact", started: str | None = None
) -> ToolResult:
    run = {
        "id": run_id,
        "started_at": started,
        "test": True,
        "status": "failed",
        "status_reason": reason,
        "failed_step": step,
        "definition": {"kind": "workflow", "id": WF},
    }
    return ToolResult(output={"run": run}, untrusted=True)


# ------------------------------------------------------------------ the guard alone


def test_building_before_any_test_is_not_budgeted() -> None:
    """The recorded sample builds make up to 9 edits in their one turn: never refused."""
    guard = TurnGuard()
    for n in range(3 * TURN_DRAFT_EDIT_BUDGET):
        assert guard.admit("workflows.add_node", {"node_id": f"n{n}"}) is None


def test_reading_a_failed_test_run_starts_the_edit_budget() -> None:
    guard = TurnGuard(edit_budget=1)
    guard.annotate("runs.get", {}, _failed_run("run_1", "step.timeout"))
    assert guard.admit("workflows.set_mapping", {}) is None
    assert guard.admit("workflows.set_mapping", {}) is not None


def _passed_run(run_id: str, started: str | None = None) -> ToolResult:
    run = {
        "id": run_id,
        "started_at": started,
        "test": True,
        "status": "succeeded",
        "definition": {"kind": "workflow", "id": WF},
    }
    return ToolResult(output={"run": run}, untrusted=True)


def test_building_after_a_passing_test_is_not_budgeted() -> None:
    """Measured: an agent's test passed, then the nine edits that built its workflow were counted
    from that test request and the last one was refused, and the model stopped to ask how to go
    on. A test request, or a test that passed, does not make the turn a fixing one."""
    guard = TurnGuard()
    assert guard.admit("agents.request_test_run", {"agent_id": "agt_x"}) is None
    guard.annotate("runs.get", {}, _passed_run("run_1", "2026-11-28T10:01:00Z"))
    for n in range(3 * TURN_DRAFT_EDIT_BUDGET):
        assert guard.admit("workflows.add_node", {"node_id": f"n{n}"}) is None


def test_a_pass_after_a_failure_ends_the_fixing_budget() -> None:
    """A test that passed with output that is still wrong may be fixed: the edit count starts
    again, and only a new failure starts it counting."""
    guard = TurnGuard(edit_budget=1)
    guard.annotate(
        "runs.get", {}, _failed_run("run_1", "step.timeout", started="2026-11-28T10:01Z")
    )
    assert guard.admit("agents.update_draft", {}) is None
    assert guard.admit("agents.update_draft", {}) is not None
    guard.annotate("runs.get", {}, _passed_run("run_2", "2026-11-28T10:02Z"))
    assert guard.admit("agents.update_draft", {}) is None
    assert guard.admit("agents.update_draft", {}) is None
    guard.annotate(
        "runs.get", {}, _failed_run("run_3", "step.timeout", started="2026-11-28T10:03Z")
    )
    assert guard.admit("agents.update_draft", {}) is None
    assert guard.admit("agents.update_draft", {}) is not None


def test_re_reading_an_older_pass_keeps_the_fixing_budget() -> None:
    guard = TurnGuard(edit_budget=1)
    guard.annotate(
        "runs.get", {}, _failed_run("run_2", "step.timeout", started="2026-11-28T10:02Z")
    )
    guard.annotate("runs.get", {}, _passed_run("run_1", "2026-11-28T10:01Z"))
    guard.annotate("runs.get", {}, _passed_run("run_0", None))
    assert guard.admit("agents.update_draft", {}) is None
    assert guard.admit("agents.update_draft", {}) is not None


def test_the_ninth_edit_and_the_fourth_test_request_are_refused() -> None:
    guard = TurnGuard()
    assert guard.admit("workflows.request_test_run", {"workflow_id": WF}) is None
    guard.annotate("runs.get", {}, _failed_run("run_1", "step.timeout"))
    for n in range(TURN_DRAFT_EDIT_BUDGET):
        assert guard.admit("workflows.add_node", {"node_id": f"n{n}"}) is None
    refused = guard.admit("workflows.set_mapping", {})
    assert refused is not None and refused.error is not None
    assert refused.error.code == BUDGET_CODE
    message = refused.error.message
    assert "what is still wrong" in message and "ask whether to go on" in message
    assert "how they want to go on" not in message
    for _ in range(TURN_TEST_RUN_BUDGET - 1):
        assert guard.admit("workflows.request_test_run", {"workflow_id": WF}) is None
    asked = guard.admit("agents.request_test_run", {"agent_id": "agt_x"})
    assert asked is not None and asked.error is not None and asked.error.code == BUDGET_CODE
    # Carrying out an approved test is that same test, never counted or refused.
    assert guard.admit("workflows.request_test_run", {"workflow_id": WF, "action_id": "p"}) is None
    # Reads and other tools are never budgeted.
    assert guard.admit("workflows.get", {"workflow_id": WF}) is None
    assert guard.admit("runs.get", {"run_id": "run_1"}) is None


def test_a_new_turn_has_a_new_budget() -> None:
    guard = TurnGuard(edit_budget=1, test_budget=1)
    assert guard.admit("workflows.request_test_run", {}) is None
    assert guard.admit("workflows.request_test_run", {}) is not None
    guard.annotate("runs.get", {}, _failed_run("run_1", "step.timeout"))
    assert guard.admit("agents.update_draft", {}) is None
    assert guard.admit("agents.update_draft", {}) is not None
    guard.restart()
    # A new turn is building again until it reads a failed test.
    assert guard.admit("agents.update_draft", {}) is None
    assert guard.admit("agents.update_draft", {}) is None
    assert guard.admit("workflows.request_test_run", {}) is None
    assert guard.admit("agents.update_draft", {}) is None
    guard.annotate("runs.get", {}, _failed_run("run_2", "step.timeout"))
    assert guard.admit("agents.update_draft", {}) is None
    assert guard.admit("agents.update_draft", {}) is not None


def test_the_same_failed_step_and_code_twice_gets_a_stop_note() -> None:
    guard = TurnGuard()
    first = guard.annotate("runs.get", {}, _failed_run("run_1", "step.timeout"))
    assert first.output is not None and NOTE_FIELD not in first.output
    # Reading the same run again is not a second failure.
    again = guard.annotate("runs.get", {}, _failed_run("run_1", "step.timeout"))
    assert again.output is not None and NOTE_FIELD not in again.output
    second = guard.annotate("runs.get", {}, _failed_run("run_2", "step.timeout"))
    assert second.output is not None
    note = second.output[NOTE_FIELD]
    assert "n_artifact" in note and "2 test runs in a row" in note and "step.timeout" in note
    # The run itself is passed on untouched.
    assert second.output["run"]["id"] == "run_2"
    # Across turns too: consecutive test runs are often one per turn.
    guard.restart()
    third = guard.annotate("runs.get", {}, _failed_run("run_3", "step.timeout"))
    assert third.output is not None and "3 test runs in a row" in third.output[NOTE_FIELD]


def test_a_passing_test_run_starts_the_count_again() -> None:
    guard = TurnGuard()
    guard.annotate("runs.get", {}, _failed_run("run_1", "step.timeout"))
    passed = ToolResult(
        output={
            "run": {
                "id": "run_2",
                "test": True,
                "status": "succeeded",
                "definition": {"kind": "workflow", "id": WF},
            }
        },
        untrusted=True,
    )
    guard.annotate("runs.get", {}, passed)
    after = guard.annotate("runs.get", {}, _failed_run("run_3", "step.timeout"))
    assert after.output is not None and NOTE_FIELD not in after.output


@pytest.mark.parametrize("reason", ["box_exited", "exit_70", None])
def test_a_failure_with_no_cause_says_read_the_events_once_and_stop(reason: str | None) -> None:
    noted = TurnGuard().annotate("runs.get", {}, _failed_run("run_1", reason))
    assert noted.output is not None
    note = noted.output[NOTE_FIELD]
    assert "recorded no cause" in note and "runs.events" in note and "stop" in note


def test_a_failure_with_a_cause_has_no_unknown_cause_note() -> None:
    noted = TurnGuard().annotate("runs.get", {}, _failed_run("run_1", "expression.field_missing"))
    assert noted.output is not None and NOTE_FIELD not in noted.output


def test_a_run_that_is_not_a_test_is_not_counted() -> None:
    guard = TurnGuard()
    live = _failed_run("run_1", "box_exited")
    assert live.output is not None
    live = live.model_copy(update={"output": {"run": {**live.output["run"], "test": False}}})
    assert guard.annotate("runs.get", {}, live).output == live.output


def test_the_same_tool_error_twice_in_a_turn_says_stop() -> None:
    guard = TurnGuard()
    failed = ToolResult(
        error=ToolError(code="workflow.graph_invalid", message="the platform refused the request"),
        untrusted=False,
    )
    once = guard.annotate("workflows.connect_nodes", {}, failed)
    assert once.error is not None and once.error.message == "the platform refused the request"
    twice = guard.annotate("workflows.connect_nodes", {}, failed)
    assert twice.error is not None and twice.error.code == "workflow.graph_invalid"
    assert twice.error.message.startswith("the platform refused the request")
    assert "failed 2 times in this turn" in twice.error.message
    guard.restart()
    fresh = guard.annotate("workflows.connect_nodes", {}, failed)
    assert fresh.error is not None and "times" not in fresh.error.message


def test_removing_a_node_added_this_turn_and_adding_it_back_are_noted() -> None:
    guard = TurnGuard()
    node = {"workflow_id": WF, "node_id": "n_artifact"}
    added = guard.annotate("workflows.add_node", node, OK)
    assert added.output is not None and NOTE_FIELD not in added.output
    removed = guard.annotate("workflows.remove_node", node, OK)
    assert removed.output is not None and "Do not add it back" in removed.output[NOTE_FIELD]
    back = guard.annotate("workflows.add_node", node, OK)
    assert back.output is not None and "added it again" in back.output[NOTE_FIELD]
    # A node that was there before the turn is removed without a note.
    other = guard.annotate("workflows.remove_node", {"workflow_id": WF, "node_id": "n_old"}, OK)
    assert other.output is not None and NOTE_FIELD not in other.output


def test_replacing_a_node_the_platform_refused_is_not_churn() -> None:
    """OpenAgenticFramework#733, read on the beta tester: the assistant added an inline agent step,
    the platform answered with ``settings_invalid`` for it, and the assistant removed it to build
    a separate agent. The removal was told not to add the step back this turn, so the turn ended
    with the workflow half built. A step the platform refused was never working: removing it and
    adding a replacement under the same name is a fix, not churn."""
    guard = TurnGuard()
    node = {"workflow_id": WF, "node_id": "classify"}
    refused = ToolResult(
        output={
            "changed": True,
            "workflow": {
                "problems": [
                    {
                        "code": "workflow.graph_invalid",
                        "node_id": "classify",
                        "reason": "settings_invalid",
                        "params": {"errors": ["quick_agent: required property model is missing"]},
                    },
                    {
                        "code": "workflow.graph_invalid",
                        "node_id": "classify",
                        "reason": "node_unreachable",
                    },
                ]
            },
        },
        untrusted=False,
    )
    guard.annotate("workflows.add_node", node, refused)
    removed = guard.annotate("workflows.remove_node", node, OK)
    assert removed.output == {"changed": True}
    again = guard.annotate("workflows.add_node", node, OK)
    assert again.output == {"changed": True}
    # The replacement is a step that was accepted: removing it again is churn as before.
    removed_again = guard.annotate("workflows.remove_node", node, OK)
    assert removed_again.output is not None
    assert removed_again.output[NOTE_FIELD] == (
        "you added node classify earlier in this turn and have now removed it again. Do not add "
        "it back in this turn: stop, tell the person what you are trying to fix, and ask whether "
        "to go on."
    )


def test_adding_back_a_churned_node_is_noted_even_when_refused() -> None:
    """The exemption is for replacing a refused step, not a way round the churn rule: a node added,
    removed and added back is noted however the platform answers the add."""
    guard = TurnGuard()
    node = {"workflow_id": WF, "node_id": "classify"}
    guard.annotate("workflows.add_node", node, OK)
    guard.annotate("workflows.remove_node", node, OK)
    refused = ToolResult(
        output={
            "changed": True,
            "workflow": {"problems": [{"node_id": "classify", "reason": "settings_invalid"}]},
        },
        untrusted=False,
    )
    back = guard.annotate("workflows.add_node", node, refused)
    assert back.output is not None and "added it again" in back.output[NOTE_FIELD]


def test_an_agent_tool_added_and_removed_in_one_turn_is_noted() -> None:
    guard = TurnGuard()
    tool = {"agent_id": "agt_x", "tool_id": "web.fetch"}
    guard.annotate("agents.add_tool", tool, OK)
    removed = guard.annotate("agents.remove_tool", tool, OK)
    assert removed.output is not None and "tool web.fetch" in removed.output[NOTE_FIELD]
    # Next turn the removal of an earlier turn's addition is a plain edit.
    guard.annotate("agents.add_tool", tool, OK)
    guard.restart()
    later = guard.annotate("agents.remove_tool", tool, OK)
    assert later.output is not None and NOTE_FIELD not in later.output


# ------------------------------------------------------------------ an approval is used first

CARD = "pact_01JD000000000000000000000A"
PUBLISH = "workflows.request_publish"


@pytest.mark.parametrize(
    "tool_id", ["workflows.set_mapping", "agents.update_draft", PUBLISH, "agents.request_test_run"]
)
def test_an_edit_or_a_new_card_waits_until_the_approval_is_used(tool_id: str) -> None:
    """OpenAgenticFramework#29: the edit between the approval and its use is what made the
    approved card match nothing and a new one appear."""
    guard = TurnGuard()
    guard.restart(CARD)
    refused = guard.admit(tool_id, {"workflow_id": WF})
    assert refused is not None and refused.error is not None
    assert refused.error.code == APPROVAL_FIRST_CODE
    assert CARD in refused.error.message
    assert guard.admit("runs.get", {"run_id": "run_1"}) is None
    assert guard.admit("workflows.lock", {"workflow_id": WF}) is None
    assert guard.admit(PUBLISH, {"workflow_id": WF, "action_id": CARD}) is None
    assert guard.admit(tool_id, {"workflow_id": WF}) is None


def test_another_action_id_does_not_use_the_approval() -> None:
    guard = TurnGuard()
    guard.restart(CARD)
    assert guard.admit(PUBLISH, {"workflow_id": WF, "action_id": "pact_other"}) is None
    assert guard.admit("workflows.add_node", {"workflow_id": WF}) is not None


def test_a_refused_edit_spends_no_budget() -> None:
    guard = TurnGuard(test_budget=1)
    guard.restart(CARD)
    assert guard.admit(TEST, {"workflow_id": WF}) is not None
    assert guard.admit(PUBLISH, {"workflow_id": WF, "action_id": CARD}) is None
    assert guard.admit(TEST, {"workflow_id": WF}) is None


def test_the_persons_next_message_opens_edits_again() -> None:
    guard = TurnGuard()
    guard.restart(CARD)
    guard.restart()
    assert guard.admit("workflows.add_node", {"workflow_id": WF}) is None


def test_an_approval_already_used_in_its_own_turn_is_not_owed_again() -> None:
    """A card approved the moment it was asked for is used at once; its input comes after."""
    guard = TurnGuard()
    guard.admit(PUBLISH, {"workflow_id": WF, "action_id": CARD})
    guard.restart(CARD)
    assert guard.admit("workflows.add_node", {"workflow_id": WF}) is None


# ------------------------------------------------------------------ in the engine

VERSION = "1.0.0"
IDENTITY = "sha256:" + "d4" * 32
CONVERSATION = "asc_01JD00000000000000000000AB"
ADD = "workflows.add_node"
TEST = "workflows.request_test_run"
READ = "runs.get"
NOW = datetime(2026, 11, 28, tzinfo=UTC)


def _descriptor(tool_id: str, effect: str = "write_act") -> ToolDescriptor:
    return ToolDescriptor(
        tool_id=tool_id,
        name=tool_id,
        schema_version=1,
        input_schema={"type": "object"},
        output_schema={"type": "object"},
        effect=effect,  # type: ignore[arg-type]
        source="extension",
        package=ASSISTANT_PACKAGE,
        package_version=VERSION,
        identity_digest=IDENTITY,
    )


DESCRIPTORS = (_descriptor(ADD), _descriptor(TEST), _descriptor(READ, "read"))


def _pin(tool_id: str) -> ToolPin:
    return ToolPin(
        package=ASSISTANT_PACKAGE,
        package_version=VERSION,
        tool_id=tool_id,
        schema_version=1,
        identity_digest=IDENTITY,
    )


def _spec() -> EngineRunSpec:
    definition = frozen_agent(
        tools=tuple(PinnedAgentTool(pin=_pin(d.tool_id)) for d in DESCRIPTORS),
        limits=AgentLimits(max_steps=60, max_run_time_s=600),
    )
    definition = definition.model_copy(update={"long_lived": True})
    return run_spec(definition=definition, fencing=2).model_copy(
        update={
            "memory_binding": MemoryBinding(
                kind="assistant_conversation", conversation_id=CONVERSATION
            )
        }
    )


class Ledger:
    """M9's ledger answering ``proceed`` to every new call."""

    def __init__(self) -> None:
        self.begun: list[str] = []

    async def list_run_operations(self, cursor: str | None = None) -> dict[str, Any]:
        return {"items": [], "next_cursor": None}

    async def begin_operation(self, intent: OperationIntent) -> LedgerDecision:
        key = f"{intent.run_id}:{intent.step_id}:{intent.item_index}"
        self.begun.append(key)
        return LedgerDecision(key=key, action="proceed", entry=None, pending_action_id=None)

    async def complete_operation(self, key: str, fencing: int, outcome: OperationOutcome) -> None:
        return None

    async def get_operation(self, key: str) -> dict[str, Any] | None:
        return None

    async def wait_for_answer(self, action_id: str) -> None:
        raise AssertionError("nothing here waits on a person")


class Executor:
    def __init__(self) -> None:
        self.calls: list[ToolCall] = []

    async def execute(self, call: ToolCall) -> ToolResult:
        self.calls.append(call)
        if call.tool_id == READ:
            return _failed_run(f"run_{len(self.calls)}", "step.timeout")
        return OK


class Model:
    """Asks for a test run, reads it failed, then adds nodes until a call is refused with the
    budget code, then answers; once per input."""

    def __init__(self) -> None:
        self.n = 0
        self.refusals: list[dict[str, Any]] = []

    async def chat(self, req: Any) -> ChatResponse:
        last: Message = list(req.messages)[-1]
        if last.role == "tool":
            for part in last.parts:
                if isinstance(part, ToolResultPart) and BUDGET_CODE in part.content:
                    self.refusals.append(json.loads(part.content))
                    return answer("I made the changes I could; how should I go on?")
        self.n += 1
        called = [p.name for m in req.messages for p in m.parts if isinstance(p, ToolCallPart)]
        if last.role != "tool":
            name, arguments = TEST, {"workflow_id": WF}
        elif called[-1] == wire_name(TEST):
            name, arguments = READ, {"run_id": "run_1"}
        else:
            name, arguments = ADD, {"workflow_id": WF, "node_id": f"n{self.n}", "kind": "x"}
        return ChatResponse(
            answered_model="fixture-engine-chat",
            message=Message(
                role="assistant",
                parts=[
                    ToolCallPart(
                        id=f"call_{self.n}",
                        name=wire_name(name),
                        arguments=arguments,
                    )
                ],
            ),
            stop_reason="tool_call",
            input_tokens=9,
            output_tokens=3,
        )


async def test_an_assistant_turn_makes_at_most_eight_edits_and_each_input_gets_its_own() -> None:
    """The done-when: past the budget the call is never made (no ledger entry, no tool call), the
    model is told with the code and ends the turn; the next input starts a new budget."""
    model, executor, ledger = Model(), Executor(), Ledger()
    built = MinimalEngine(
        descriptor=MinimalEngine.default_descriptor(),
        provider_factory=ProviderFactory(providers=[model]),  # type: ignore[list-item]
        protocol_for=lambda spec: "openai_chat",
        tool_runner_factory=lambda spec: executor,
        tool_descriptors=(),
        ledger_factory=lambda spec: ledger,
        assistant_runner_factory=lambda spec, emit: (executor, DESCRIPTORS),
    )
    built._build_services = lambda spec: Services()  # type: ignore[method-assign]
    spec = _spec()
    sink = RecordingSink(spec)
    inputs = FakeInputSource(spec.fencing, [{"message": "fix it"}, {"message": "try again"}])

    await built.start(spec, sink, inputs)

    # Per input: one test request, its failed run read, then the budget's edits; the edit past
    # it never made.
    adds = [c for c in executor.calls if c.tool_id == ADD]
    assert len(adds) == 2 * TURN_DRAFT_EDIT_BUDGET
    assert len(executor.calls) == 2 * (TURN_DRAFT_EDIT_BUDGET + 2)
    assert len(ledger.begun) == 2 * (TURN_DRAFT_EDIT_BUDGET + 1)
    assert len(model.refusals) == 2
    assert all(r["error"]["code"] == BUDGET_CODE for r in model.refusals)
    refused_lines = [
        e
        for e in sink.events
        if e.type == "run.tool_call.completed"
        and (e.payload.get("error") or {}).get("code") == BUDGET_CODE
    ]
    assert len(refused_lines) == 2
    assert "run.engine.failed" not in sink.types


def test_re_reading_an_older_passing_run_keeps_the_failure_streak() -> None:
    """A pass clears only failures that started before it."""
    guard = TurnGuard()
    guard.annotate(
        "runs.get", {}, _failed_run("run_2", "step.timeout", started="2026-11-28T10:02:00Z")
    )
    older_pass = ToolResult(
        output={
            "run": {
                "id": "run_1",
                "test": True,
                "status": "succeeded",
                "started_at": "2026-11-28T10:01:00Z",
                "definition": {"kind": "workflow", "id": WF},
            }
        },
        untrusted=True,
    )
    guard.annotate("runs.get", {}, older_pass)
    second = guard.annotate(
        "runs.get", {}, _failed_run("run_3", "step.timeout", started="2026-11-28T10:03:00Z")
    )
    assert second.output is not None and "2 test runs in a row" in second.output[NOTE_FIELD]


class EditsFirst:
    """Given an approval, edits the draft before using it, as the measured models did; told no, it
    uses the approval and then edits."""

    def __init__(self) -> None:
        self.script = [
            (ADD, {"workflow_id": WF, "node_id": "n1", "kind": "x"}),
            (TEST, {"workflow_id": WF, "action_id": CARD}),
            (ADD, {"workflow_id": WF, "node_id": "n1", "kind": "x"}),
        ]
        self.shown: list[str] = []

    async def chat(self, req: Any) -> ChatResponse:
        last: Message = list(req.messages)[-1]
        self.shown += [p.content for p in last.parts if isinstance(p, ToolResultPart)]
        if not self.script:
            return answer("done")
        name, arguments = self.script.pop(0)
        return ChatResponse(
            answered_model="fixture-engine-chat",
            message=Message(
                role="assistant",
                parts=[
                    ToolCallPart(
                        id=f"call_{len(self.script)}", name=wire_name(name), arguments=arguments
                    )
                ],
            ),
            stop_reason="tool_call",
            input_tokens=9,
            output_tokens=3,
        )


async def test_an_edit_before_the_approved_call_never_reaches_the_platform() -> None:
    model, executor, ledger = EditsFirst(), Executor(), Ledger()
    built = MinimalEngine(
        descriptor=MinimalEngine.default_descriptor(),
        provider_factory=ProviderFactory(providers=[model]),  # type: ignore[list-item]
        protocol_for=lambda spec: "openai_chat",
        tool_runner_factory=lambda spec: executor,
        tool_descriptors=(),
        ledger_factory=lambda spec: ledger,
        assistant_runner_factory=lambda spec, emit: (executor, DESCRIPTORS),
    )
    built._build_services = lambda spec: Services()  # type: ignore[method-assign]
    spec = _spec()
    inputs = FakeInputSource(spec.fencing, [{"approved_action_id": CARD}])

    await built.start(spec, RecordingSink(spec), inputs)

    assert [c.tool_id for c in executor.calls] == [TEST, ADD]
    assert len(ledger.begun) == 2
    assert APPROVAL_FIRST_CODE in model.shown[0]
