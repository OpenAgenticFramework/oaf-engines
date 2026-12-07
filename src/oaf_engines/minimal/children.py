# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Agents used as tools (6.6; M07 *Depends on*): each call is an **awaited child run in M09**.

The frozen definition pins its child agents by version (``FrozenAgent.child_agents``). Each is
offered to the model as one tool taking a ``message``; a call starts the child through M09
(``startRun`` with ``parent_run_id`` and ``awaited=true``), waits until M09 says the child ended
(``getRun``), and hands the agent the child's own output — or ``engine.child_failed`` when the child
did not succeed, never a success it did not have.

**A child's answer carries its taint.** A child agent may have read outside content (a web page, a
file, a tool with hosts), so what it hands back can carry instructions planted there. The result is
untrusted when M09 says the child saw untrusted input (``Run.untrusted_input_seen``), and also when
that is not known: unknown is never read as clean. A failed child's error is tainted the same way.
The engine then reports ``run.input.marked_untrusted`` once per run, as for any outside content, and
M09 applies it at its one approval gate.

The idempotency key is the run, the word ``child`` and the call's index in the run, so a box that
asks again after a resume reaches the same child rather than starting a second one.
"""

from typing import Any

from oaf_kernel.contracts.m05_tools import ToolError, ToolResult
from oaf_kernel.contracts.m06_agents import AgentVersionRef
from oaf_kernel.contracts.m09_orchestrator import DefinitionRef, ParentLink, Run, StartRunRequest
from oaf_kernel.providers import ToolSpec

__all__ = ["CHILD_INPUT_SCHEMA", "child_request", "child_result", "child_tools"]

CHILD_INPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"message": {"type": "string", "description": "What to ask the agent."}},
    "required": ["message"],
}


def _wire(ref: AgentVersionRef) -> str:
    return f"agent_{ref.id}_v{ref.version}".replace(".", "_").replace("-", "_")[:64]


def child_tools(refs: tuple[AgentVersionRef, ...]) -> dict[str, AgentVersionRef]:
    """The pinned child agents by the wire name each is offered under."""
    return {_wire(ref): ref for ref in refs}


def child_spec(name: str, ref: AgentVersionRef) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=f"Ask agent {ref.id} (version {ref.version}) and wait for its answer.",
        parameters=CHILD_INPUT_SCHEMA,
    )


def child_request(
    run_id: str, ref: AgentVersionRef, arguments: dict[str, Any], index: int
) -> StartRunRequest:
    return StartRunRequest(
        definition=DefinitionRef(kind="agent", id=ref.id, version=ref.version),
        input=dict(arguments),
        parent=ParentLink(run_id=run_id, awaited=True),
        idempotency_key=f"{run_id}:child:{index}",
    )


def child_tainted(child: Run) -> bool:
    """Whether the child's answer is outside content: what M09 says, and ``True`` when unknown."""
    seen = getattr(child, "untrusted_input_seen", None)
    return seen is not False


def child_result(child: Run) -> ToolResult:
    tainted = child_tainted(child)
    if child.status == "succeeded":
        return ToolResult(output=dict(child.output or {}), untrusted=tainted)
    return ToolResult(
        error=ToolError(code="engine.child_failed", message=f"the child run {child.status}"),
        untrusted=tainted,
    )
