# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The M07 conformance suite against ``MinimalEngine``, and the names it cannot answer yet.

**Why a test is deselected here.** ``M07EngineSuite`` holds all twenty-eight of M07 section 7's
names since oaf-kernel#178. P3-5 (oaf-engines#1) builds the harness, the tool loop through M09's
ledger, the approval wait, untrusted marking and the step limit, and those names run here. The rest
belong to the tickets that build their capability, each named below with its owner, the same way
oaf-api#457 deferred its phase 3 names: memory, knowledge, child agents, fallback and long-lived
input were P3-5a (oaf-engines#2), which built them: the minimal engine now defers none. The
broker's spend refusal (oaf-runner#73) runs: both engines map
``broker.max_spend_reached`` to ``limit_reached(max_spend)`` (oaf-engines#26). Engine A's
tickets (P3-6, P3-6a) own none of these: engine A runs the suite in its own file.

**Why deselected rather than skipped or overridden.** The kernel's suite-audit plugin turns any
skip inside a contract suite into a failure, which is the right rule and should not be worked
around. An override would report a *pass* for a test that did not run, which is worse than either.
A deselection is counted in the line pytest prints (``… deselected``), so the number quoted in a
pull request carries the fact rather than hiding it; ``PHASE_3_DEFERRED_COUNT`` pins that number,
and a name here that stops matching a real test of the suite fails
``test_each_deferred_name_is_a_real_test_of_the_suite`` rather than quietly deselecting nothing.
"""

from dataclasses import dataclass

import pytest


@dataclass(frozen=True)
class Deferred:
    """A suite name this engine does not answer yet: who builds it, and why it cannot pass now."""

    owner: str
    reason: str


#: Empty since P3-5a (oaf-engines#2): memory, knowledge, child agents, fallback and long-lived input
#: are built, and every name the minimal engine deferred runs.
PHASE_3_DEFERRED: dict[str, Deferred] = {}

#: The exact number of suite names deselected here. A change to the map changes this on purpose.
PHASE_3_DEFERRED_COUNT = 0

_ONE_SHOT = "engine A, one-shot in phase 3 (M07 *Engine A*)"
_SIX_A = "P3-6a (oaf-engines#4)"
_NO_FALLBACK = "engine A, pinned to one model (ruling in oaf-engines#3)"

#: Engine A's (P3-6, oaf-engines#3) deselected names. The same ten capabilities, for its own
#: reasons: the CLI session is one-shot and pinned to one model, and memory, knowledge and child
#: agents are the minimal engine's in phase 3.
ENGINE_A_DEFERRED: dict[str, Deferred] = {
    "test_events_inputs_and_ledger_calls_carry_the_claim_fencing": Deferred(
        _ONE_SHOT,
        "asserts a non-empty read of the input queue; engine A reads none. The events and ledger "
        "halves hold (every model and tool call of the suite runs under the spec's fencing).",
    ),
    "test_inputs_handled_one_at_a_time_in_seq_order": Deferred(
        _ONE_SHOT, "long-lived input: engine A runs one CLI session per run."
    ),
    "test_input_accepted_emitted_before_work": Deferred(
        _ONE_SHOT, "long-lived input: engine A runs one CLI session per run."
    ),
    "test_resume_continues_from_snapshot_and_memory": Deferred(
        _SIX_A, "whether the CLI can continue from a saved workspace is P3-6a's measurement."
    ),
    "test_no_fallback_unless_definition_allows": Deferred(
        _NO_FALLBACK,
        "its control needs a fallback call; the CLI session makes none. The half that holds: with "
        "no fallback the run fails engine.llm_error having called only the pinned model.",
    ),
    "test_fallback_is_a_separate_recorded_call": Deferred(
        _NO_FALLBACK, "engine A makes no fallback call."
    ),
    "test_memory_stores_tool_calls_and_results": Deferred(
        _ONE_SHOT, "memory through the binding is the minimal engine's (P3-5a)."
    ),
    "test_text_only_search_is_reported_to_run_view": Deferred(
        _ONE_SHOT, "search_knowledge is left out of the toolset (factory-first path)."
    ),
    "test_child_agent_is_awaited_child_run": Deferred(
        _ONE_SHOT, "agents used as tools are the minimal engine's (P3-5a)."
    ),
    "test_resumable_engine_sends_llm_call_started_before_every_model_call": Deferred(
        _NO_FALLBACK,
        "its plan needs a fallback call; the CLI session makes none. The half that holds: the gate "
        "sends run.llm_call.started before every model call the CLI makes "
        "(tests/engine_a/test_llm_call_started.py).",
    ),
}

ENGINE_A_DEFERRED_COUNT = 10

#: The opencode engine's (oaf-engines#21) deselected names: **the same ten**, and the same
#: reasons. They are properties of a coding-CLI run — one non-interactive session per run, pinned
#: to one model — and not of either CLI, so a difference between the two maps would be a difference
#: between the engines, which ``test_the_two_coding_engines_defer_the_same_names_for_the_same``
#: ``_reasons`` refuses silently.
OPENCODE_DEFERRED: dict[str, Deferred] = {
    name: Deferred(
        owner=deferred.owner.replace("engine A", "the opencode engine").replace(
            "oaf-engines#3", "oaf-engines#21"
        ),
        reason=deferred.reason.replace("engine A", "this engine"),
    )
    for name, deferred in ENGINE_A_DEFERRED.items()
}

OPENCODE_DEFERRED_COUNT = 10

_DEFERRED_BY_CLASS = {
    "TestM07EngineOnMinimal": PHASE_3_DEFERRED,
    "TestM07EngineOnEngineA": ENGINE_A_DEFERRED,
    "TestM07EngineOnOpencode": OPENCODE_DEFERRED,
}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Deselect, for this directory only, the suite names a later ticket builds."""
    kept: list[pytest.Item] = []
    dropped: list[pytest.Item] = []
    for item in items:
        name = getattr(item, "originalname", item.name)
        here = str(item.path.parent).endswith("tests/conformance")
        deferred = _DEFERRED_BY_CLASS.get(item.cls.__name__) if item.cls is not None else None
        (dropped if here and deferred is not None and name in deferred else kept).append(item)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = kept
