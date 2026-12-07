# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The minimal engine's step limit: ``max_steps``, counted per model call.

A **step is one model call** (M07 *The minimal engine*; phase 3 Task 5), whatever the call is for:
a turn of the tool loop, the structured answer and its repair turn, and — from P3-5a — a fallback
call. So the budget is asked **before** every call to the provider, and a call it refuses is never
made: the run ends ``limit_reached(max_steps)`` and no further request reaches the provider (Review
Focus 2).

Spend and time limits are not here: ``max_spend`` is the broker's refusal
(``broker.max_spend_reached``, oaf-runner#73), which the engines map to
``limit_reached(max_spend)``, and ``max_run_time`` is M09's (P3-5b).
"""

from dataclasses import dataclass

from oaf_kernel.contracts.m07_engines import EngineRunSpec

__all__ = ["DEFAULT_MAX_STEPS", "StepBudget"]

#: ``max_steps`` when neither the run nor the agent sets one (S10-4; M07 *slice 2*).
DEFAULT_MAX_STEPS = 20


@dataclass
class StepBudget:
    """How many model calls the run may still make.

    ``used`` is what ``max_steps`` is measured against: the run's calls, or for a long-lived run
    the current input's (oaf-runner#94, M07 rule 2), restarted by :meth:`restart` when the run
    takes a new input. ``total`` is the run's calls whatever the input, which numbers each
    ``run.llm_call.started``.
    """

    max_steps: int
    used: int = 0
    total: int = 0

    @classmethod
    def for_run(cls, spec: EngineRunSpec) -> "StepBudget":
        """The run's limit if M09 set one, else the agent's, else ``DEFAULT_MAX_STEPS``."""
        limit = spec.limits.max_steps or spec.definition.limits.max_steps or DEFAULT_MAX_STEPS
        return cls(max_steps=limit)

    @property
    def left(self) -> int:
        return max(self.max_steps - self.used, 0)

    def allows(self, calls: int = 1) -> bool:
        """Whether ``calls`` more model calls fit. Asked before the call, never after it."""
        return self.left >= calls

    def take(self, calls: int = 1) -> None:
        """Count ``calls`` model calls that were made."""
        self.used += calls
        self.total += calls

    def restart(self) -> None:
        """A long-lived run took a new input: its own budget (oaf-runner#94). The run's total
        stays."""
        self.used = 0
