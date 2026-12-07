# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""No silent model switch (ADR 0001 rule 6; M07 rule 5; repo rule 4).

The engine calls the pinned model. Only when that call fails, and only when the frozen definition
lists fallback models, does it call the next one — **as a call of its own**: a step of its own,
``run.llm_call.started`` and ``run.llm_call.completed`` naming the fallback model with
``fallback_of`` naming the pinned one, and its own entry in the engine's record of calls. A refusal
for the run's spend is never followed by a fallback: the next call would spend the same budget.
"""

from oaf_kernel.contracts.m06_agents import ModelChoice, ModelSettings

__all__ = ["attempts"]


def attempts(settings: ModelSettings) -> list[tuple[ModelChoice, str | None]]:
    """The models one model call may try, in order, each with the model it falls back from."""
    pinned = settings.model
    return [(pinned, None), *((choice, pinned.model_name) for choice in settings.fallback)]
