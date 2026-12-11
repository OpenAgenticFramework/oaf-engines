# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The wait between two polls for something a person does: the next message, or an approval.

A person answers in seconds while they are at the screen and in hours when they are not. A plain
doubling backoff serves the second case and hurts the first: after 15 s of reading, the next poll
is 8 to 16 s away, so a reply sent at once waits that long before the box reads it. So the wait
stays at most ``ACTIVE_POLL_S`` for the first ``ACTIVE_WINDOW_S`` of a wait, and doubles towards
the caller's longest only after that.
"""

from __future__ import annotations

__all__ = ["ACTIVE_POLL_S", "ACTIVE_WINDOW_S", "next_delay"]

#: The most a poll waits while a person is likely still at the screen.
ACTIVE_POLL_S = 1.0
#: How long, from the start of one wait, a person counts as still at the screen.
ACTIVE_WINDOW_S = 120.0


def next_delay(previous: float, waited: float, longest: float) -> float:
    """The wait after ``previous``, ``waited`` seconds into this wait. Never above ``longest``."""
    if waited < ACTIVE_WINDOW_S:
        return min(previous * 2, ACTIVE_POLL_S, longest)
    return min(max(previous, ACTIVE_POLL_S) * 2, longest)
