# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A reply sent while a person is at the screen is read within about a second."""

from oaf_engines.harness.backoff import ACTIVE_POLL_S, ACTIVE_WINDOW_S, next_delay
from oaf_engines.harness.inputs import FIRST_POLL_S as INPUT_FIRST
from oaf_engines.harness.inputs import LONGEST_POLL_S as INPUT_LONGEST
from oaf_engines.harness.ledger import FIRST_POLL_S as LEDGER_FIRST
from oaf_engines.harness.ledger import LONGEST_POLL_S as LEDGER_LONGEST


def _waits(first: float, longest: float, until: float) -> list[tuple[float, float]]:
    """(time into the wait, the next wait) for each poll of one wait, as the loops step it."""
    out, waited, delay = [], 0.0, first
    while waited < until:
        waited += delay
        delay = next_delay(delay, waited, longest)
        out.append((waited, delay))
    return out


def test_no_poll_waits_more_than_a_second_while_a_person_is_likely_there() -> None:
    for first, longest in ((INPUT_FIRST, INPUT_LONGEST), (LEDGER_FIRST, LEDGER_LONGEST)):
        steps = _waits(first, longest, ACTIVE_WINDOW_S - 1)
        assert max(d for w, d in steps if w < ACTIVE_WINDOW_S) <= ACTIVE_POLL_S


def test_a_long_wait_still_backs_off_to_the_longest() -> None:
    for first, longest in ((INPUT_FIRST, INPUT_LONGEST), (LEDGER_FIRST, LEDGER_LONGEST)):
        steps = _waits(first, longest, ACTIVE_WINDOW_S + 200)
        assert steps[-1][1] == longest


def test_zero_longest_stays_zero_as_the_tests_use_it() -> None:
    assert next_delay(0.0, 0.0, 0.0) == 0.0
    assert next_delay(0.0, ACTIVE_WINDOW_S + 1, 0.0) == 0.0
