# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The engine's M09 client for its write/act calls: ``RunLedger``, and ``BoxLedger`` over the box.

M07 rule 4: a write/act tool call is ``beginOperation`` before the call and ``completeOperation``
after, and M09's answer decides what happens. When approval is required M09 answers
``await_approval`` and has **already** created the ``tool_approval`` pending action; the engine
creates none and waits, reading the action with ``getPendingAction`` until a person answered it,
then asks ``beginOperation`` again with the same step and item.

So the protocol below has exactly the three calls that flow needs and nothing else. In particular
it has **no** ``createPendingAction``: the minimal engine never decides an approval (repo rule 3,
C44), and the cheapest way to keep that true is that it holds no client that could create one.

``BoxLedger`` is the production side, over oaf-box's ``BoxClient`` (the run token on every call,
the claim's fencing on every ledger call, and a stop answer remembered so nothing more is sent). The
conformance suite hands the engine the kernel's ``FakeBox`` instead, which has the same three
methods over a real ``FakeOrchestrator``.
"""

import asyncio
import time
from collections.abc import Callable
from typing import Any, Protocol

from oaf_box.agent.client import BoxClient, new_http_client
from oaf_box.agent.errors import BoxStop, Refused, StaleFencing, TokenExpired, Unreachable
from oaf_box.agent.tokens import BoxTokens
from oaf_kernel.contracts.m07_engines import EngineRunSpec
from oaf_kernel.contracts.m09_orchestrator import (
    LedgerDecision,
    OperationIntent,
    OperationOutcome,
)
from oaf_kernel.errors import ApiError

from oaf_engines.harness.backoff import ACTIVE_POLL_S, next_delay

__all__ = [
    "FIRST_POLL_S",
    "LEDGER_ATTEMPTS",
    "LEDGER_UNREACHABLE",
    "LONGEST_POLL_S",
    "BoxLedger",
    "LedgerFactory",
    "RunLedger",
    "box_ledger",
]

#: How long the first ``getPendingAction`` poll waits, and the most any poll waits. A person
#: answers in seconds or in hours; the backoff keeps the first case quick and the second cheap.
FIRST_POLL_S = 0.5
LONGEST_POLL_S = 15.0

#: How many times a ledger call that got no usable answer is sent before the box gives up. Both
#: calls are safe to repeat: ``beginOperation`` answers the same key for the same intent, and a
#: ``completeOperation`` that did land is answered ``run_operation.already_completed``.
LEDGER_ATTEMPTS = 4

#: Why a ledger call refused, as ``details["reason"]``.
#:
#: **Published here so the sentence a customer reads can carry them.** ``harness.main`` prints a
#: ``reason`` only when it is one this release publishes (#39), so a reason that lives nowhere is
#: withheld and counted -- which would make the diagnostic invisible exactly where it is needed.
#: Here rather than in ``minimal.engine`` because that module imports this one.
LEDGER_REASONS = frozenset(
    {
        #: The recorded row names the same tool: its effect may already have happened.
        "same_tool_may_have_run",
        #: The recorded row names a different tool.
        "another_tools_row",
        #: The row could not be read, so what holds the index is unknown.
        "unreadable_row",
        #: The row was read but its tool could not be compared.
        "unknown_tool_row",
        #: M09 said ``proceed`` for a call this box has already dispatched once.
        "dispatched_once_already",
        #: A run's operations could not be read to the end, so the next item index is unknown.
        "too_many_pages",
        #: Paging a run's operations returned a cursor already followed, so it was not progressing.
        "cursor_did_not_advance",
    }
)

#: The code a ledger call raises when M09 could not be reached at all. Not an M07 code: it never
#: reaches an event, only the box's exit (``harness.main``: "the run could not be reported").
LEDGER_UNREACHABLE = "run.ledger_unreachable"


class RunLedger(Protocol):
    """What an engine needs of M09 for a write/act call. Three calls, and no way to create a
    pending action."""

    async def begin_operation(self, intent: OperationIntent) -> LedgerDecision: ...

    async def complete_operation(
        self, key: str, fencing: int, outcome: OperationOutcome
    ) -> Any: ...

    async def wait_for_answer(self, action_id: str) -> Any:
        """Return once the pending action is no longer open."""
        ...

    async def list_run_operations(self, cursor: str | None = None) -> dict[str, Any]:
        """One page of this run's ledger rows: ``items`` and ``next_cursor``.

        Added for oaf-engines#42. A resumed box knows only the calls its own write markers name,
        and a marker is written after ``beginOperation`` returns the key -- so a box that died in
        that window left a row this one cannot see.

        **Rows, not indexes.** An earlier draft returned the index set and moved the next index
        past it, which was wrong in the dangerous direction: landing back on a taken index is how
        M09 recognises the same call by its tool and digest and returns the stored result. Skipping
        the index loses that and the tool runs a second time. The caller needs ``tool`` and
        ``args_digest`` to match its own calls by content (``MinimalEngine._adopt_ledger_items``).
        """
        ...

    async def get_operation(self, key: str) -> dict[str, Any] | None:
        """The ledger entry under ``key``, or ``None`` when there is none.

        Added for oaf-engines#42. An engine that is refused ``run_operation.intent_mismatch`` needs
        to know **which tool** the recorded intent names before deciding anything: a row for the
        same tool may already have done its effect, and a differently-encoded call for that same
        tool would do it twice.
        """
        ...


LedgerFactory = Callable[[EngineRunSpec], RunLedger]


def _as_api_error(stop: BoxStop) -> ApiError:
    """The box agent's stop answers as the codes ``harness.main`` turns into exit statuses."""
    if isinstance(stop, StaleFencing):
        return ApiError("run_operation.stale_fencing", status=409)
    if isinstance(stop, TokenExpired):
        return ApiError("auth.unauthenticated", status=401)
    return ApiError(LEDGER_UNREACHABLE, status=503)


class BoxLedger:
    """``RunLedger`` over the box's ``BoxClient``."""

    def __init__(
        self,
        client: BoxClient,
        *,
        first_poll_s: float = FIRST_POLL_S,
        longest_poll_s: float = LONGEST_POLL_S,
    ) -> None:
        self._client = client
        self._first_poll_s = first_poll_s
        self._longest_poll_s = longest_poll_s

    def __repr__(self) -> str:
        return f"BoxLedger({self._client!r})"

    def _check_fencing(self, fencing: int) -> None:
        if fencing != self._client.fencing:
            # The client sends its own claim's fencing; a call naming another generation was built
            # from a different spec, and sending it under this claim would hide that.
            raise ApiError("run_operation.stale_fencing", status=409)

    async def begin_operation(self, intent: OperationIntent) -> LedgerDecision:
        self._check_fencing(intent.fencing)
        for attempt in range(LEDGER_ATTEMPTS):
            try:
                return await self._client.begin_operation(
                    intent.step_id,
                    intent.item_index,
                    intent.tool,
                    intent.args_digest,
                    # **The call, which this line used to drop** (oaf-orchestrator#135). It passed
                    # four fields of a six-field intent, so `proposed_call` went no further than
                    # this box however carefully the engine had built it -- and every other
                    # component was already correct: the kernel declared the field, M9 stored and
                    # served it, the box's client accepts it and its own three callers pass it.
                    # A live build on the fully pinned release still showed `proposed_call` NULL on
                    # every ledger row, because the assistant's calls arrive here and nowhere else.
                    #
                    # This is a **positional** call into a client whose signature grew, which is
                    # the same fault as a hand-built body one layer out: the client gained a
                    # parameter, this call site did not, and nothing failed.
                    intent.proposed_call,
                )
            except BoxStop as stop:
                raise _as_api_error(stop) from None
            except Unreachable:
                await asyncio.sleep(self._first_poll_s * 2**attempt)
        raise ApiError(LEDGER_UNREACHABLE, status=503)

    async def list_run_operations(self, cursor: str | None = None) -> dict[str, Any]:
        """One page from the box client, whose own checks this does not repeat.

        The client already refuses a page it cannot read -- a missing ``next_cursor``, a row with
        no ``item_index`` (oaf-box#49) -- so there is nothing to re-validate here. A ``BoxStop``
        becomes the ``ApiError`` the harness reports, as the other calls do.
        """
        try:
            return await self._client.list_run_operations(cursor)
        except BoxStop as stop:
            raise _as_api_error(stop) from None

    async def get_operation(self, key: str) -> dict[str, Any] | None:
        """M09's row for ``key``; ``None`` when M09 has none or could not be asked.

        ``None`` is "I could not establish what is there", and the caller must treat it as the
        guarded case -- never as "nothing is there".
        """
        try:
            answer = await self._client.get_operation(key)
        except BoxStop as stop:
            raise _as_api_error(stop) from None
        except (Refused, Unreachable):
            return None
        return answer if isinstance(answer, dict) else None

    async def complete_operation(self, key: str, fencing: int, outcome: OperationOutcome) -> Any:
        self._check_fencing(fencing)
        delivered = False
        for attempt in range(LEDGER_ATTEMPTS):
            try:
                return await self._client.complete_operation(key, outcome)
            except BoxStop as stop:
                raise _as_api_error(stop) from None
            except Refused as refused:
                if delivered and refused.code == "run_operation.already_completed":
                    # An earlier attempt landed and its answer was lost: the outcome is recorded.
                    return {}
                raise
            except Unreachable as unreachable:
                delivered = delivered or unreachable.maybe_delivered
                await asyncio.sleep(self._first_poll_s * 2**attempt)
        raise ApiError(LEDGER_UNREACHABLE, status=503)

    async def wait_for_answer(self, action_id: str) -> Any:
        """Poll ``getPendingAction`` until the action is answered, with a backoff.

        Unbounded on purpose: how long a person takes is not this box's to decide. M09 owns the
        run's time limit and stops the box when it is reached, and a run that waits without its box
        has its credential revoked (M09 *Waiting*), which arrives here as ``auth.unauthenticated``
        and ends the box. An unreachable API is retried rather than read as an answer: "could not
        look" is not "answered".
        """
        delay = min(self._first_poll_s, ACTIVE_POLL_S)
        began = time.monotonic()
        while True:
            try:
                action = await self._client.get_pending_action(action_id)
            except BoxStop as stop:
                raise _as_api_error(stop) from None
            except Unreachable:
                action = None
            if action is not None and action.get("status") not in (None, "open"):
                return action
            await asyncio.sleep(delay)
            delay = next_delay(delay, time.monotonic() - began, self._longest_poll_s)


def _client_for(spec: EngineRunSpec) -> BoxClient:
    """A ``BoxClient`` built from the run spec's own fields.

    The spec already holds everything the client needs (``load_spec`` read the run token and the
    fencing from the box's files), so nothing is read from the environment a second time.
    """
    tokens = BoxTokens(
        run_id=spec.run_id,
        fencing=spec.fencing,
        run_token=spec.run_token,
        api_url=spec.api_base_url.rstrip("/"),
        broker_url=None,
        broker_token=None,
        provider_base_url=None,
    )
    return BoxClient(tokens, new_http_client())


def box_ledger(spec: EngineRunSpec) -> RunLedger:
    """The default ``LedgerFactory``: ``BoxLedger`` over a client built from the spec."""
    return BoxLedger(_client_for(spec))
