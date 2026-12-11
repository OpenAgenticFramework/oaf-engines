# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``HarnessInputSource``: M07's ``InputSource`` over M09's ``listRunInputs``.

``GET /v1/runs/{run_id}/inputs?fencing=<claim>&after_seq=<last seen>`` (M09 section 3), through the
API relay under the run token. It answers the queued inputs after ``after_seq`` in sequence order;
this source hands them to the engine one at a time and remembers the last ``seq`` it handed out, so
the next read asks only for what came after (rule 2: one at a time, in ``seq`` order).

Same rules as the sink: the fencing comes from the spec, never from the caller, and an answer that
is not a page of inputs is raised rather than read as "the queue is empty" — a check whose failure
mode is silence would end a long-lived run as if its user had stopped talking.

The minimal engine of P3-5 is one-shot: its turn is in ``EngineRunSpec.task_input`` and it reads no
queue. Long-lived input (taking the next input, ``run.input.accepted`` before work) came with P3-5a
(oaf-engines#2), which consumes this source for an agent frozen ``long_lived``.
"""

import asyncio
import time
from collections.abc import Callable

import httpx
from oaf_kernel.contracts.m07_engines import EngineRunSpec, RunInput
from oaf_kernel.errors import ApiError

from oaf_engines.harness.backoff import ACTIVE_POLL_S, next_delay
from oaf_engines.harness.sink import DEFAULT_TIMEOUT_S, EVENTS_NOT_STORED, _refusal

__all__ = [
    "FIRST_POLL_S",
    "INPUTS_NOT_READ",
    "LONGEST_OUTAGE_S",
    "LONGEST_POLL_S",
    "OUTAGE_STATUSES",
    "REASONS",
    "HarnessInputSource",
]

#: How long the first poll of an empty long-lived queue waits, and the most any poll waits.
FIRST_POLL_S = 0.5
LONGEST_POLL_S = 10.0

#: How long a long-lived run's queue may stay unreadable for a reason that passes -- the relay or
#: the API it forwards to being away, as during a restart of ``api`` -- before the read is raised
#: as it always was (oaf-orchestrator#154). Counted from the first failed read of the outage, and
#: reset by any read that answers. M09's run time limit and idle pause still apply meanwhile.
LONGEST_OUTAGE_S = 300.0

#: The answers that say "not now" rather than "no": the relay could not reach the API or M01
#: (502 ``broker.upstream_unreachable``), the API is starting or stopping (503, which is also what a
#: transport failure is raised as here), a gateway timed out (504), or the per-source budget is
#: spent (429). Everything else -- a stale fencing, an expired token, a page M09 could not have
#: sent -- is raised at once, waiting or not.
OUTAGE_STATUSES: frozenset[int] = frozenset({429, 502, 503, 504})

#: Raised when the box cannot establish what the queue holds and M09 named no code itself.
#:
#: It is a fallback, so the code alone says only that *something* about the read could not be
#: established — a route that does not exist, a proxy's HTML, a page that is not a page and a page
#: M09 could not have sent all arrive under it. Every raise of it from this module therefore
#: carries ``details`` naming which, because the box's exit code cannot and until oaf-engines#35
#: nothing else did either.
INPUTS_NOT_READ = "run.inputs_not_read"


#: Every ``reason`` this module puts in a refusal's ``details``, for the same purpose as the
#: sink's (see ``harness.sink.REASONS``): the box's log line admits a string by where it came
#: from, never by what it looks like.
REASONS: frozenset[str] = frozenset(
    {
        "unreachable",
        "no_envelope",
        "blank_code",
        "upstream_refusal",
        "malformed_page",
        "out_of_order",
    }
)


class HarnessInputSource:
    """M07's ``InputSource`` for one run, reading through the relay under the claim's fencing."""

    def __init__(
        self,
        spec: EngineRunSpec,
        *,
        client: httpx.AsyncClient | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        wait: bool | None = None,
        first_poll_s: float = FIRST_POLL_S,
        longest_poll_s: float = LONGEST_POLL_S,
        longest_outage_s: float = LONGEST_OUTAGE_S,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._run_id = spec.run_id
        self._fencing = spec.fencing
        self._url = f"{spec.api_base_url.rstrip('/')}/v1/runs/{spec.run_id}/inputs"
        self._run_token = spec.run_token
        self._client = client or httpx.AsyncClient(timeout=timeout_s, trust_env=False)
        self._owns_client = client is None
        self._after_seq = 0
        self._queued: list[RunInput] = []
        #: A long-lived run's stream stays open while the run runs: an empty queue is "nothing yet",
        #: so the source polls (with a backoff) rather than answer ``None``. M09 ends the wait by
        #: stopping or pausing the box, or by the run's time limit. A one-shot run reads once.
        self._wait = spec.definition.long_lived if wait is None else wait
        self._first_poll_s = first_poll_s
        self._longest_poll_s = longest_poll_s
        self._longest_outage_s = longest_outage_s
        self._clock = clock
        #: When the queue's reads started failing for a reason that passes; ``None`` while they
        #: answer. Only a waiting source sets it: a one-shot read raises at once.
        self._failing_since: float | None = None
        #: How many ``listRunInputs`` calls this source made, and under which fencing.
        self.reads = 0

    def __repr__(self) -> str:
        return f"HarnessInputSource(run_id={self._run_id!r}, fencing={self._fencing!r})"

    @property
    def fencings(self) -> frozenset[int]:
        return frozenset({self._fencing}) if self.reads else frozenset()

    async def next(self) -> RunInput | None:
        """The next queued input after the last one handed out, or ``None`` when there is none."""
        if not self._queued:
            self._queued = await self._poll()
        delay = min(self._first_poll_s, ACTIVE_POLL_S)
        began = time.monotonic()
        while not self._queued and self._wait:
            await asyncio.sleep(delay)
            delay = next_delay(delay, time.monotonic() - began, self._longest_poll_s)
            self._queued = await self._poll()
        if not self._queued:
            return None
        item = self._queued.pop(0)
        self._after_seq = item.seq
        return item

    async def _poll(self) -> list[RunInput]:
        """One read of the queue. While the source waits, a read that failed for a reason that
        passes (``OUTAGE_STATUSES``) counts as "nothing yet" and the wait goes on with its backoff,
        until the outage has lasted ``LONGEST_OUTAGE_S``; then that read is raised.

        Before oaf-orchestrator#154 any failed read was raised at once, so an idle conversation's
        box exited on the first poll that met an ``api`` restart and the run failed ``box_exited``
        -- one restart of the API ended every open conversation. M10's box agent backs off while
        the API is unreachable for the same reason (contract M10, *The box agent*). It is never
        read as the queue being empty: nothing is handed to the engine and ``None`` is not
        answered, so the engine goes on waiting exactly as it does on an empty page.
        """
        try:
            items = await self._list()
        except ApiError as failed:
            if not self._wait or failed.status not in OUTAGE_STATUSES:
                raise
            now = self._clock()
            if self._failing_since is None:
                self._failing_since = now
            if now - self._failing_since >= self._longest_outage_s:
                raise
            return []
        self._failing_since = None
        return items

    def _not_read(self, reason: str, status: int, **extra: object) -> ApiError:
        """``INPUTS_NOT_READ``, saying which read failed and why.

        ``read`` and ``after_seq`` are here because "the read failed" and "the *first* read failed"
        are different facts: the failure this was written for happened on a later poll, after a
        completed model call, and nothing in the box's one line of output said so.
        """
        return ApiError(
            INPUTS_NOT_READ,
            status=status,
            details={
                "reason": reason,
                "status": status,
                "read": self.reads,
                "after_seq": self._after_seq,
                "fencing": self._fencing,
                **extra,
            },
        )

    async def _list(self) -> list[RunInput]:
        self.reads += 1
        try:
            response = await self._client.get(
                self._url,
                params={"fencing": self._fencing, "after_seq": self._after_seq},
                headers={"Authorization": f"Bearer {self._run_token.get_secret_value()}"},
            )
        except httpx.HTTPError as unreachable:
            # The exception's text is kept out: an httpx error renders the request, and the
            # request carries the Authorization header. Its class is a fact of its own.
            raise self._not_read("unreachable", 503, transport=type(unreachable).__name__) from None
        if response.status_code >= 400:
            # The fallback is this source's own code, not the sink's: the subject is the queue,
            # and a queue read reported as ``run.events_not_stored`` sent readers to the wrong
            # half of the box. An answer naming any *other* code keeps it — it is more specific
            # than this fallback ever is, and two of them are what the box turns into its own
            # exit status.
            refused = _refusal(response, fallback=INPUTS_NOT_READ)
            if refused.code in (INPUTS_NOT_READ, EVENTS_NOT_STORED):
                # Either the fallback above, which named its reason, or an envelope phrasing one
                # of the box's own fallbacks back at us — in which case it named no reason and
                # the honest answer is that the refusal came from upstream. ``.get`` and not
                # ``[...]``: the second case reaches here with no details at all.
                raise self._not_read(
                    str(refused.details.get("reason", "upstream_refusal")), response.status_code
                )
            raise refused
        try:
            items = response.json()["items"]
            inputs = [RunInput.model_validate(item) for item in items]
        except (ValueError, KeyError, TypeError):
            raise self._not_read("malformed_page", response.status_code) from None
        seqs = [item.seq for item in inputs]
        if (
            seqs != sorted(seqs)
            or len(set(seqs)) != len(seqs)
            or any(seq <= self._after_seq for seq in seqs)
        ):
            # M09 answers in sequence order and only after ``after_seq``. Anything else would make
            # the engine handle an input twice or out of order, so it is refused, not sorted.
            raise self._not_read("out_of_order", response.status_code, seqs=seqs)
        return inputs

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
