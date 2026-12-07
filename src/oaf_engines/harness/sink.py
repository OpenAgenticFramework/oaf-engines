# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The two sides of the box harness: ``HarnessEventSink`` and ``OneShotInputSource``.

The sink is M07's ``EventSink`` over M09's ``appendRunEvents``
(``POST /v1/runs/{run_id}/events``, M09 section 2) through the broker container's **API relay**
(P2-G4): the box's ``api_base_url`` is the relay, which forwards ``/v1/…`` to the gateway and adds
no credential, so the call travels under the run's own token and nothing else.

Three properties this module exists to keep:

1. **In order, one at a time.** ``emit`` awaits one request per event and returns only once M09
   answered that it stored it (M07 section 2). No batching and no background queue: an engine that
   reported ``run.engine.finished`` while an earlier event was still in flight would let M09 see a
   run end before the work it ended.
2. **The fencing on every call** (C43, ADR 0013). It comes from the spec the box was handed, not
   from the event, so an engine cannot forget to set it.
3. **A refusal is never silence.** Every answer that is not a stored event raises: a refusal with
   the code M09 sent, and anything else — an unreadable body, a transport failure, a 200 that
   stored nothing — as ``run.events_not_stored``. The harness turns two of those codes into the
   box's exit status (``main``); the rest reach the engine, which must not go on reporting events
   it could not store.
"""

import httpx
from oaf_kernel.contracts.m07_engines import EngineEvent, EngineRunSpec, RunInput
from oaf_kernel.errors import ApiError

__all__ = ["EVENTS_NOT_STORED", "REASONS", "HarnessEventSink", "OneShotInputSource"]

#: Raised when the box cannot establish that M09 stored an event and M09 named no code itself: a
#: transport failure, a body that is not the platform's error shape, or a success that stored
#: nothing. Not an M07 or M09 code — it never reaches an event payload, only the box's own exit.
EVENTS_NOT_STORED = "run.events_not_stored"

#: How long one ``appendRunEvents`` call may take. A box that hangs on an event forever holds its
#: claim and reports nothing; M09's own retry and M10's box sweeper are what handle a box that
#: ends instead.
DEFAULT_TIMEOUT_S = 30.0


#: Every ``reason`` this module puts in a refusal's ``details``. Published because the box's log
#: line admits a ``reason`` only if one of its raisers declares it: the line goes onto a run a
#: customer reads, so what reaches it is decided by where a string came from and never by what it
#: looks like. A reason added here without being raised is harmless; one raised without being
#: added here is withheld from the line, which is the direction that fails safe.
REASONS: frozenset[str] = frozenset(
    {"no_envelope", "blank_code", "unreachable", "malformed_answer", "stored_nothing"}
)


def _refusal(response: httpx.Response, *, fallback: str = EVENTS_NOT_STORED) -> ApiError:
    """The platform's error envelope as an ``ApiError``, or ``fallback``.

    The envelope is ``{"error": {"code", "message", "message_key", "details", "request_id"}}``
    (shared rules). A refusal that does not carry one is still a refusal: the status is kept so a
    caller can tell a 4xx from a 5xx, and the code says plainly that the box could not establish
    the event was stored rather than guessing which of M09's codes it was.

    **The fallback says only that nothing named a code**, so on its own it cannot tell a body that
    was unreadable from one that was a different service's error shape — and a box that exits on
    it has nothing else to go on, there being no route to its own output (oaf-engines#35). So the
    reason is named: ``no_envelope`` for an answer this code could not find a ``code`` in at all,
    and ``blank_code`` for one it found and could not use. ``no_envelope`` does not establish
    *who* answered — a proxy's HTML, a framework's ``{"detail": ...}`` and a platform answer of
    ``{"error": {}}`` all reach it — only that nothing in the body named a code.

    ``fallback`` is the caller's own "I could not establish this" code: the input source's subject
    is the queue, not the event stream, and reporting a queue read under the sink's code sent
    readers to the wrong half of the box.
    """
    try:
        body = response.json()
        code = body["error"]["code"]
    except (ValueError, KeyError, TypeError):
        return ApiError(
            fallback, status=response.status_code, details=_why("no_envelope", response)
        )
    if not isinstance(code, str) or not code:
        return ApiError(fallback, status=response.status_code, details=_why("blank_code", response))
    return ApiError(code, status=response.status_code)


def _why(reason: str, response: httpx.Response) -> dict[str, object]:
    """Why a refusal fell back to a code of the box's own, and over what status.

    The status is repeated here rather than left to ``ApiError.status`` alone so that the dict is
    one self-contained answer wherever it is read — the box's stderr, a caller's own handler, or,
    for the input source's fallback, a line on the run. This module's own fallback does not reach
    a run: reporting ``run.events_not_stored`` through the event path is the one thing that cannot
    work (``harness.main``).
    """
    return {"reason": reason, "status": response.status_code}


class HarnessEventSink:
    """M07's ``EventSink``, writing the run's events through the relay under the claim's fencing."""

    def __init__(
        self,
        spec: EngineRunSpec,
        *,
        client: httpx.AsyncClient | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        self._run_id = spec.run_id
        self._fencing = spec.fencing
        self._url = f"{spec.api_base_url.rstrip('/')}/v1/runs/{spec.run_id}/events"
        # Held as a ``SecretStr`` so the one place the plaintext exists is the header built per
        # call: the token stays out of ``repr`` of this object and of anything that holds it.
        self._run_token = spec.run_token
        # ``trust_env=False``: no proxy setting and no ``.netrc`` is read from the environment.
        # Every ``emit`` carries the run token in an ``Authorization`` header to the run's own
        # API, so an ambient ``HTTP_PROXY`` would route that credential through a host nobody
        # chose (oaf-engines#131). The input source next door has always set it; this did not.
        # A client the caller injects is left exactly as given -- its configuration is theirs.
        self._client = client or httpx.AsyncClient(timeout=timeout_s, trust_env=False)
        #: Every event this sink stored, in order. Read by the box's own tests and by ``main``'s
        #: report; it holds the masked events the engine emitted, never a credential.
        self.stored: list[EngineEvent] = []

    def __repr__(self) -> str:
        return f"HarnessEventSink(run_id={self._run_id!r}, fencing={self._fencing!r})"

    @property
    def fencing(self) -> int:
        return self._fencing

    async def emit(self, event: EngineEvent) -> None:
        """Store one engine event as a run event; returns once M09 has stored it."""
        payload = {
            "fencing": self._fencing,
            "events": [event.model_dump(mode="json")],
        }
        try:
            response = await self._client.post(
                self._url,
                json=payload,
                headers={"Authorization": f"Bearer {self._run_token.get_secret_value()}"},
            )
        except httpx.HTTPError as unreachable:
            # The exception's own text is kept out: an httpx error renders the request, and the
            # request carries the Authorization header.
            raise ApiError(
                EVENTS_NOT_STORED,
                status=503,
                # ``transport``, not ``reason``: the reason is which branch here refused, and the
                # exception's class is a further fact about this one. Its text is kept out — an
                # httpx error renders the request, and the request carries the Authorization
                # header.
                details={
                    "reason": "unreachable",
                    "status": 503,
                    "transport": type(unreachable).__name__,
                },
            ) from None
        if response.status_code >= 400:
            raise _refusal(response)
        try:
            items = response.json()["items"]
        except (ValueError, KeyError, TypeError):
            raise ApiError(
                EVENTS_NOT_STORED,
                status=response.status_code,
                details={"reason": "malformed_answer", "status": response.status_code},
            ) from None
        if not isinstance(items, list) or len(items) != 1:
            # One event went, so one stored event comes back. A wait or a check that does not know
            # how many answers it expects reads an empty answer sheet as a full one.
            raise ApiError(
                EVENTS_NOT_STORED,
                status=response.status_code,
                details={
                    "reason": "stored_nothing",
                    "status": response.status_code,
                    "stored": len(items) if isinstance(items, list) else 0,
                    "sent": 1,
                },
            )
        self.stored.append(event)

    async def aclose(self) -> None:
        await self._client.aclose()


class OneShotInputSource:
    """M07's ``InputSource`` for a one-shot run: the queue is empty, so ``next()`` is ``None``.

    The slice's run takes its one user turn from the spec's ``task_input`` (S0-2), and long-lived
    input is deferred with the rest of P3-5. The reads are counted and the fencing recorded for
    the same reason the sink keeps its own: it is the box harness that holds the claim's
    generation, and a conformance run reads it from here rather than from the engine.
    """

    def __init__(self, spec: EngineRunSpec) -> None:
        self._fencing = spec.fencing
        self.reads = 0

    @property
    def fencings(self) -> frozenset[int]:
        return frozenset({self._fencing}) if self.reads else frozenset()

    async def next(self) -> RunInput | None:
        self.reads += 1
        return None
