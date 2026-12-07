# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``HarnessEventSink``: ``appendRunEvents`` through the relay, in order, with the fencing.

M09 section 2: ``POST /v1/runs/{run_id}/events`` with ``{fencing, events:[...]}``, under the run's
own credential, refusing a stale claim with ``run_operation.stale_fencing``. M07 section 2: ``emit``
returns only once M09 has stored the event.
"""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from oaf_kernel.contracts.m07_engines import EngineEvent
from oaf_kernel.errors import ApiError

from oaf_engines.harness.sink import HarnessEventSink, OneShotInputSource
from tests.fixtures import API_BASE_URL, BROKER_TOKEN, RUN_ID, RUN_TOKEN, run_spec


def _stored(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    items = [{"id": f"evt_{i}", "seq": i + 1} for i, _ in enumerate(body["events"])]
    return httpx.Response(200, json={"items": items})


def _error(status: int, code: str) -> httpx.Response:
    return httpx.Response(
        status,
        json={
            "error": {
                "code": code,
                "message": "planted",
                "message_key": f"errors.{code}",
                "details": {},
                "request_id": "req_0190c0de00007000800000000000003d",
            }
        },
    )


def _sink(handler: Any) -> tuple[HarnessEventSink, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    spec = run_spec(fencing=19)
    client = httpx.AsyncClient(transport=httpx.MockTransport(record))
    return HarnessEventSink(spec, client=client), seen


async def test_emit_posts_one_event_to_the_runs_events_endpoint_with_the_fencing() -> None:
    sink, seen = _sink(_stored)
    await sink.emit(EngineEvent(type="run.engine.started", payload={"engine": "minimal"}))

    assert len(seen) == 1
    request = seen[0]
    assert request.method == "POST"
    assert str(request.url) == f"{API_BASE_URL}/v1/runs/{RUN_ID}/events"
    assert request.headers["authorization"] == f"Bearer {RUN_TOKEN}"
    body = json.loads(request.content)
    assert body["fencing"] == 19
    assert body["events"] == [
        {"type": "run.engine.started", "payload": {"engine": "minimal"}, "schema_version": 1}
    ]


async def test_every_emit_carries_the_claims_fencing_and_the_events_keep_their_order() -> None:
    sink, seen = _sink(_stored)
    for event_type in ("run.engine.started", "run.output.produced", "run.engine.finished"):
        await sink.emit(EngineEvent(type=event_type, payload={}))

    assert [json.loads(r.content)["events"][0]["type"] for r in seen] == [
        "run.engine.started",
        "run.output.produced",
        "run.engine.finished",
    ]
    assert {json.loads(r.content)["fencing"] for r in seen} == {19}


async def test_the_broker_token_never_reaches_the_platform() -> None:
    """The run token authenticates to M09; the broker token is for the provider route and has no
    business on this call (ADR 0019, M07 section 2 rule 6)."""
    sink, seen = _sink(_stored)
    await sink.emit(EngineEvent(type="run.engine.started", payload={}))
    sent = f"{dict(seen[0].headers)}{seen[0].content!r}{seen[0].url}"
    assert BROKER_TOKEN not in sent
    assert RUN_TOKEN in sent, "the run token did not go either, so this asserts nothing"


async def test_a_stale_fencing_is_raised_as_stale_fencing() -> None:
    sink, _ = _sink(lambda _: _error(409, "run_operation.stale_fencing"))
    with pytest.raises(ApiError) as raised:
        await sink.emit(EngineEvent(type="run.engine.started", payload={}))
    assert raised.value.code == "run_operation.stale_fencing"
    assert raised.value.status == 409


async def test_an_expired_run_token_is_raised_as_unauthenticated() -> None:
    sink, _ = _sink(lambda _: _error(401, "auth.unauthenticated"))
    with pytest.raises(ApiError) as raised:
        await sink.emit(EngineEvent(type="run.engine.started", payload={}))
    assert raised.value.code == "auth.unauthenticated"
    assert raised.value.status == 401


async def test_any_other_refusal_is_raised_with_the_code_m09_sent() -> None:
    """Not only the two the harness exits on: a run that has ended, an event too large or a type
    M09 refuses must reach the engine as what it was, not as a generic failure."""
    refusals = (
        (409, "run.ended"),
        (413, "run.event_too_large"),
        (400, "run.event_type_invalid"),
    )
    for status, code in refusals:
        sink, _ = _sink(lambda _, s=status, c=code: _error(s, c))
        with pytest.raises(ApiError) as raised:
            await sink.emit(EngineEvent(type="run.log.appended", payload={"line": "hello"}))
        assert (raised.value.code, raised.value.status) == (code, status)


async def test_a_refusal_with_no_readable_body_still_raises() -> None:
    """A check whose failure mode is silence is indistinguishable from the healthy case. A 500
    with an HTML body is still a refusal, and the engine must not carry on as if it had stored
    the event."""
    sink, _ = _sink(lambda _: httpx.Response(502, text="<html>bad gateway</html>"))
    with pytest.raises(ApiError) as raised:
        await sink.emit(EngineEvent(type="run.engine.started", payload={}))
    assert raised.value.status == 502
    assert raised.value.code == "run.events_not_stored"


async def test_a_success_that_stored_nothing_is_not_treated_as_stored() -> None:
    """``emit`` returns only once M09 has stored the event (M07 section 2). A 200 naming no stored
    event is an empty answer sheet, which must not read as a full one."""
    sink, _ = _sink(lambda _: httpx.Response(200, json={"items": []}))
    with pytest.raises(ApiError) as raised:
        await sink.emit(EngineEvent(type="run.engine.started", payload={}))
    assert raised.value.code == "run.events_not_stored"


async def test_a_transport_failure_reaches_the_engine_rather_than_being_swallowed() -> None:
    def refuse(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("the relay is not listening")

    sink, _ = _sink(refuse)
    with pytest.raises(ApiError) as raised:
        await sink.emit(EngineEvent(type="run.engine.started", payload={}))
    assert raised.value.code == "run.events_not_stored"


async def test_no_token_appears_in_the_sinks_repr_or_in_a_refusal() -> None:
    sink, _ = _sink(lambda _: _error(409, "run_operation.stale_fencing"))
    with pytest.raises(ApiError) as raised:
        await sink.emit(EngineEvent(type="run.engine.started", payload={}))
    written = f"{sink!r}{raised.value}{raised.value.details}"
    assert RUN_TOKEN not in written
    assert BROKER_TOKEN not in written


async def test_the_one_shot_input_source_answers_none_and_carries_the_fencing() -> None:
    """S7: the slice's run takes its one turn from the spec's ``task_input``, so the box's input
    queue is empty and the source says so."""
    spec = run_spec(fencing=19)
    inputs = OneShotInputSource(spec)
    assert await inputs.next() is None
    assert await inputs.next() is None
    assert inputs.reads == 2
    assert inputs.fencings == frozenset({19})


async def test_a_refusal_the_platform_did_not_phrase_says_so_rather_than_only_its_status() -> None:
    """``run.events_not_stored`` is the fallback for an answer that named no code, so on its own it
    does not say whether the body was unreadable, empty or a different service's error shape. The
    three reach it by different routes and a box that exits on one of them has nothing else to go
    on (oaf-engines#35).

    ``blank_code`` is the envelope-shaped answer whose ``code`` is not a usable string: it is kept
    apart from ``no_envelope`` because one is somebody else answering and the other is the
    platform answering badly, which are different things to go and look at.
    """
    for reason, answer in (
        ("no_envelope", httpx.Response(502, text="<html>bad gateway</html>")),
        ("no_envelope", httpx.Response(404, json={"detail": "Not Found"})),
        ("blank_code", httpx.Response(409, json={"error": {"code": "", "message": "x"}})),
        ("blank_code", httpx.Response(409, json={"error": {"code": 7, "message": "x"}})),
    ):
        sink, _ = _sink(lambda _, a=answer: a)
        with pytest.raises(ApiError) as raised:
            await sink.emit(EngineEvent(type="run.engine.started", payload={}))
        assert raised.value.code == "run.events_not_stored"
        assert raised.value.details["reason"] == reason
        assert raised.value.details["status"] == answer.status_code


# --- ambient proxy settings (oaf-engines#131) -------------------------------------------------
#
# The sink carries the run token in an `Authorization` header. httpx defaults `trust_env` to
# true, so without `trust_env=False` an ambient `HTTP_PROXY` sends that credential to whatever
# host the variable names.
#
# These tests plant a real listener and assert on whether anything connects to it, rather than
# reading `trust_env` back off the client. The attribute is the mechanism; "the token does not
# reach the planted host" is the property, and only the property stays true if the mechanism is
# ever changed for another one.
#
# `API_BASE_URL` is `http://relay.test:8081`. `.test` is reserved and does not resolve, so both
# paths end in an `ApiError`: with a proxy the connection goes to the listener and the listener
# drops it; without one the name lookup fails. The exception is therefore not the measurement --
# the listener is.


@pytest.fixture
async def planted_proxy() -> AsyncIterator[tuple[str, list[str]]]:
    """A listener standing in for a proxy, and the list of connections it saw."""
    seen: list[str] = []

    async def handle(_reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        seen.append(str(writer.get_extra_info("peername")))
        writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with server:
        yield f"http://127.0.0.1:{port}", seen


def _plant(monkeypatch: pytest.MonkeyPatch, proxy: str) -> None:
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.setenv(name, proxy)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)


async def test_the_listener_can_see_a_connection(
    planted_proxy: tuple[str, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Positive control. A client that DOES trust the environment reaches the planted proxy.

    Without this, the assertion in the next test ("nothing connected") would also hold if the
    listener could never have been reached at all, which is the same result for the opposite
    reason.
    """
    proxy, seen = planted_proxy
    _plant(monkeypatch, proxy)
    async with httpx.AsyncClient(timeout=2.0) as trusting:  # trust_env defaults to true
        with pytest.raises(httpx.HTTPError):
            await trusting.post(f"{API_BASE_URL}/v1/runs/{RUN_ID}/events", json={})
    await asyncio.sleep(0.05)
    assert seen, "the planted proxy was never reached, so this file's assertions prove nothing"


async def test_the_sink_does_not_send_the_run_token_through_an_ambient_proxy(
    planted_proxy: tuple[str, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The finding. With `trust_env` left at its default this connects to the planted proxy."""
    proxy, seen = planted_proxy
    _plant(monkeypatch, proxy)
    sink = HarnessEventSink(run_spec(), timeout_s=2.0)
    with pytest.raises(ApiError) as raised:
        await sink.emit(EngineEvent(type="run.engine.started", payload={}))
    assert raised.value.code == "run.events_not_stored"
    await asyncio.sleep(0.05)
    assert seen == [], f"the run token was sent to the planted proxy: {seen}"


async def test_a_client_the_caller_injects_is_left_as_given(
    planted_proxy: tuple[str, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The caller owns its client's configuration, so the sink must not override it.

    This is what stops the fix being "force `trust_env=False` on whatever you are handed", which
    would pass the test above and quietly change behaviour for every caller that injects one.
    """
    proxy, seen = planted_proxy
    _plant(monkeypatch, proxy)
    injected = httpx.AsyncClient(timeout=2.0)  # trusts the environment, deliberately
    async with injected:
        sink = HarnessEventSink(run_spec(), client=injected)
        assert sink._client is injected
        with pytest.raises(ApiError):
            await sink.emit(EngineEvent(type="run.engine.started", payload={}))
    await asyncio.sleep(0.05)
    assert seen, "an injected client should still have honoured its own environment"
