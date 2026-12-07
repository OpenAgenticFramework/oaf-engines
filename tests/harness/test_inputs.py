# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``HarnessInputSource``: ``listRunInputs`` with the claim's fencing and ``after_seq``."""

from typing import Any

import httpx
import pytest
from oaf_kernel.errors import ApiError

from oaf_engines.harness.inputs import INPUTS_NOT_READ, HarnessInputSource
from tests.fixtures import RUN_ID, RUN_TOKEN, run_spec


def _source(*pages: Any, fencing: int = 4) -> tuple[HarnessInputSource, list[httpx.Request]]:
    seen: list[httpx.Request] = []
    answers = list(pages)

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        page = answers.pop(0)
        return page if isinstance(page, httpx.Response) else httpx.Response(200, json=page)

    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    return HarnessInputSource(run_spec(fencing=fencing), client=client), seen


async def test_inputs_come_one_at_a_time_in_seq_order_and_each_read_asks_after_the_last() -> None:
    source, seen = _source(
        {"items": [{"seq": 1, "payload": {"text": "a"}}, {"seq": 2, "payload": {"text": "b"}}]},
        {"items": [{"seq": 3, "payload": {"text": "c"}}]},
        {"items": []},
    )
    got = [await source.next() for _ in range(4)]
    assert [g.seq if g else None for g in got] == [1, 2, 3, None]
    assert [dict(r.url.params) for r in seen] == [
        {"fencing": "4", "after_seq": "0"},
        {"fencing": "4", "after_seq": "2"},
        {"fencing": "4", "after_seq": "3"},
    ]
    assert {r.url.path for r in seen} == {f"/v1/runs/{RUN_ID}/inputs"}
    assert {r.headers["authorization"] for r in seen} == {f"Bearer {RUN_TOKEN}"}
    assert source.fencings == frozenset({4})
    assert RUN_TOKEN not in repr(source)


async def test_a_page_out_of_order_or_repeating_a_seen_input_is_refused_not_sorted() -> None:
    """Handing a repeated or out-of-order input to the engine would answer it twice or out of
    turn (rule 2), so a page M09 could not have sent is an error rather than a queue."""
    for page in (
        {"items": [{"seq": 2, "payload": {}}, {"seq": 1, "payload": {}}]},
        {"items": [{"seq": 1, "payload": {}}, {"seq": 1, "payload": {}}]},
    ):
        source, _ = _source(page)
        with pytest.raises(ApiError) as raised:
            await source.next()
        assert raised.value.code == INPUTS_NOT_READ
    source, _ = _source(
        {"items": [{"seq": 1, "payload": {}}]}, {"items": [{"seq": 1, "payload": {}}]}
    )
    assert (await source.next()) is not None
    with pytest.raises(ApiError):
        await source.next()


async def test_a_refusal_keeps_m09s_code_and_an_unreadable_answer_is_not_an_empty_queue() -> None:
    stale = httpx.Response(
        409, json={"error": {"code": "run_operation.stale_fencing", "message": "x"}}
    )
    source, _ = _source(stale)
    with pytest.raises(ApiError) as raised:
        await source.next()
    assert raised.value.code == "run_operation.stale_fencing"
    for unreadable in (httpx.Response(200, text="not json"), httpx.Response(502, text="bad")):
        source, _ = _source(unreadable)
        with pytest.raises(ApiError) as raised:
            await source.next()
        assert raised.value.code == INPUTS_NOT_READ


async def test_a_long_lived_queue_that_is_momentarily_empty_is_polled_not_closed() -> None:
    """A long-lived run's stream is open while the run runs: an empty page is "nothing yet", so the
    source polls again rather than answer ``None``. The control is a one-shot run, which reads
    once and answers ``None`` on the same empty page."""
    pages = [{"items": []}, {"items": []}, {"items": [{"seq": 1, "payload": {"text": "late"}}]}]
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json=pages.pop(0))

    spec = run_spec()
    long_lived = spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"long_lived": True})}
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    source = HarnessInputSource(long_lived, client=client, first_poll_s=0, longest_poll_s=0)
    got = await source.next()
    assert got is not None and got.seq == 1 and len(seen) == 3

    one_shot, _ = _source({"items": []})
    assert await one_shot.next() is None


async def test_each_way_a_queue_read_can_fail_names_itself_in_the_refusals_details() -> None:
    """``run.inputs_not_read`` is the fallback for *any* read the box could not establish, so the
    code alone cannot say what happened — a route that does not exist, a proxy's HTML, a page that
    is not a page and a page M09 could not have sent all arrive as the same string. Each one says
    which it was, or a box that exits on it leaves nothing to diagnose it with (oaf-engines#35).

    The reasons are asserted by value and not merely as distinct, because the point of the field is
    that a reader can tell a transport failure from a malformed page without the container.
    """

    def unreachable(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no relay")

    client = httpx.AsyncClient(transport=httpx.MockTransport(unreachable))
    source = HarnessInputSource(run_spec(fencing=4), client=client)
    with pytest.raises(ApiError) as raised:
        await source.next()
    assert raised.value.code == INPUTS_NOT_READ
    assert raised.value.details["reason"] == "unreachable"
    assert raised.value.details["status"] == 503

    answers = (
        # A 404 from a route that does not exist: a framework's own shape, not the platform
        # envelope. This is the one the live failure is most likely to have been.
        ("no_envelope", 404, httpx.Response(404, json={"detail": "Not Found"})),
        # A proxy in front of the relay answering in HTML rather than in the envelope.
        ("no_envelope", 502, httpx.Response(502, text="<html>bad gateway</html>")),
        # A 200 whose body is not a page of inputs at all.
        ("malformed_page", 200, httpx.Response(200, json={"items": {"seq": 1}})),
        # A page M09 could not have sent: descending, so handing it on would answer out of turn.
        # (A page merely *starting* at 2 is legitimate — nothing says seq numbers begin at 1.)
        (
            "out_of_order",
            200,
            httpx.Response(
                200, json={"items": [{"seq": 2, "payload": {}}, {"seq": 1, "payload": {}}]}
            ),
        ),
    )
    for reason, status, answer in answers:
        source, _ = _source(answer, fencing=4)
        with pytest.raises(ApiError) as raised:
            await source.next()
        assert raised.value.code == INPUTS_NOT_READ, reason
        assert raised.value.details["reason"] == reason
        assert raised.value.details["status"] == status
        assert raised.value.details["fencing"] == 4


async def test_a_failed_read_says_which_read_it_was_and_how_far_the_queue_had_got() -> None:
    """The live failure this came from read the queue *after* a completed model call, so "the read
    failed" and "the first read failed" are different facts and only one of them was true. The
    count and ``after_seq`` are what separate them.

    An out-of-order page is used for the failing read because it is refused on content, so the
    first page is genuinely consumed first and the counter has something to have counted.
    """
    source, _ = _source(
        {"items": [{"seq": 1, "payload": {"text": "a"}}, {"seq": 2, "payload": {"text": "b"}}]},
        httpx.Response(200, json={"items": [{"seq": 2, "payload": {}}]}),
    )
    assert (await source.next()).seq == 1
    assert (await source.next()).seq == 2
    with pytest.raises(ApiError) as raised:
        await source.next()
    assert raised.value.details["read"] == 2
    assert raised.value.details["after_seq"] == 2


async def test_a_refusal_m09_named_itself_is_not_relabelled_as_a_read_the_box_could_not_make() -> (
    None
):
    """The fallback exists for answers that name no code. An answer that *does* name one is more
    specific than ``run.inputs_not_read`` ever is, so relabelling it would throw away the only
    part worth having — and ``stale_fencing`` and ``unauthenticated`` are the two the box turns
    into its own exit status, which it cannot do if they arrive under another name.

    This passes against the implementation before oaf-engines#35 as well: it is a pin on
    behaviour that change restructured and had to preserve, not evidence that anything was fixed.
    """
    for code in ("run_operation.stale_fencing", "auth.unauthenticated", "run.not_long_lived"):
        source, _ = _source(httpx.Response(409, json={"error": {"code": code, "message": "x"}}))
        with pytest.raises(ApiError) as raised:
            await source.next()
        assert raised.value.code == code


async def test_an_envelope_naming_a_fallback_of_the_boxs_own_is_a_read_it_could_not_make() -> None:
    """The two fallback codes are the box's own words for "I could not establish this", so an
    answer phrasing one of them back at us named no reason of its own. That is a third thing, not
    a missing field: the refusal came from upstream, and reading the reason out of details with
    ``[...]`` raised ``KeyError`` from inside the handler instead.
    """
    for code in (INPUTS_NOT_READ, "run.events_not_stored"):
        source, _ = _source(httpx.Response(409, json={"error": {"code": code, "message": "x"}}))
        with pytest.raises(ApiError) as raised:
            await source.next()
        assert raised.value.code == INPUTS_NOT_READ
        assert raised.value.details["reason"] == "upstream_refusal"
        assert raised.value.details["status"] == 409


def _long_lived_source(
    handle: Any, *, longest_outage_s: float = 300.0, clock: Any = None
) -> HarnessInputSource:
    spec = run_spec(fencing=4)
    long_lived = spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"long_lived": True})}
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
    extra = {"clock": clock} if clock is not None else {}
    return HarnessInputSource(
        long_lived,
        client=client,
        first_poll_s=0,
        longest_poll_s=0,
        longest_outage_s=longest_outage_s,
        **extra,
    )


def _upstream_unreachable() -> httpx.Response:
    # What the broker's API relay answers while ``api`` is away: it cannot ask M01 about the token.
    return httpx.Response(
        502, json={"error": {"code": "broker.upstream_unreachable", "message": "x"}}
    )


async def test_an_idle_conversation_waits_out_an_api_restart_and_answers_the_next_input() -> None:
    """oaf-orchestrator#154, measured on the LAN tester: recreating ``api`` failed every idle
    assistant run ``box_exited``. The box was polling its empty queue; the restart turned one poll
    into a refusal, the source raised it, and the box exited. Each way that restart reaches the
    poll is here -- a transport failure, the relay's 502, the API's own 503 while it starts, a
    504 -- and after them the input sent once the API is back is the one handed out."""
    answers: list[Any] = [
        {"items": []},
        httpx.ConnectError("relay restarting"),
        _upstream_unreachable(),
        httpx.Response(503, json={"error": {"code": "platform.unavailable", "message": "x"}}),
        httpx.Response(504, text="gateway timeout"),
        {"items": []},
        {"items": [{"seq": 1, "payload": {"text": "after the restart"}}]},
    ]
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, httpx.Response) else httpx.Response(200, json=answer)

    source = _long_lived_source(handle)
    got = await source.next()
    assert got is not None and got.seq == 1 and got.payload == {"text": "after the restart"}
    assert len(seen) == 7 and not answers
    # Every read after the outage still asks from where the queue had got, under the same fencing.
    assert {tuple(sorted(dict(r.url.params).items())) for r in seen} == {
        (("after_seq", "0"), ("fencing", "4"))
    }


async def test_an_outage_longer_than_the_bound_is_raised_as_before() -> None:
    """The wait is bounded: an API that does not come back is not waited on forever, and what is
    raised then is the read that failed, unchanged (here the relay's own code). The clock is the
    source's, stepped one second per read, so the bound is crossed on a known read."""
    now = [0.0]
    reads = [0]

    def clock() -> float:
        return now[0]

    def handle(_: httpx.Request) -> httpx.Response:
        reads[0] += 1
        now[0] += 1.0
        if reads[0] > 50:
            # A source with no bound would poll forever; this ends it as a failure, not a hang.
            return httpx.Response(
                409, json={"error": {"code": "run_operation.stale_fencing", "message": "x"}}
            )
        return _upstream_unreachable()

    source = _long_lived_source(handle, longest_outage_s=5.0, clock=clock)
    with pytest.raises(ApiError) as raised:
        await source.next()
    assert raised.value.code == "broker.upstream_unreachable"
    assert raised.value.status == 502
    # First failure at t=1 starts the outage; the read at t=6 is the first 5 s past it.
    assert reads[0] == 6


async def test_a_read_that_answers_restarts_the_outage_clock() -> None:
    """Two short outages are two outages, not one long one: a page in between resets the count.
    Without the reset the second outage would be raised one read in, on the first one's time."""
    now = [0.0]
    answers: list[Any] = [
        *[_upstream_unreachable()] * 4,
        {"items": []},
        *[_upstream_unreachable()] * 4,
        {"items": [{"seq": 1, "payload": {}}]},
    ]

    def handle(_: httpx.Request) -> httpx.Response:
        now[0] += 1.0
        answer = answers.pop(0)
        return answer if isinstance(answer, httpx.Response) else httpx.Response(200, json=answer)

    source = _long_lived_source(handle, longest_outage_s=5.0, clock=lambda: now[0])
    got = await source.next()
    assert got is not None and got.seq == 1


async def test_a_refusal_that_is_not_an_outage_is_raised_at_once_even_while_waiting() -> None:
    """Waiting does not soften a real answer: a stale fencing and an expired token are the box's
    exit signals and must arrive at the first read, and a page M09 could not have sent is a defect,
    not an outage. The control at the end is a 502 at the same position, which is waited out."""
    for answer, code in (
        (
            httpx.Response(
                409, json={"error": {"code": "run_operation.stale_fencing", "message": "x"}}
            ),
            "run_operation.stale_fencing",
        ),
        (
            httpx.Response(401, json={"error": {"code": "auth.unauthenticated", "message": "x"}}),
            "auth.unauthenticated",
        ),
        (httpx.Response(404, json={"detail": "Not Found"}), INPUTS_NOT_READ),
        (httpx.Response(200, json={"items": {"seq": 1}}), INPUTS_NOT_READ),
    ):
        answers: list[Any] = [answer, {"items": [{"seq": 1, "payload": {}}]}]

        def handle(_: httpx.Request, answers: list[Any] = answers) -> httpx.Response:
            got = answers.pop(0)
            return got if isinstance(got, httpx.Response) else httpx.Response(200, json=got)

        with pytest.raises(ApiError) as raised:
            await _long_lived_source(handle).next()
        assert raised.value.code == code

    control: list[Any] = [_upstream_unreachable(), {"items": [{"seq": 1, "payload": {}}]}]

    def handle_control(_: httpx.Request) -> httpx.Response:
        got = control.pop(0)
        return got if isinstance(got, httpx.Response) else httpx.Response(200, json=got)

    assert (await _long_lived_source(handle_control).next()) is not None


async def test_a_one_shot_read_that_meets_an_outage_is_raised_at_once() -> None:
    """A one-shot run reads its queue once and does not wait, so it has no wait to soften: the
    relay's 502 is raised on that read, as before."""
    source, seen = _source(_upstream_unreachable())
    with pytest.raises(ApiError) as raised:
        await source.next()
    assert raised.value.code == "broker.upstream_unreachable"
    assert len(seen) == 1
