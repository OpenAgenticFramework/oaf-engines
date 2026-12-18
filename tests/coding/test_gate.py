# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The step gate: exact paths only, a step and its ``run.llm_call.started`` before every forwarded
none past ``max_steps``, and only the pinned model.

Requests are written as raw bytes, because an HTTP client would normalise the very targets these
tests must send (``..``, ``;``, encoded separators, fragments).
"""

import asyncio
import json
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from oaf_engines.coding.gate import ModelGate, UsageReader, validated_target
from oaf_engines.minimal.limits import StepBudget
from tests.coding.provider import SPEND_FIELD, mock_provider

MODEL = "fixture-engine-chat"
UPSTREAM = "http://broker.test:8080/c/r-provider"
#: The broker token: only the gate holds it. The CLI holds its own per-box token.
TOKEN = "brk-PLANTED-7a1c0d4e9b55"
CLI_TOKEN = "cli-PLANTED-5e4d3c2b1a09f8e7d6c5b4a3"
#: The run's output-token limit in these fixtures, above the 8 a fixture body asks for.
OUTPUT_CAP = 64


class Gate:
    def __init__(self, max_steps: int = 5) -> None:
        self.seen: list[dict[str, Any]] = []
        self.markers: list[int] = []
        self.order: list[str] = []
        self.budget = StepBudget(max_steps=max_steps)

        async def on_step(n: int) -> None:
            self.markers.append(n)
            self.order.append(f"marker {n}")

        seen = self.seen
        provider = mock_provider(seen)

        class Recording(httpx.AsyncBaseTransport):
            async def handle_async_request(inner, request: httpx.Request) -> httpx.Response:
                self.order.append("sent")
                return await provider.handle_async_request(request)

        self.gate = ModelGate(
            upstream=UPSTREAM,
            model=MODEL,
            budget=self.budget,
            output_cap=OUTPUT_CAP,
            on_step=on_step,
            cli_token=SecretStr(CLI_TOKEN),
            broker_token=SecretStr(TOKEN),
            transport=Recording(),
        )

    async def __aenter__(self) -> "Gate":
        await self.gate.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.gate.close()

    async def post(
        self,
        target: str,
        model: str = MODEL,
        method: str = "POST",
        credential: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> int:
        port = int(self.gate.url.rsplit(":", 1)[1])
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        fields = {"model": model, "max_tokens": 8, "messages": [], **(extra or {})}
        body = json.dumps(fields).encode()
        head = (
            f"{method} {target} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            f"{credential if credential is not None else f'x-api-key: {CLI_TOKEN}'}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        )
        writer.write(head.encode() + body)
        await writer.drain()
        status_line = await reader.readline()
        await reader.read()
        writer.close()
        return int(status_line.split()[1])


#: Targets that must never be forwarded: each is a way a suffix match could be fooled.
BYPASSES = [
    "/v1/messages/../count",
    "/v1/messages/..%2fx",
    "/v1/%2e%2e/v1/messages",
    "/v1/%2E%2E/v1/messages",
    "/v1/messages%2fcount_tokens",
    "/v1/messages;x=1",
    "/v1/messages#frag",
    "/other/v1/messages",
    "/c/elsewhere/v1/messages",
    "/v1/messages/",
    "/v1//messages",
    "/v1/messages?route=/c/other",
    "/v1/messages\\..\\x",
    "/V1/MESSAGES",
    # An allowed path and query name, with a separator or parent hidden in the value: only the
    # refused-characters rule stops these.
    "/v1/messages?beta=%2f..%2fc%2fother",
    "/v1/messages?beta=true;x",
]


@pytest.mark.parametrize("target", BYPASSES)
async def test_a_target_that_is_not_exactly_an_allowed_path_is_refused_and_never_sent(
    target: str,
) -> None:
    async with Gate() as g:
        assert await g.post(target) == 404
        assert g.seen == [] and g.markers == [] and g.gate.calls == []
    assert validated_target(target) is None


async def test_the_forwarded_request_is_rebuilt_from_the_validated_path_and_query() -> None:
    async with Gate() as g:
        assert await g.post("/v1/messages?beta=true") == 200
        assert await g.post("/v1/messages/count_tokens") == 200
    assert [s["url"] for s in g.seen] == [
        f"{UPSTREAM}/v1/messages?beta=true",
        f"{UPSTREAM}/v1/messages/count_tokens",
    ]
    # The CLI's own token stops at the gate; the broker gets the broker token.
    assert {s["headers"]["x-api-key"] for s in g.seen} == {TOKEN}
    assert CLI_TOKEN not in json.dumps([s["headers"] for s in g.seen])


@pytest.mark.parametrize(
    "credential",
    [
        "x-api-key: not-the-cli-token",
        f"x-api-key: {TOKEN}",  # the broker token itself is not what the gate accepts
        "Authorization: Bearer nope",
        "X-Planted: nothing",
    ],
)
async def test_a_request_without_this_boxs_cli_token_is_refused_and_never_sent(
    credential: str,
) -> None:
    async with Gate() as g:
        assert await g.post("/v1/messages", credential=credential) == 401
    assert g.seen == [] and g.markers == [] and g.gate.calls == []


async def test_the_cli_token_is_accepted_as_a_bearer_token_too() -> None:
    async with Gate() as g:
        assert await g.post("/v1/messages", credential=f"Authorization: Bearer {CLI_TOKEN}") == 200
    [forwarded] = g.seen
    assert "authorization" not in forwarded["headers"]
    assert forwarded["headers"]["x-api-key"] == TOKEN


async def test_every_forwarded_model_call_takes_a_step_and_its_marker_before_it_is_sent() -> None:
    async with Gate() as g:
        for _ in range(3):
            assert await g.post("/v1/messages") == 200
        assert await g.post("/v1/messages/count_tokens") == 200
    assert g.markers == [1, 2, 3]
    assert g.order == ["marker 1", "sent", "marker 2", "sent", "marker 3", "sent", "sent"]
    assert len(g.gate.calls) == 3


async def test_no_model_call_is_sent_past_max_steps() -> None:
    async with Gate(max_steps=2) as g:
        assert [await g.post("/v1/messages") for _ in range(4)] == [200, 200, 400, 400]
        assert g.gate.limit_hit
    assert len(g.seen) == 2 and g.markers == [1, 2]


async def test_the_brokers_max_spend_refusal_is_seen_and_no_model_call_follows_it() -> None:
    """oaf-runner#73: the broker answers a call over the run's max spend ``403`` with the kernel
    error body ``broker.max_spend_reached``. The refusal reaches the CLI as the broker sent it;
    ``spend_hit`` tells the adapter, and no later model call is sent or takes a step."""
    async with Gate() as g:
        assert await g.post("/v1/messages") == 200
        assert await g.post("/v1/messages", extra={SPEND_FIELD: True}) == 403
        assert g.gate.spend_hit and not g.gate.limit_hit
        assert await g.post("/v1/messages") == 400
    assert len(g.seen) == 2 and g.markers == [1, 2]
    assert [(c.ok, c.status) for c in g.gate.calls] == [(True, 200), (False, 403)]


@pytest.mark.parametrize(
    "answer",
    [
        # A refusal from the provider behind the broker: the same status, another code.
        {"error": {"code": "broker.token_invalid", "message": "x"}},
        {"type": "error", "error": {"type": "permission_error", "message": "x"}},
        "not json",
    ],
)
async def test_a_403_that_is_not_the_spend_refusal_is_an_ordinary_failed_call(answer: Any) -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        if isinstance(answer, str):
            return httpx.Response(403, content=answer.encode())
        return httpx.Response(403, json=answer)

    gate = ModelGate(
        upstream=UPSTREAM,
        model=MODEL,
        budget=StepBudget(max_steps=3),
        output_cap=OUTPUT_CAP,
        on_step=_no_marker,
        cli_token=SecretStr(CLI_TOKEN),
        broker_token=SecretStr(TOKEN),
        transport=httpx.MockTransport(refuse),
    )
    await gate.start()
    try:
        async with httpx.AsyncClient(trust_env=False) as client:
            response = await client.post(
                f"{gate.url}/v1/messages",
                json={"model": MODEL, "max_tokens": 8},
                headers={"x-api-key": CLI_TOKEN},
            )
    finally:
        await gate.close()
    assert response.status_code == 403
    assert not gate.spend_hit
    assert [(c.ok, c.status) for c in gate.calls] == [(False, 403)]


async def _no_marker(n: int) -> None:
    return None


async def test_a_call_naming_another_model_is_refused_and_never_sent() -> None:
    async with Gate() as g:
        assert await g.post("/v1/messages", model="another-model") == 400
    assert g.gate.refused_models == ["another-model"] and g.seen == [] and g.markers == []


async def test_only_post_is_forwarded() -> None:
    async with Gate() as g:
        assert await g.post("/v1/messages", method="GET") == 404
    assert g.seen == []


async def test_a_provider_that_cannot_be_reached_is_a_failed_call_after_its_step() -> None:
    def down(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    markers: list[int] = []

    async def on_step(n: int) -> None:
        markers.append(n)

    gate = ModelGate(
        upstream=UPSTREAM,
        model=MODEL,
        budget=StepBudget(max_steps=3),
        output_cap=OUTPUT_CAP,
        on_step=on_step,
        cli_token=SecretStr(CLI_TOKEN),
        broker_token=SecretStr(TOKEN),
        transport=httpx.MockTransport(down),
    )
    await gate.start()
    try:
        async with httpx.AsyncClient(trust_env=False) as client:
            response = await client.post(
                f"{gate.url}/v1/messages",
                json={"model": MODEL, "max_tokens": 8},
                headers={"x-api-key": CLI_TOKEN},
            )
    finally:
        await gate.close()
    assert response.status_code == 502
    assert markers == [1]
    assert [(c.ok, c.status) for c in gate.calls] == [(False, 502)]
    # The refusal names the failure's type, never the request (which holds the token).
    assert TOKEN not in response.text


# --- a completed call: its time and token counts (run.llm_call.completed, P3-6a) ---------------


def _streamed(input_tokens: int, output_tokens: int) -> bytes:
    """A streamed answer: a partial output count in ``message_start``, the final one after."""
    events = [
        {
            "type": "message_start",
            "message": {"usage": {"input_tokens": input_tokens, "output_tokens": 1}},
        },
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hi"}},
        {"type": "message_delta", "usage": {"output_tokens": output_tokens}},
        {"type": "message_stop"},
    ]
    return "".join(f"event: x\ndata: {json.dumps(e)}\n\n" for e in events).encode()


async def test_a_completed_call_is_reported_once_its_answer_passed_with_the_final_counts() -> None:
    """The stream the CLI prints shows ``message_start``'s partial output count (P3-6a, S2); the
    gate reads the answer itself, so the counts it reports are the final ones. A failed call and a
    token count are not completed model calls and are not reported."""
    answers = iter(
        [
            httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=_streamed(40, 17)
            ),
            httpx.Response(500, json={"type": "error"}),
            httpx.Response(200, json={"input_tokens": 3}),
            httpx.Response(200, json={"usage": {"input_tokens": 5, "output_tokens": 6}}),
        ]
    )
    answered: list[Any] = []

    async def on_answered(call: Any) -> None:
        answered.append(call)

    async def on_step(n: int) -> None:
        return None

    gate = ModelGate(
        upstream=UPSTREAM,
        model=MODEL,
        budget=StepBudget(max_steps=5),
        output_cap=OUTPUT_CAP,
        on_step=on_step,
        cli_token=SecretStr(CLI_TOKEN),
        broker_token=SecretStr(TOKEN),
        transport=httpx.MockTransport(lambda request: next(answers)),
        on_answered=on_answered,
    )
    g = Gate()
    g.gate = gate
    async with g:
        assert await g.post("/v1/messages") == 200
        assert await g.post("/v1/messages") == 500
        assert await g.post("/v1/messages/count_tokens") == 200
        assert await g.post("/v1/messages") == 200
    assert [c.usage for c in answered] == [
        {"input_tokens": 40, "output_tokens": 17, "cached_tokens": None},
        {"input_tokens": 5, "output_tokens": 6, "cached_tokens": None},
    ]
    assert all(c.ok and c.latency_ms is not None and c.latency_ms >= 0 for c in answered)
    assert [c.ok for c in gate.calls] == [True, False, True]
    assert gate.calls[0] == answered[0] and gate.calls[2] == answered[1]


def _long_stream(input_tokens: int, output_tokens: int) -> bytes:
    """A streamed answer of more than 2 MiB: one content line over the reader's line limit, then
    many ordinary ones, and the final count only at the very end."""
    head = {"type": "message_start", "message": {"usage": {"input_tokens": input_tokens}}}
    big = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "x" * 1_500_000}}
    small = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "y" * 1000}}
    tail = {"type": "message_delta", "usage": {"output_tokens": output_tokens}}
    events = [head, big, *([small] * 1000), tail, {"type": "message_stop"}]
    return "".join(f"event: x\ndata: {json.dumps(e)}\n\n" for e in events).encode()


async def test_the_final_counts_of_a_stream_longer_than_any_buffer_are_read() -> None:
    """The counts are read as the answer passes, so a stream of more than 2 MiB still reports the
    final ``message_delta`` count, through the gate and fed in pieces of any size."""
    body = _long_stream(70, 4242)
    assert len(body) > 2 * 1024 * 1024
    expected = {"input_tokens": 70, "output_tokens": 4242, "cached_tokens": None}
    for size in (7, 4096, len(body)):
        reader = UsageReader("text/event-stream")
        for at in range(0, len(body), size):
            reader.feed(body[at : at + size])
        assert reader.usage() == expected, size

    answered: list[Any] = []

    async def on_answered(call: Any) -> None:
        answered.append(call)

    async def on_step(n: int) -> None:
        return None

    gate = ModelGate(
        upstream=UPSTREAM,
        model=MODEL,
        budget=StepBudget(max_steps=5),
        output_cap=OUTPUT_CAP,
        on_step=on_step,
        cli_token=SecretStr(CLI_TOKEN),
        broker_token=SecretStr(TOKEN),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=body
            )
        ),
        on_answered=on_answered,
    )
    g = Gate()
    g.gate = gate
    async with g:
        assert await g.post("/v1/messages") == 200
    assert [c.usage for c in answered] == [expected]


def test_a_whole_answer_cut_by_the_limit_has_unknown_counts_never_wrong_ones() -> None:
    reader = UsageReader("application/json")
    reader.feed(b'{"usage": {"input_tokens": 1, "output_tokens": 2}, "pad": "')
    assert reader.usage() is None  # not valid JSON yet: unknown
    whole = UsageReader("application/json")
    whole.feed(b'{"usage": {"input_tokens": 1, "output_tokens": 2}}')
    assert whole.usage() == {"input_tokens": 1, "output_tokens": 2, "cached_tokens": None}
