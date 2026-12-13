# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The step gate on **each** provider protocol it serves, and on no other.

The gate's rules belong to the harness, not to a provider, so every one of them is checked here
once per protocol rather than once for the protocol the first CLI happens to speak: a step and its
marker before every forwarded call, nothing past ``max_steps``, no model but the pinned one, the
broker's max-spend refusal, and the token counts of an answer read as it passes.

Two protocols serve today (``coding.protocols``). Each is driven on **its own** paths, and the
other protocol's path is refused on it: a gate serving one run must not quietly accept the shapes
of another, which is what a union of every protocol's paths would do.
"""

import json
from typing import Any

import httpx
import pytest
from oaf_kernel.errors import error_body

from oaf_engines.coding.gate import UsageReader
from oaf_engines.coding.protocols import (
    ANTHROPIC_MESSAGES,
    GATE_PROTOCOLS,
    OPENAI_CHAT,
    GateProtocol,
)
from tests.coding.gatekit import TOKEN, UPSTREAM, Gate

PROTOCOLS = [ANTHROPIC_MESSAGES, OPENAI_CHAT]
IDS = [p.name for p in PROTOCOLS]


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=IDS)
async def test_the_gate_serves_each_protocols_own_call_path(protocol: GateProtocol) -> None:
    """One step, its marker before the call is sent, and the request rebuilt onto the broker route
    with the broker token in place of the CLI's."""
    async with Gate(protocol) as g:
        assert await g.post(protocol.call_path) == 200
    assert [s["url"] for s in g.seen] == [f"{UPSTREAM}{protocol.call_path}"]
    assert {s["headers"]["x-api-key"] for s in g.seen} == {TOKEN}
    assert g.markers == [1] and [(c.ok, c.status) for c in g.gate.calls] == [(True, 200)]


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=IDS)
async def test_another_protocols_path_is_refused_on_this_one(protocol: GateProtocol) -> None:
    """A gate serves the protocol of its run's route and nothing else: every other protocol's
    call path is answered 404, takes no step and is never forwarded."""
    others = [p for p in PROTOCOLS if p is not protocol]
    assert others, "a single protocol cannot show this"
    async with Gate(protocol) as g:
        for other in others:
            assert await g.post(other.call_path) == 404, other.name
    assert g.seen == [] and g.markers == [] and g.gate.calls == []


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=IDS)
async def test_a_protocols_free_paths_are_forwarded_without_a_step(protocol: GateProtocol) -> None:
    """A path that counts a prompt and generates nothing takes no step (Anthropic's
    ``count_tokens``). A protocol with no such path has none, and nothing else is forwarded."""
    async with Gate(protocol) as g:
        for free in sorted(protocol.free_paths):
            assert await g.post(free) == 200, free
        assert await g.post(protocol.call_path) == 200
    assert g.markers == [1], "a free path took a step"
    assert len(g.seen) == len(protocol.free_paths) + 1
    assert len(g.gate.calls) == 1


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=IDS)
async def test_no_model_call_is_sent_past_max_steps_on_each_protocol(
    protocol: GateProtocol,
) -> None:
    async with Gate(protocol, max_steps=2) as g:
        assert [await g.post(protocol.call_path) for _ in range(4)] == [200, 200, 400, 400]
        assert g.gate.limit_hit
    assert len(g.seen) == 2 and g.markers == [1, 2]


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=IDS)
async def test_a_call_naming_another_model_is_refused_on_each_protocol(
    protocol: GateProtocol,
) -> None:
    async with Gate(protocol) as g:
        assert await g.post(protocol.call_path, model="another-model") == 400
    assert g.gate.refused_models == ["another-model"]
    assert g.seen == [] and g.markers == []


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=IDS)
async def test_the_brokers_max_spend_refusal_is_seen_on_each_protocol(
    protocol: GateProtocol,
) -> None:
    """oaf-runner#73: the refusal is the broker's own kernel error body, which is the same
    whatever protocol the call was in, so the gate reads it the same way and sends nothing after
    it."""
    refused = error_body("broker.max_spend_reached", language="en", request_id="req_x")
    answers = iter([httpx.Response(403, json=refused), httpx.Response(200, json={"usage": {}})])

    async with Gate(protocol, answers=lambda request: next(answers)) as g:
        assert await g.post(protocol.call_path) == 403
        assert g.gate.spend_hit and not g.gate.limit_hit
        assert await g.post(protocol.call_path) == 400
    assert len(g.seen) == 1 and g.markers == [1]


def _whole(protocol: GateProtocol) -> tuple[bytes, dict[str, Any]]:
    """A whole answer in the protocol's own shape, and the counts it should be read as."""
    bodies: dict[str, dict[str, Any]] = {
        "anthropic_messages": {
            "usage": {"input_tokens": 11, "output_tokens": 5, "cache_read_input_tokens": 2}
        },
        "openai_chat": {
            "usage": {
                "prompt_tokens": 11,
                "completion_tokens": 5,
                "prompt_tokens_details": {"cached_tokens": 2},
            }
        },
    }
    return json.dumps(bodies[protocol.name]).encode(), {
        "input_tokens": 11,
        "output_tokens": 5,
        "cached_tokens": 2,
    }


def _stream(protocol: GateProtocol) -> tuple[bytes, dict[str, Any]]:
    """A streamed answer in the protocol's own shape, carrying a partial output count before the
    final one, and the counts it should be read as (the final ones)."""
    events: dict[str, list[dict[str, Any]]] = {
        "anthropic_messages": [
            {
                "type": "message_start",
                "message": {"usage": {"input_tokens": 40, "output_tokens": 1}},
            },
            {"type": "content_block_delta", "delta": {"text": "hi"}},
            {"type": "message_delta", "usage": {"output_tokens": 17}},
            {"type": "message_stop"},
        ],
        "openai_chat": [
            {"choices": [{"delta": {"content": "hi"}}], "usage": None},
            {
                "choices": [],
                "usage": {
                    "prompt_tokens": 40,
                    "completion_tokens": 17,
                    "prompt_tokens_details": {"cached_tokens": 0},
                },
            },
        ],
    }
    lines = "".join(f"event: x\ndata: {json.dumps(e)}\n\n" for e in events[protocol.name])
    expected: dict[str, dict[str, Any]] = {
        "anthropic_messages": {"input_tokens": 40, "output_tokens": 17, "cached_tokens": None},
        "openai_chat": {"input_tokens": 40, "output_tokens": 17, "cached_tokens": 0},
    }
    return (lines + "data: [DONE]\n\n").encode(), expected[protocol.name]


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=IDS)
def test_the_counts_of_a_whole_answer_are_read_in_each_protocols_own_names(
    protocol: GateProtocol,
) -> None:
    body, expected = _whole(protocol)
    reader = UsageReader("application/json", protocol)
    reader.feed(body)
    assert reader.usage() == expected
    # The other protocol's names are not this protocol's: read with the wrong one, the same body
    # carries no counts at all, which is why each protocol has to be measured.
    for other in (p for p in PROTOCOLS if p is not protocol):
        wrong = UsageReader("application/json", other)
        wrong.feed(body)
        assert wrong.usage() is None, other.name


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=IDS)
def test_the_final_counts_of_a_streamed_answer_are_read_on_each_protocol(
    protocol: GateProtocol,
) -> None:
    body, expected = _stream(protocol)
    for size in (7, 4096, len(body)):
        reader = UsageReader("text/event-stream", protocol)
        for at in range(0, len(body), size):
            reader.feed(body[at : at + size])
        assert reader.usage() == expected, size


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=IDS)
async def test_a_completed_call_through_the_gate_carries_the_protocols_counts(
    protocol: GateProtocol,
) -> None:
    """The counts the gate reports for ``run.llm_call.completed`` come from the answer it relayed,
    in that protocol's names."""
    body, expected = _stream(protocol)

    def answer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body)

    async with Gate(protocol, answers=answer) as g:
        assert await g.post(protocol.call_path) == 200
    assert [c.usage for c in g.answered] == [expected]
    assert all(c.latency_ms is not None and c.latency_ms >= 0 for c in g.answered)


def test_every_protocol_the_gate_serves_is_keyed_by_its_own_name_and_has_exact_paths() -> None:
    """What ``GATE_PROTOCOLS`` promises: more than one protocol, each keyed by the name a
    ``BoxRoute`` carries, each path absolute and matched exactly, and no path shared between two
    protocols (a shared path could not be told apart)."""
    assert len(GATE_PROTOCOLS) >= 2
    seen: set[str] = set()
    for name, protocol in GATE_PROTOCOLS.items():
        assert protocol.name == name
        assert protocol.call_path not in protocol.free_paths
        for path in protocol.allowed_paths:
            assert path.startswith("/") and "?" not in path and ".." not in path
        assert not (protocol.allowed_paths & seen), name
        seen |= protocol.allowed_paths
        assert protocol.model_field, name
