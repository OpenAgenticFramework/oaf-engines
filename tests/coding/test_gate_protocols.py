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

import asyncio
import json
from typing import Any

import anthropic
import httpx
import httpx2
import openai
import pytest
from oaf_kernel.errors import error_body

from oaf_engines.coding.adapter import run_output_cap
from oaf_engines.coding.gate import ModelGate, UsageReader, _output_cap_words
from oaf_engines.coding.protocols import (
    ANTHROPIC_MESSAGES,
    GATE_PROTOCOLS,
    OPENAI_CHAT,
    OPENAI_RESPONSES,
    GateProtocol,
)
from tests.coding.gatekit import CLI_TOKEN, MODEL, OUTPUT_CAP, TOKEN, UPSTREAM, Gate

PROTOCOLS = [ANTHROPIC_MESSAGES, OPENAI_CHAT, OPENAI_RESPONSES]
#: Each protocol by its path: two of them share M04's route name (``OPENAI_RESPONSES``).
IDS = [p.call_path.strip("/").replace("/", "_") for p in PROTOCOLS]


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=IDS)
async def test_the_gate_serves_each_protocols_own_call_path(protocol: GateProtocol) -> None:
    """One step, its marker before the call is sent, and the request rebuilt onto the broker route
    with the broker token in place of the CLI's."""
    async with Gate(protocol) as g:
        assert await g.post(protocol.call_path) == 200
    assert [s["url"] for s in g.seen] == [f"{UPSTREAM}{protocol.call_path}"]
    assert {s["headers"]["x-api-key"] for s in g.seen} == {TOKEN}
    assert g.markers == [1] and [(c.ok, c.status) for c in g.gate.calls] == [(True, 200)]


def test_a_call_lands_on_the_path_the_provider_sdk_would_use() -> None:
    """The gate forwards its ``call_path`` onto the broker route, and the broker puts that after
    the provider's own address. Those addresses are written for the providers' SDKs, which is what
    the minimal engine uses: OpenAI's ends in ``/v1`` and Anthropic's does not. A gate that adds a
    segment of its own sends every real call to a page that does not exist."""
    route = "http://broker.test/c/r-provider"
    sent: list[str] = []

    def answer(request: httpx2.Request) -> httpx2.Response:
        sent.append(str(request.url))
        return httpx2.Response(400, json={"error": {"message": "seen"}})

    http = httpx2.Client(transport=httpx2.MockTransport(answer))
    chat = openai.OpenAI(base_url=route, api_key="k", http_client=http, max_retries=0)
    with pytest.raises(openai.BadRequestError):
        chat.chat.completions.create(model="m", messages=[])
    messages = anthropic.Anthropic(base_url=route, api_key="k", http_client=http, max_retries=0)
    with pytest.raises(anthropic.BadRequestError):
        messages.messages.create(model="m", messages=[], max_tokens=1)
    assert sent[0] == route + OPENAI_CHAT.call_path
    assert sent[1].split("?")[0] == route + ANTHROPIC_MESSAGES.call_path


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


def _key(protocol: GateProtocol) -> str:
    return "/responses" if protocol is OPENAI_RESPONSES else protocol.name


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
        "/responses": {
            "usage": {
                "input_tokens": 11,
                "output_tokens": 5,
                "input_tokens_details": {"cached_tokens": 2},
            }
        },
    }
    return json.dumps(bodies[_key(protocol)]).encode(), {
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
        "/responses": [
            {"type": "response.created", "response": {"usage": None}},
            {"type": "response.output_text.delta", "delta": "hi"},
            {
                "type": "response.completed",
                "response": {
                    "usage": {
                        "input_tokens": 40,
                        "output_tokens": 17,
                        "input_tokens_details": {"cached_tokens": 0},
                    }
                },
            },
        ],
    }
    lines = "".join(f"event: x\ndata: {json.dumps(e)}\n\n" for e in events[_key(protocol)])
    expected: dict[str, dict[str, Any]] = {
        "anthropic_messages": {"input_tokens": 40, "output_tokens": 17, "cached_tokens": None},
        "openai_chat": {"input_tokens": 40, "output_tokens": 17, "cached_tokens": 0},
        "/responses": {"input_tokens": 40, "output_tokens": 17, "cached_tokens": 0},
    }
    return (lines + "data: [DONE]\n\n").encode(), expected[_key(protocol)]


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
        if other.usage_names.input_tokens == protocol.usage_names.input_tokens:
            continue  # Anthropic's and the Responses API's names are the same words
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


# --- the Responses API's own rules ---------------------------------------------------------------

OPENCODE_RESPONSES_CALL: dict[str, Any] = {
    "input": [{"role": "user", "content": "hi"}],
    "store": False,
    "include": ["reasoning.encrypted_content"],
    "stream": True,
    "tool_choice": "auto",
    "prompt_cache_key": "ses_x",
    "tools": [{"type": "function", "name": "bash", "parameters": {"type": "object"}}],
}


async def test_the_body_opencode_sends_on_the_responses_api_is_forwarded() -> None:
    """The fields measured from the release image's CLI, 29 Dec 2026 (oaf-engines#87)."""
    async with Gate(OPENAI_RESPONSES) as g:
        assert await g.post("/responses", extra=OPENCODE_RESPONSES_CALL) == 200
    assert len(g.seen) == 1 and g.markers == [1] and g.gate.refused_bodies == []


@pytest.mark.parametrize(
    "extra",
    [
        {"background": True},
        {"previous_response_id": "resp_1"},
        {"conversation": "conv_1"},
        {"prompt": {"id": "pmpt_1"}},
        {"max_tool_calls": 3},
        {"context_management": [{"type": "compaction"}]},
        {"store": True},
        {"store": 0},
        {"tools": [{"type": "web_search"}]},
        {"tools": [{"type": "mcp", "server_url": "https://x.test", "require_approval": "never"}]},
        {"tools": [{"type": "function", "name": "bash"}, {"type": "code_interpreter"}]},
        {"tools": "web_search"},
        {"tools": [], "tool_choice": {"type": "web_search_preview"}},
        {"tool_choice": "web_search"},
        {"input": [{"type": "item_reference", "id": "msg_1"}]},
        {
            "input": [
                {"role": "user", "content": [{"type": "input_file", "file_url": "https://x.test"}]}
            ]
        },
        {"input": [{"role": "user", "content": [{"type": "input_file", "file_id": "file_1"}]}]},
        {
            "input": [
                {
                    "role": "user",
                    "content": [{"type": "input_image", "image_url": "https://x.test/a.png"}],
                }
            ]
        },
        {"input": [{"content": [{"type": "input_image", "image_url": {"url": "https://x.test"}}]}]},
    ],
    ids=[
        "background",
        "previous_response",
        "conversation",
        "stored_prompt",
        "max_tool_calls",
        "context_management",
        "store_true",
        "store_zero",
        "web_search",
        "mcp",
        "code_beside_a_function",
        "tools_not_a_list",
        "hosted_tool_choice",
        "unknown_tool_choice",
        "stored_item",
        "file_by_address",
        "stored_file",
        "image_by_address",
        "image_by_address_object",
    ],
)
async def test_a_responses_call_past_one_visible_step_is_refused(extra: dict[str, Any]) -> None:
    """A provider-run tool reaches outside the box and runs turns of its own in one step; a
    background answer is never read; stored state is not the run's to reuse. None is forwarded
    and none takes a step."""
    async with Gate(OPENAI_RESPONSES) as g:
        assert await g.post("/responses", extra={**OPENCODE_RESPONSES_CALL, **extra}) == 400
    assert g.seen == [] and g.markers == [] and len(g.gate.refused_bodies) == 1


async def test_a_responses_call_that_leaves_store_out_is_refused() -> None:
    body = {k: v for k, v in OPENCODE_RESPONSES_CALL.items() if k != "store"}
    async with Gate(OPENAI_RESPONSES) as g:
        assert await g.post("/responses", extra={**body, "store": None}) == 400
    assert g.seen == []


async def test_a_tool_whose_parameter_is_called_file_id_is_forwarded() -> None:
    """Only the conversation is walked: a user's tool server may name a parameter anything."""
    schema = {"type": "object", "properties": {"file_id": {"type": "string"}}}
    tools = [{"type": "function", "name": "fetch", "parameters": schema}]
    async with Gate(OPENAI_RESPONSES) as g:
        assert await g.post("/responses", extra={**OPENCODE_RESPONSES_CALL, "tools": tools}) == 200


async def test_an_inline_image_is_forwarded() -> None:
    image = {"type": "input_image", "image_url": "data:image/png;base64,iVBORw0KGgo="}
    call = {**OPENCODE_RESPONSES_CALL, "input": [{"role": "user", "content": [image]}]}
    async with Gate(OPENAI_RESPONSES) as g:
        assert await g.post("/responses", extra=call) == 200


async def test_a_function_tool_choice_is_forwarded() -> None:
    choice = {"type": "function", "name": "bash"}
    async with Gate(OPENAI_RESPONSES) as g:
        assert (
            await g.post("/responses", extra={**OPENCODE_RESPONSES_CALL, "tool_choice": choice})
            == 200
        )


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=IDS)
async def test_a_body_repeating_a_key_is_refused_on_every_protocol(protocol: GateProtocol) -> None:
    """The gate reads the last of two values and a provider may read the first: a cap, a store
    flag or a tool list checked on one and sent as the other. Refused before any step."""
    async with Gate(protocol) as g:
        port = int(g.gate.url.rsplit(":", 1)[1])
        cap = protocol.output_cap_fields[0][0]
        body = (f'{{"model": "{MODEL}", "{cap}": 999999, "{cap}": 8, "messages": []}}').encode()
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(
            (
                f"POST {protocol.call_path} HTTP/1.1\r\nHost: x\r\nx-api-key: {CLI_TOKEN}\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
            ).encode()
            + body
        )
        await writer.drain()
        status = (await reader.readline()).split()[1]
        writer.close()
    assert status == b"400"
    assert g.seen == [] and g.markers == []


@pytest.mark.parametrize("protocol", [ANTHROPIC_MESSAGES, OPENAI_CHAT], ids=["messages", "chat"])
def test_the_other_protocols_have_no_rules_of_their_own(protocol: GateProtocol) -> None:
    assert protocol.refusal({"background": True, "tools": [{"type": "web_search"}]}) is None


# --- one answer per step ----------------------------------------------------------------------


def test_only_a_protocol_whose_api_has_the_field_names_one() -> None:
    """``answers_field`` is data about the provider's API, not a rule of its own: the OpenAI chat
    API takes ``n``, Anthropic's messages API has no such parameter, so it names none and nothing
    is read from its bodies."""
    assert OPENAI_CHAT.answers_field == ("n",)
    assert ANTHROPIC_MESSAGES.answers_field is None
    assert OPENAI_RESPONSES.answers_field is None
    assert ANTHROPIC_MESSAGES.answers_asked({"n": 4}) is None
    assert OPENAI_CHAT.answers_asked({"n": 4}) == 4
    assert OPENAI_CHAT.answers_asked({}) is None


@pytest.mark.parametrize("asked", [2, 4, 0, -1, "1", 1.0, True, [1], {"n": 1}])
async def test_a_call_that_does_not_ask_for_exactly_one_answer_is_refused(asked: Any) -> None:
    """A model call takes one step, so it may ask for one answer. Anything else — more than one,
    none, or a value that is not a count — is refused locally: no step is taken and nothing is
    forwarded. ``n: 5`` used to be one step and five answers."""
    async with Gate(OPENAI_CHAT) as g:
        assert await g.post(OPENAI_CHAT.call_path, extra={"n": asked}) == 400
    assert g.gate.refused_answers == [asked]
    assert g.seen == [], "a call asking for more than one answer was forwarded"
    assert g.markers == [] and g.gate.calls == []


@pytest.mark.parametrize("extra", [{}, {"n": 1}, {"n": None}])
async def test_a_call_asking_for_one_answer_or_naming_none_is_forwarded(
    extra: dict[str, Any],
) -> None:
    """The control: the same gate forwards a call that asks for one answer, and one that leaves the
    field out or null (the provider's own default is one)."""
    async with Gate(OPENAI_CHAT) as g:
        assert await g.post(OPENAI_CHAT.call_path, extra=extra) == 200
    assert g.gate.refused_answers == []
    assert len(g.seen) == 1 and g.markers == [1]


#: Every (protocol, field) pair the gate must enforce the run's output cap at, derived from the
#: protocols themselves rather than typed out: a field added to ``output_cap_fields`` later is
#: covered here without anybody remembering to add a case.
#: What each protocol MUST declare as an output cap field, typed out rather than derived. The
#: parametrised cases below are generated from ``output_cap_fields``, so a field REMOVED from that
#: declaration takes its own test case away with it and the suite stays green while the bypass
#: re-opens -- a derived case cannot witness its own deletion. This literal is what goes red.
DECLARED_CAP_FIELDS = {
    "anthropic_messages": {("max_tokens",)},
    "openai_chat": {("max_tokens",), ("max_completion_tokens",)},
    "/responses": {("max_output_tokens",)},
}


def test_every_protocol_still_declares_the_cap_fields_it_must() -> None:
    """The declaration itself, against a hand-written expectation. Removing
    ``max_completion_tokens`` from ``OPENAI_CHAT`` deletes the parametrised case that would have
    caught it, so without this the whole suite passes while a caller sending that spelling walks
    past the cap."""
    assert {_key(p): set(p.output_cap_fields) for p in PROTOCOLS} == DECLARED_CAP_FIELDS


CAP_FIELDS = [(p, f) for p in PROTOCOLS for f in p.output_cap_fields]
CAP_IDS = [f"{_key(p)}:{'.'.join(f)}" for p, f in CAP_FIELDS]


@pytest.mark.parametrize(("protocol", "field"), CAP_FIELDS, ids=CAP_IDS)
async def test_a_call_over_the_runs_output_cap_is_refused_at_every_field(
    protocol: GateProtocol, field: tuple[str, ...]
) -> None:
    """A call may ask for at most the run's output-token limit, at **every** field this protocol's
    API honours as a cap -- the gate forwards the request body byte for byte, so a field it does
    not read reaches the provider and is honoured there. OpenAI accepts two spellings, so a guard
    reading only ``max_tokens`` is bypassed by sending ``max_completion_tokens``.

    This proves the gate enforces the cap at every field the protocol **declares**. That the
    declaration names every field the provider honours is a separate claim, answered by reading
    each provider's API rather than by this suite.
    """
    asked = OUTPUT_CAP + 1
    async with Gate(protocol) as g:
        # A good call first, so the "nothing was forwarded" assertion below is about this guard
        # and not about an upstream that was never reached.
        assert await g.post(protocol.call_path) == 200
        assert await g.post(protocol.call_path, extra={field[0]: asked}) == 400
    # refused_output_caps, not the status: a wrong model, an n of five and an over-cap call all
    # answer 400 invalid_request_error, so the code alone cannot say which rule refused.
    assert g.gate.refused_output_caps == [asked]
    assert len(g.seen) == 1, "a call over the run's output cap was forwarded"
    assert g.markers == [1] and len(g.gate.calls) == 1


@pytest.mark.parametrize("asked", [OUTPUT_CAP + 1, OUTPUT_CAP * 100])
async def test_an_output_cap_over_the_runs_is_refused(asked: int) -> None:
    """A number the gate reads perfectly well and will not allow. Separate from the test below
    because the cause is different: this one is a count the gate understands and rejects, that one
    is a value it cannot read at all. They were one test, and its name claimed only the second."""
    async with Gate(OPENAI_CHAT) as g:
        assert await g.post(OPENAI_CHAT.call_path) == 200
        assert await g.post(OPENAI_CHAT.call_path, extra={"max_tokens": asked}) == 400
    assert g.gate.refused_output_caps == [asked]
    assert len(g.seen) == 1


@pytest.mark.parametrize("asked", ["64", 64.0, True, {"n": 64}, [64]])
async def test_an_output_cap_the_gate_cannot_read_as_a_count_is_refused(asked: Any) -> None:
    """Anything that is not a whole number: a string, a float, a ``bool`` (which Python counts as an
    ``int`` and no provider reads as a token count), an object, a list. Every value here is WITHIN
    the cap if coerced, so the refusal cannot be the over-cap rule wearing this test's name.

    The gate does not coerce one -- it cannot, because the body it could not read is forwarded byte
    for byte and read by the provider anyway, so "I cannot tell what this asks for" has to refuse.
    """
    async with Gate(OPENAI_CHAT) as g:
        assert await g.post(OPENAI_CHAT.call_path) == 200
        assert await g.post(OPENAI_CHAT.call_path, extra={"max_tokens": asked}) == 400
    assert g.gate.refused_output_caps == [asked]
    assert len(g.seen) == 1 and g.markers == [1]


@pytest.mark.parametrize("asked", [0, -1])
async def test_a_non_positive_output_cap_is_refused(asked: int) -> None:
    """Zero and negative output caps are rejected at the gate rather than forwarded to the
    provider."""
    async with Gate(OPENAI_CHAT) as g:
        assert await g.post(OPENAI_CHAT.call_path) == 200
        assert await g.post(OPENAI_CHAT.call_path, extra={"max_tokens": asked}) == 400
    assert g.gate.refused_output_caps == [asked]
    assert len(g.seen) == 1 and g.markers == [1]


@pytest.mark.parametrize("asked", [1, OUTPUT_CAP - 1, OUTPUT_CAP])
async def test_a_call_at_or_under_the_runs_output_cap_is_forwarded(asked: Any) -> None:
    """The control, and it asserts what a success produces rather than the absence of an error: the
    call reaches the upstream, takes its step and is recorded. The cap itself is allowed -- the
    limit is what a call may ask for, not one less.
    """
    async with Gate(OPENAI_CHAT) as g:
        assert await g.post(OPENAI_CHAT.call_path, extra={"max_tokens": asked}) == 200
    assert g.gate.refused_output_caps == []
    assert len(g.seen) == 1 and g.markers == [1]
    assert g.seen[0]["body"]["max_tokens"] == asked


@pytest.mark.parametrize("asked", [1, OUTPUT_CAP])
async def test_a_valid_max_completion_tokens_alone_is_forwarded(asked: int) -> None:
    """OpenAI's newer cap spelling is accepted on its own when within the run's cap."""
    async with Gate(OPENAI_CHAT) as g:
        assert (
            await g.post(
                OPENAI_CHAT.call_path,
                extra={"max_completion_tokens": asked},
                drop_cap=True,
            )
            == 200
        )
    assert g.gate.refused_output_caps == []
    assert len(g.seen) == 1 and g.markers == [1]
    assert g.seen[0]["body"]["max_completion_tokens"] == asked
    assert "max_tokens" not in g.seen[0]["body"]


@pytest.mark.parametrize(
    "body",
    [
        {"max_tokens": 8, "max_completion_tokens": None},
        {"max_tokens": None, "max_completion_tokens": 8},
    ],
    ids=["max_completion_tokens_null", "max_tokens_null"],
)
async def test_an_explicit_null_cap_alongside_a_valid_cap_is_refused(
    body: dict[str, Any],
) -> None:
    """An explicit ``null`` at one declared cap field must not be dropped when another field
    carries a valid number."""
    async with Gate(OPENAI_CHAT) as g:
        assert await g.post(OPENAI_CHAT.call_path) == 200
        assert await g.post(OPENAI_CHAT.call_path, extra=body, drop_cap=True) == 400
    assert g.gate.refused_output_caps == [None]
    assert len(g.seen) == 1 and g.markers == [1]


@pytest.mark.parametrize(
    ("agent_cap", "cli_ceiling", "expected"),
    [
        (1024, 32_000, 1024),
        (64_000, 32_000, 64_000),
        (None, 32_000, 32_000),
    ],
    ids=["below_ceiling", "above_ceiling", "absent"],
)
def test_run_output_cap_uses_agent_cap_when_present_else_cli_ceiling(
    agent_cap: int | None, cli_ceiling: int, expected: int
) -> None:
    """The agent's own cap wins whether it is below or above the CLI ceiling; the ceiling only
    applies when the agent declared no cap."""
    assert run_output_cap(agent_cap, cli_ceiling) == expected


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=IDS)
@pytest.mark.parametrize("body", [{}], ids=["absent"])
async def test_a_call_naming_no_output_cap_at_all_is_refused(
    protocol: GateProtocol, body: dict[str, Any]
) -> None:
    """Leaving the field out reaches the same unbounded answer as setting it high, because the
    provider then applies **its own** default rather than the run's. So it is refused, for a
    different reason and in different words from an over-cap call.

    Naming the field ``null`` is refused too and is NOT this test: since #62 an explicit ``null``
    is a field the body carries, so it reaches the cap refusal rather than this one, and it is
    held by ``test_an_explicit_null_cap_is_refused_in_its_own_words`` below. This test was
    parametrised over both and passed either way, because both answer 400 and both record
    ``None`` -- so neither the number nor the record distinguished them, and only the words do.

    Measured against opencode 1.19.6: every call it makes carries ``max_tokens``, the agent's own
    cap or its ceiling of 32000 when the agent declared none, so this refusal is not on engine A's
    path. It bounds a call the agent's shell posted to the gate itself.
    """
    async with Gate(protocol) as g:
        assert await g.post(protocol.call_path) == 200
        assert await g.post(protocol.call_path, extra=body, drop_cap=True) == 400
    assert g.gate.refused_output_caps == [None]
    assert len(g.seen) == 1, "a call naming no output cap was forwarded"
    assert g.markers == [1] and len(g.gate.calls) == 1


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=IDS)
async def test_an_explicit_null_cap_is_refused_in_its_own_words(protocol: GateProtocol) -> None:
    """``{"max_tokens": null}`` is refused, and the answer says the body named a cap as ``null``
    rather than that it asked for more than the limit, which is the opposite of what it did.

    Split out of ``test_a_call_naming_no_output_cap_at_all_is_refused``, which carried this body as
    a parameter: #62 moved it to the cap refusal, both refusals answer 400 and both record
    ``None``, so that test went on passing while the words it asserts in prose stopped being true.
    """
    async with Gate(protocol) as g:
        assert await g.post(protocol.call_path) == 200
        cap = protocol.output_cap_fields[0][0]
        assert await g.post(protocol.call_path, extra={cap: None}, drop_cap=True) == 400
        assert "named a cap as null" in g.last_message
        assert "asked for more" not in g.last_message
    assert g.gate.refused_output_caps == [None]
    assert len(g.seen) == 1, "a call naming a null output cap was forwarded"


@pytest.mark.parametrize("asked", [0, -1])
async def test_a_non_positive_cap_is_refused_in_its_own_words(asked: int) -> None:
    """A cap of ``0`` or below asks for fewer tokens than exist, not more than the limit."""
    async with Gate(OPENAI_CHAT) as g:
        assert await g.post(OPENAI_CHAT.call_path) == 200
        assert await g.post(OPENAI_CHAT.call_path, extra={"max_tokens": asked}) == 400
        assert "at least one output token" in g.last_message
        assert "asked for more" not in g.last_message
    assert g.gate.refused_output_caps == [asked]
    assert len(g.seen) == 1, "a call naming a non-positive output cap was forwarded"


async def test_an_over_cap_call_still_says_it_asked_for_more() -> None:
    """The control for the three tests above: the one case that really did ask for too much still
    answers in the original words, so the new wording has not replaced it everywhere."""
    async with Gate(OPENAI_CHAT) as g:
        assert await g.post(OPENAI_CHAT.call_path) == 200
        assert await g.post(OPENAI_CHAT.call_path, extra={"max_tokens": OUTPUT_CAP + 1}) == 400
        assert "asked for more" in g.last_message


async def test_a_call_naming_no_cap_field_says_it_named_none() -> None:
    """And the fourth answer stays its own: a body with no cap field is told it named none."""
    async with Gate(OPENAI_CHAT) as g:
        assert await g.post(OPENAI_CHAT.call_path) == 200
        assert await g.post(OPENAI_CHAT.call_path, drop_cap=True) == 400
        assert "named none" in g.last_message


@pytest.mark.parametrize(
    ("value", "says"),
    [
        (None, "named a cap as null"),
        ("8", "not one"),
        (8.0, "not one"),
        (True, "not one"),
        (0, "at least one output token"),
        (-1, "at least one output token"),
        (OUTPUT_CAP + 1, "asked for more"),
    ],
    ids=["null", "string", "float", "bool", "zero", "negative", "over_cap"],
)
def test_output_cap_words_answers_each_refusal_in_its_own_words(value: Any, says: str) -> None:
    """Every branch of the wording, including the ones a request body cannot easily carry through
    the gate. ``True`` is here because Python counts a ``bool`` as an ``int``."""
    assert says in _output_cap_words(value)


def test_output_cap_words_tells_the_four_reasons_apart() -> None:
    """The point of the function: no two reasons answer in the same words. A single message for
    all four is what this replaced, and it described only one of them."""
    said = [_output_cap_words(v) for v in (None, "8", 0, OUTPUT_CAP + 1)]
    assert len(set(said)) == 4, said


async def test_the_same_call_is_forwarded_once_the_gates_cap_admits_it() -> None:
    """A contrast control: with the gate's cap set high enough, the very call the tests above
    refuse is forwarded. That is what shows those refusals come from the cap rule rather than from
    the model or ``n`` rules, which answer the same status.

    It does NOT show the guard is load-bearing, and it used to be named as though it did: the
    call here is under the configured cap, so a gate with no cap check at all forwards it too and
    THIS test stays green. The rest of the file is not blind to that -- measured, neutering the
    guard reddens ten tests here -- so it is only this control that cannot witness the absence."""
    async with Gate(OPENAI_CHAT, output_cap=OUTPUT_CAP * 1000) as g:
        assert await g.post(OPENAI_CHAT.call_path, extra={"max_tokens": OUTPUT_CAP + 1}) == 200
    assert g.gate.refused_output_caps == []
    assert len(g.seen) == 1


async def test_the_same_body_is_forwarded_on_a_protocol_that_has_no_such_field() -> None:
    """``n`` means nothing to the Anthropic messages API, so a body carrying it is forwarded there
    rather than refused: the rule is read from the protocol, never guessed from a field name."""
    async with Gate(ANTHROPIC_MESSAGES) as g:
        assert await g.post(ANTHROPIC_MESSAGES.call_path, extra={"n": 4}) == 200
    assert g.gate.refused_answers == [] and len(g.seen) == 1 and g.markers == [1]


async def test_the_one_answer_check_fails_without_the_gates_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mutation beside the check above: with the one place that holds the rule taken away, the
    call is forwarded and takes a step, which is what the refusal test would then be blind to."""
    monkeypatch.setattr(ModelGate, "_answers_allowed", lambda self, asked: True)
    async with Gate(OPENAI_CHAT) as g:
        assert await g.post(OPENAI_CHAT.call_path, extra={"n": 5}) == 200
    assert len(g.seen) == 1 and g.markers == [1]


# --- the cap under the name the provider takes (oaf-engines#74) ---------------------------------


async def test_an_openai_provider_gets_the_cap_as_max_completion_tokens_only() -> None:
    """Measured on the hosted site, 24 Dec: OpenAI's gpt-5.4 refuses ``max_tokens`` ("Use
    'max_completion_tokens' instead") and every coding run on it failed. The value is the one the
    CLI asked for and the rest of the body is untouched."""
    async with Gate(OPENAI_CHAT, provider_kind="openai") as g:
        assert (
            await g.post(OPENAI_CHAT.call_path, extra={"max_tokens": 32, "temperature": 0.5}) == 200
        )
    sent = g.seen[0]["body"]
    assert "max_tokens" not in sent
    assert sent["max_completion_tokens"] == 32
    assert sent["temperature"] == 0.5 and sent["model"] and sent["messages"] == []


async def test_an_openai_call_naming_both_caps_keeps_the_smaller_under_the_new_name() -> None:
    async with Gate(OPENAI_CHAT, provider_kind="openai") as g:
        extra = {"max_tokens": 40, "max_completion_tokens": 20}
        assert await g.post(OPENAI_CHAT.call_path, extra=extra) == 200
    sent = g.seen[0]["body"]
    assert "max_tokens" not in sent and sent["max_completion_tokens"] == 20


@pytest.mark.parametrize("kind", ["openrouter", "ollama", "openai_compatible", None])
async def test_other_providers_on_the_chat_protocol_get_the_body_as_sent(kind: Any) -> None:
    """OpenRouter and local servers take ``max_tokens``; a route with no kind (a spec from an
    older orchestrator) is forwarded as the CLI sent it, as before."""
    async with Gate(OPENAI_CHAT, provider_kind=kind) as g:
        assert await g.post(OPENAI_CHAT.call_path, extra={"max_tokens": 32}) == 200
    sent = g.seen[0]["body"]
    assert sent["max_tokens"] == 32 and "max_completion_tokens" not in sent


async def test_an_over_cap_call_to_openai_is_still_refused_before_any_rename() -> None:
    async with Gate(OPENAI_CHAT, provider_kind="openai") as g:
        assert await g.post(OPENAI_CHAT.call_path, extra={"max_tokens": OUTPUT_CAP + 1}) == 400
    assert g.seen == [] and g.gate.refused_output_caps == [OUTPUT_CAP + 1]


async def test_the_messages_protocol_keeps_max_tokens_whatever_the_kind() -> None:
    """``max_tokens`` is the messages API's only spelling; the rename belongs to the chat one."""
    async with Gate(ANTHROPIC_MESSAGES, provider_kind="openai") as g:
        assert await g.post(ANTHROPIC_MESSAGES.call_path, extra={"max_tokens": 32}) == 200
    assert g.seen[0]["body"]["max_tokens"] == 32


# --- tools beside reasoning (oaf-engines#74) ----------------------------------------------------

#: OpenAI's words, as gpt-5.4 answered a coding run on the hosted site on 25 Dec 2026.
REASONING_REFUSED = (
    "On this model, function tools conflict with the requested 'reasoning_effort' in Chat "
    "Completions. To disable reasoning in Chat, set 'reasoning_effort' to 'none'. For reasoning "
    "across tool turns, check whether /v1/responses supports your model and settings."
)
#: gpt-6.2-sol's words for the same refusal, on the hosted site on 29 Dec 2026 (#87): no value to
#: send instead, and "default" in place of "requested".
REASONING_REFUSED_DEFAULT = (
    "On this model, function tools conflict with the default 'reasoning_effort' in Chat "
    "Completions. For reasoning across tool turns, check whether /v1/responses supports your "
    "model and settings."
)
TOOLS = [{"type": "function", "function": {"name": "bash"}}]
#: What opencode sends for a ``gpt-5`` model.
REASONING_CALL = {"tools": TOOLS, "reasoning_effort": "medium"}


def _refused(message: str, status: int = 400) -> httpx.Response:
    return httpx.Response(status, json={"error": {"message": message, "code": None}})


def _openai(request: httpx.Request) -> httpx.Response:
    """OpenAI's rule: tools go only with reasoning said to be off."""
    body = json.loads(request.content)
    if body.get("tools") and body.get("reasoning_effort") != "none":
        return _refused(REASONING_REFUSED)
    return httpx.Response(200, json={"usage": {"prompt_tokens": 3, "completion_tokens": 2}})


@pytest.mark.parametrize("asked", [REASONING_CALL, {"tools": TOOLS}], ids=["medium", "unsaid"])
async def test_a_call_refused_for_reasoning_beside_tools_is_sent_again_with_it_off(
    asked: dict[str, Any],
) -> None:
    """One step and one call for the pair, and the CLI sees only the answer. A model may also
    reason by default, so a call that names no effort is answered the same way."""
    async with Gate(OPENAI_CHAT, answers=_openai, provider_kind="openai") as g:
        assert await g.post(OPENAI_CHAT.call_path, extra=asked) == 200
    first, second = (s["body"] for s in g.seen)
    assert first.get("reasoning_effort") == asked.get("reasoning_effort")
    assert second == {**first, "reasoning_effort": "none"}
    assert second["max_completion_tokens"] == 8 and "max_tokens" not in second
    assert g.seen[1]["headers"]["x-api-key"] == TOKEN
    assert g.markers == [1] and [(c.ok, c.status) for c in g.gate.calls] == [(True, 200)]
    assert [c.usage["output_tokens"] for c in g.answered] == [2]


async def test_the_refusal_without_a_value_to_send_is_retried_too() -> None:
    """#87: a newer model says tools conflict with its default effort and names no value, and the
    call is still sent again with reasoning off."""

    def answers(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body.get("tools") and body.get("reasoning_effort") != "none":
            return _refused(REASONING_REFUSED_DEFAULT)
        return httpx.Response(200, json={"usage": {"prompt_tokens": 3, "completion_tokens": 2}})

    async with Gate(OPENAI_CHAT, answers=answers, provider_kind="openai") as g:
        assert await g.post(OPENAI_CHAT.call_path, extra={"tools": TOOLS}) == 200
    first, second = (s["body"] for s in g.seen)
    assert "reasoning_effort" not in first
    assert second == {**first, "reasoning_effort": "none"}
    assert [(c.ok, c.status) for c in g.gate.calls] == [(True, 200)]


async def test_after_one_refusal_the_runs_later_tool_calls_go_with_reasoning_off() -> None:
    """A call without tools was never the problem, so it keeps what the CLI asked for."""
    async with Gate(OPENAI_CHAT, answers=_openai) as g:
        for extra in (REASONING_CALL, REASONING_CALL, {"reasoning_effort": "medium"}):
            assert await g.post(OPENAI_CHAT.call_path, extra=extra) == 200
    assert [s["body"]["reasoning_effort"] for s in g.seen] == ["medium", "none", "none", "medium"]
    assert g.markers == [1, 2, 3]


@pytest.mark.parametrize(
    ("status", "message", "extra"),
    [
        (400, "Unsupported parameter: 'reasoning_effort'.", REASONING_CALL),
        (400, "the context is too long", REASONING_CALL),
        (
            400,
            "Unsupported value: 'reasoning_effort' does not support 'medium' with this model. "
            "Supported values are: 'none' and 'low'.",
            REASONING_CALL,
        ),
        (429, REASONING_REFUSED, REASONING_CALL),
        (400, REASONING_REFUSED, {"reasoning_effort": "medium"}),
        (400, REASONING_REFUSED, {**REASONING_CALL, "reasoning_effort": "none"}),
    ],
    ids=["field_unknown", "another_400", "effort_refused", "not_a_400", "no_tools", "off_already"],
)
async def test_any_other_refusal_reaches_the_cli_as_it_came(
    status: int, message: str, extra: dict[str, Any]
) -> None:
    async with Gate(OPENAI_CHAT, answers=lambda _: _refused(message, status)) as g:
        assert await g.post(OPENAI_CHAT.call_path, extra=extra) == status
        assert message in g.last_raw
        assert not g.gate.reasoning_refused
    assert len(g.seen) == 1 and g.markers == [1]


async def test_a_second_refusal_is_relayed_and_not_tried_again() -> None:
    async with Gate(OPENAI_CHAT, answers=lambda _: _refused(REASONING_REFUSED)) as g:
        assert await g.post(OPENAI_CHAT.call_path, extra=REASONING_CALL) == 400
        assert REASONING_REFUSED in g.last_raw
        assert not g.gate.reasoning_refused, "off was never shown to work"
    assert len(g.seen) == 2 and g.markers == [1]
    assert [(c.ok, c.status) for c in g.gate.calls] == [(False, 400)]


async def test_a_later_failure_does_not_turn_reasoning_back_on() -> None:
    """Two calls in flight are both refused and both sent again. One is answered and the other
    fails for its own reason: what the first one showed still stands."""
    both, gone = asyncio.Barrier(2), asyncio.Event()
    resent: list[int] = []

    async def answer(request: httpx.Request) -> httpx.Response:
        if json.loads(request.content)["reasoning_effort"] == "medium":
            await both.wait()  # neither is refused until both are in flight
            return _refused(REASONING_REFUSED)
        resent.append(1)
        if len(resent) == 1:
            return httpx.Response(200, json={"usage": {}})
        await gone.wait()
        return _refused("slow down", 429)

    async with Gate(OPENAI_CHAT) as g:
        await g.gate._http.aclose()
        g.gate._http = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        calls = [
            asyncio.create_task(g.post(OPENAI_CHAT.call_path, extra=REASONING_CALL))
            for _ in range(2)
        ]
        await asyncio.wait(calls, return_when=asyncio.FIRST_COMPLETED)
        gone.set()
        assert sorted(await asyncio.gather(*calls)) == [200, 429]
        assert g.gate.reasoning_refused


async def test_the_older_wording_of_the_refusal_counts_too() -> None:
    """The kernel's chat adapter met these words on gpt-5.6 models."""
    older = (
        "Function tools with reasoning_effort are not supported for this model in "
        "/v1/chat/completions. Please set reasoning_effort to 'none'."
    )
    answers = iter([_refused(older), httpx.Response(200, json={"usage": {}})])
    async with Gate(OPENAI_CHAT, answers=lambda _: next(answers)) as g:
        assert await g.post(OPENAI_CHAT.call_path, extra=REASONING_CALL) == 200
    assert len(g.seen) == 2


async def test_a_provider_that_takes_reasoning_beside_tools_keeps_it() -> None:
    """OpenRouter takes both, so the call is sent once, as the CLI wrote it."""
    async with Gate(OPENAI_CHAT, provider_kind="openrouter") as g:
        assert await g.post(OPENAI_CHAT.call_path, extra=REASONING_CALL) == 200
    assert [s["body"]["reasoning_effort"] for s in g.seen] == ["medium"]


async def test_the_messages_protocol_never_sends_the_field() -> None:
    async with Gate(ANTHROPIC_MESSAGES, answers=lambda _: _refused(REASONING_REFUSED)) as g:
        assert await g.post(ANTHROPIC_MESSAGES.call_path, extra={"tools": TOOLS}) == 400
    assert len(g.seen) == 1 and "reasoning_effort" not in g.seen[0]["body"]
