# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The provider route the measurements run the real CLI against: no key, no network.

It speaks the provider's message protocol (streamed or not) behind the engine's real step gate, as
an ``httpx`` transport, and plays the agent from a script of turns. It keeps every request body it
was sent, which is how a measurement sees what the CLI put in front of the model: in particular,
whether a resumed session carried the earlier box's conversation.

Every token and word here is planted.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

#: A turn is chosen from the request body: it returns one content block for the answer.
Turn = Callable[[dict[str, Any]], dict[str, Any]]


def text(value: str) -> dict[str, Any]:
    return {"type": "text", "text": value}


def tool_use(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {"type": "tool_use", "id": call_id, "name": name, "input": arguments}


def _sse(model: str, block: dict[str, Any], n: int) -> bytes:
    """One streamed answer holding ``block``, with its usage in ``message_start`` (input) and
    ``message_delta`` (output), as the provider sends it."""
    if block["type"] == "tool_use":
        start = {**block, "input": {}}
        delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
        stop = "tool_use"
    else:
        start = {"type": "text", "text": ""}
        delta = {"type": "text_delta", "text": block["text"]}
        stop = "end_turn"
    events = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": f"msg_stub_{n}",
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 100 + n, "output_tokens": 1},
                },
            },
        ),
        (
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": start},
        ),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": delta}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop, "stop_sequence": None},
                "usage": {"output_tokens": 10 + n},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events).encode()


def tool_results(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Every ``tool_result`` block in a request's messages, in order."""
    return [
        part
        for message in body.get("messages", [])
        if isinstance(message.get("content"), list)
        for part in message["content"]
        if isinstance(part, dict) and part.get("type") == "tool_result"
    ]


def all_text(body: dict[str, Any]) -> str:
    """Every message of a request as one string: what the model was shown."""
    return json.dumps(body.get("messages", []), sort_keys=True)


@dataclass
class StubProvider:
    """The provider route. ``agent`` picks each answer from the request."""

    agent: Turn
    #: Every model call's request body, in order (token counts not included).
    calls: list[dict[str, Any]] = field(default_factory=list)
    #: The key each request reached the route with (must be the broker token).
    keys: list[str | None] = field(default_factory=list)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        self.keys.append(request.headers.get("x-api-key"))
        model = body.get("model", "")
        if request.url.path.endswith("/count_tokens"):
            return httpx.Response(200, json={"input_tokens": 12})
        self.calls.append(body)
        block = self.agent(body)
        n = len(self.calls)
        if body.get("stream"):
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=_sse(model, block, n)
            )
        return httpx.Response(
            200,
            json={
                "id": f"msg_stub_{n}",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [block],
                "stop_reason": "tool_use" if block["type"] == "tool_use" else "end_turn",
                "usage": {"input_tokens": 100 + n, "output_tokens": 10 + n},
            },
        )

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


class Clauses:
    """PASS/FAIL per clause, printed as each is decided, and kept for the result file."""

    def __init__(self, title: str) -> None:
        self.title = title
        self.rows: list[tuple[str, bool, str]] = []
        print(f"== {title}")

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.rows.append((name, ok, detail))
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  -- {detail}" if detail else ""))
        return ok

    def summary(self) -> int:
        failed = [name for name, ok, _ in self.rows if not ok]
        print(f"== {self.title}: {len(self.rows) - len(failed)} PASS / {len(failed)} FAIL")
        return 1 if failed else 0
