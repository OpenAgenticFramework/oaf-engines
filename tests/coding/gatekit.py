# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""One step gate, on any protocol it serves, driven over a raw socket.

Requests are written as raw bytes rather than with an HTTP client, because a client would normalise
the very targets these tests must send (``..``, ``;``, encoded separators, fragments). The gate's
own upstream is a transport the test supplies, and every call it forwards is collected in ``seen``.
"""

import asyncio
import json
from collections.abc import Callable
from typing import Any

import httpx
from pydantic import SecretStr

from oaf_engines.coding.gate import ModelGate
from oaf_engines.coding.protocols import ANTHROPIC_MESSAGES, GateProtocol
from oaf_engines.minimal.limits import StepBudget
from tests.coding.provider import mock_provider

MODEL = "fixture-engine-chat"
UPSTREAM = "http://broker.test:8080/c/r-provider"
#: The broker token: only the gate holds it. The CLI holds its own per-box token.
TOKEN = "brk-PLANTED-7a1c0d4e9b55"
CLI_TOKEN = "cli-PLANTED-5e4d3c2b1a09f8e7d6c5b4a3"
#: The run's output-token limit in these fixtures. Above the 8 a fixture body asks for, so an
#: ordinary call is forwarded, and small enough that a test can ask for more on purpose.
OUTPUT_CAP = 64


def _error_message(answer: bytes) -> str:
    """The ``error.message`` of a refusal answer, or ``""`` when it carries none. The answer here
    is headers and body together, the status line having already been read."""
    _, _, body = answer.partition(b"\r\n\r\n")
    try:
        error = json.loads(body or b"{}").get("error")
    except (ValueError, AttributeError):
        return ""
    message = error.get("message") if isinstance(error, dict) else None
    return message if isinstance(message, str) else ""


class Gate:
    """A started gate and what reached its upstream. ``answers``: a handler for the upstream in
    place of the default mock provider route."""

    def __init__(
        self,
        protocol: GateProtocol = ANTHROPIC_MESSAGES,
        max_steps: int = 5,
        answers: Callable[[httpx.Request], httpx.Response] | None = None,
        output_cap: int = OUTPUT_CAP,
        provider_kind: str | None = None,
    ) -> None:
        self.seen: list[dict[str, Any]] = []
        self.markers: list[int] = []
        self.answered: list[Any] = []
        #: The ``error.message`` of the last answer ``post`` read, or ``""``. Set on every post, so
        #: a test asserting it cannot read a message left by an earlier one.
        self.last_message: str = ""
        #: The last answer ``post`` read, headers and body, for a relayed error's own words.
        self.last_raw: str = ""
        self.budget = StepBudget(max_steps=max_steps)

        async def on_step(n: int) -> None:
            self.markers.append(n)

        async def on_answered(call: Any) -> None:
            self.answered.append(call)

        seen = self.seen
        provider = mock_provider(seen) if answers is None else None

        class Recording(httpx.AsyncBaseTransport):
            async def handle_async_request(inner, request: httpx.Request) -> httpx.Response:
                if provider is not None:
                    return await provider.handle_async_request(request)
                assert answers is not None
                seen.append(
                    {
                        "url": str(request.url),
                        "headers": dict(request.headers),
                        "body": json.loads(request.content or b"{}"),
                    }
                )
                return answers(request)

        self.protocol = protocol
        self.gate = ModelGate(
            upstream=UPSTREAM,
            model=MODEL,
            budget=self.budget,
            output_cap=output_cap,
            on_step=on_step,
            on_answered=on_answered,
            cli_token=SecretStr(CLI_TOKEN),
            broker_token=SecretStr(TOKEN),
            protocol=protocol,
            transport=Recording(),
            provider_kind=provider_kind,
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
        drop_cap: bool = False,
    ) -> int:
        """One request to the gate; answers its status, and keeps the refusal message it carried
        in ``self.last_message`` so a test can assert the words and not only the number.

        ``drop_cap`` takes the output cap out of the body **before** ``extra`` is applied, so a test
        can send a call that names none at all, or names it ``null``.
        """
        port = int(self.gate.url.rsplit(":", 1)[1])
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        # The cap under the protocol's own first name for it: ``max_tokens`` on chat and messages,
        # ``max_output_tokens`` on OpenAI's Responses API, which reads no other.
        cap = self.protocol.output_cap_fields[0][0]
        base: dict[str, Any] = {
            "model": model,
            cap: 8,
            "messages": [],
            **self.protocol.required_fields,
        }
        if drop_cap:
            del base[cap]
        fields = {**base, **(extra or {})}
        body = json.dumps(fields).encode()
        head = (
            f"{method} {target} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
            f"{credential if credential is not None else f'x-api-key: {CLI_TOKEN}'}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        )
        writer.write(head.encode() + body)
        await writer.drain()
        status_line = await reader.readline()
        rest = await reader.read()
        writer.close()
        self.last_message = _error_message(rest)
        self.last_raw = rest.decode()
        return int(status_line.split()[1])
