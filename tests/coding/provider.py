# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The provider route behind the step gate, for every test of the CLI-agnostic half.

This is what the gate forwards *to*: a stand-in for the broker and the provider beyond it. It is
here rather than beside a CLI's fake because nothing in it is about any CLI -- the gate serves
more than one protocol (``coding.protocols``) and this route answers in a shape every one of them
can read. It lived in the first coding engine's ``fake_cli`` until oaf-engines#21, which left the
shared half's own test kit importing a per-CLI test module: the mirror, in the tests, of the
rule ``test_the_base_half_names_no_cli`` enforces in the source.
"""

import json
from typing import Any

import httpx
from oaf_kernel.errors import error_body

__all__ = ["FAIL_FIELD", "SPEND_FIELD", "mock_provider"]

#: The body field the mock provider route reads to answer an error instead of a message.
FAIL_FIELD = "planted_fail"
#: The body field the mock route reads to answer as the broker does for a call over the run's max
#: spend (oaf-runner#73): ``403`` with the kernel error body ``broker.max_spend_reached``.
SPEND_FIELD = "planted_spend_refused"


def mock_provider(seen: list[dict[str, Any]] | None = None) -> httpx.MockTransport:
    """The provider route behind the gate: a message for every call, 500 when asked to fail, and
    the broker's own max-spend refusal when asked for it.

    ``seen`` collects each request as the route received it: the URL and the headers it carried,
    which is how a test checks what reached the broker."""

    def answer(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        if seen is not None:
            seen.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        if body.get(SPEND_FIELD):
            return httpx.Response(
                403,
                json=error_body("broker.max_spend_reached", language="en", request_id="req_x"),
            )
        if body.get(FAIL_FIELD):
            return httpx.Response(500, json={"type": "error", "error": {"type": "api_error"}})
        return httpx.Response(
            200,
            json={
                "id": "msg_planted",
                "type": "message",
                "role": "assistant",
                "model": body.get("model"),
                "content": [{"type": "text", "text": "ok"}],
                # Both namings in one answer, so the same route serves a gate reading Anthropic's
                # names and one reading the OpenAI protocol's (``coding.protocols``).
                "usage": {
                    "input_tokens": 3,
                    "output_tokens": 1,
                    "prompt_tokens": 3,
                    "completion_tokens": 1,
                },
            },
        )

    return httpx.MockTransport(answer)
