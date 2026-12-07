# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A write call refused because the assistant conversation ended ends the turn, not the box.

oaf-engines#99, measured live with an onboarding run: a save that completes the person's profile
ends the onboarding conversation at once (M15, amended 2026-11-26). The model was still mid-turn
and proposed one more write. M9's gate reads the assistant's definition from M15 for every
write/act ``beginOperation``, M15 answered ``409 assistant.conversation_closed``, and the box
logged ``the box could not go on: <a code this release does not name> (http=409)`` and exited 70.
A wizard that had just succeeded showed as a failed run.

The refusal here travels the real path: the box's own ``BoxClient`` reads the platform's error
body from a mock relay and raises what it raises, and ``BoxLedger`` passes that on. A fake
ledger raising an ``ApiError`` built in this file would test an exception type chosen by the
test, which is the assumption this file exists to check.
"""

import json
from typing import Any

import httpx
from oaf_box.agent.client import BoxClient
from oaf_box.agent.tokens import BoxTokens
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.providers.fake import FakeLLMProvider
from pydantic import SecretStr

from oaf_engines.harness.ledger import BoxLedger
from oaf_engines.minimal.engine import CONVERSATION_CLOSED
from tests.fixtures import API_BASE_URL, RUN_TOKEN
from tests.minimal.conftest import NoInputs, RecordingSink, answer
from tests.minimal.planted import calls, descriptor, engine, spec_for

#: The body oaf-api sends, as the live box received it on POST /v1/runs/{run_id}/operations.
CLOSED_BODY = {
    "error": {
        "code": CONVERSATION_CLOSED,
        "message": "This conversation has ended. Start a new one.",
        "message_key": f"errors.{CONVERSATION_CLOSED}",
        "details": {},
        "request_id": "req_01a21e3f0b477ca88405d1d8c4201899",
    }
}


def _closed_ledger(run_id: str, fencing: int) -> tuple[BoxLedger, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(409, json=CLOSED_BODY)

    tokens = BoxTokens(
        run_id=run_id,
        fencing=fencing,
        run_token=SecretStr(RUN_TOKEN),
        api_url=API_BASE_URL,
        broker_url=None,
        broker_token=None,
        provider_base_url=None,
    )
    client = BoxClient(tokens, httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    return BoxLedger(client, first_poll_s=0.0, longest_poll_s=0.0), seen


def _tool_results(request: Any) -> list[Any]:
    return [p for m in request.messages if m.role == "tool" for p in m.parts]


async def test_a_write_refused_as_conversation_closed_goes_back_to_the_model() -> None:
    """The live sequence: the conversation has ended, the model proposes one more write, M9's gate
    answers 409. The call goes back as a tool error, the model answers and the turn finishes."""
    save = descriptor("tool.save", "write_act")
    runner = FakeToolRunner([save])
    runner.script_result("tool.save", output={"saved": True})
    provider = FakeLLMProvider(
        [calls("tool.save", {"goals": "RSS digest"}), answer("Your profile is saved.")]
    )
    spec = spec_for([save])
    ledger, seen = _closed_ledger(spec.run_id, spec.fencing)
    built, _, _ = engine([provider], runner, [save], ledger=ledger)  # type: ignore[arg-type,list-item]
    sink = RecordingSink(spec)

    outcome = await built.start(spec, sink, NoInputs(spec))

    # The refusal really was sent and answered: the control for "nothing raised".
    assert [r.url.path for r in seen] == [f"/v1/runs/{spec.run_id}/operations"]
    # Nothing began, so the tool never ran.
    assert runner.calls == []
    # The model was told, as a tool error carrying the code, and answered.
    second = provider.requests[1].chat
    (result,) = _tool_results(second)
    assert result.is_error
    assert json.loads(result.content)["error"]["code"] == CONVERSATION_CLOSED
    assert outcome.outcome == "finished"
    assert outcome.output == {"answer": "Your profile is saved."}
    assert sink.types[-2:] == ["run.output.produced", "run.engine.finished"]
    assert "run.engine.failed" not in sink.types
