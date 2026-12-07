# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""One write whose ledger call goes unanswered is that call's error result, not a box exit.

OpenAgenticFramework#627: an assistant run died ``box_exited`` / exit 70 with "the box could not go
on: <a code this release does not name> (http=503)". That line is ``run.ledger_unreachable``:
``BoxLedger`` retried ``beginOperation`` on a 503 and gave up, for one call. The model must be told
the call's outcome is unknown and the run must go on.

As in ``test_conversation_closed``, the 503 travels the real path: the box's ``BoxClient`` reads
the platform's error body from a mock relay and ``BoxLedger`` retries and gives up as it does.
"""

import json
from typing import Any

import httpx
from oaf_box.agent.client import BoxClient
from oaf_box.agent.tokens import BoxTokens
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.providers.fake import FakeLLMProvider
from pydantic import SecretStr

from oaf_engines.harness.ledger import LEDGER_ATTEMPTS, BoxLedger
from oaf_engines.minimal.engine import LEDGER_UNREACHABLE_LINE
from tests.fixtures import API_BASE_URL, RUN_TOKEN
from tests.minimal.conftest import NoInputs, RecordingSink, answer
from tests.minimal.planted import calls, descriptor, engine, spec_for

UNAVAILABLE = {"error": {"code": "upstream.gone_quiet", "message": "no", "details": {}}}


def _unavailable_ledger(run_id: str, fencing: int) -> tuple[BoxLedger, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(503, json=UNAVAILABLE)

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


async def test_an_unanswered_begin_operation_is_a_tool_error_and_the_run_goes_on() -> None:
    publish = descriptor("tool.publish", "write_act")
    runner = FakeToolRunner([publish])
    runner.script_result("tool.publish", output={"ok": True})
    provider = FakeLLMProvider(
        [calls("tool.publish", {"agent": "a"}), answer("The platform failed; I will check.")]
    )
    spec = spec_for([publish])
    ledger, seen = _unavailable_ledger(spec.run_id, spec.fencing)
    built, _, _ = engine([provider], runner, [publish], ledger=ledger)  # type: ignore[arg-type,list-item]
    sink = RecordingSink(spec)

    outcome = await built.start(spec, sink, NoInputs(spec))

    # The control for "nothing raised": every retry really was sent and answered 503.
    assert [r.url.path for r in seen] == [f"/v1/runs/{spec.run_id}/operations"] * LEDGER_ATTEMPTS
    assert runner.calls == []
    (result,) = _tool_results(provider.requests[1].chat)
    assert result.is_error
    error = json.loads(result.content)["error"]
    assert error["code"] == "platform.unavailable"
    assert error["message"] == LEDGER_UNREACHABLE_LINE
    assert outcome.outcome == "finished"
    assert "run.engine.failed" not in sink.types
