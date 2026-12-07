# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``BoxLedger``: the engine's ledger calls over the box's ``BoxClient``, against a mock relay."""

import json
from typing import Any

import httpx
import pytest
from oaf_box.agent.client import BoxClient
from oaf_box.agent.tokens import BoxTokens
from oaf_kernel.contracts.m09_orchestrator import OperationIntent, OperationOutcome, ToolPin
from oaf_kernel.errors import ApiError
from pydantic import SecretStr

from oaf_engines.harness.ledger import (
    LEDGER_UNREACHABLE,
    BoxLedger,
    box_ledger,
)
from tests.fixtures import API_BASE_URL, RUN_ID, RUN_TOKEN, pinned, run_spec

PIN = ToolPin(
    package="oaf.planted",
    package_version="1.0.0",
    tool_id="tool.send",
    schema_version=1,
    identity_digest="sha256:" + "c3" * 32,
)
KEY = f"{RUN_ID}:{RUN_ID}:0"


def _intent(fencing: int = 3) -> OperationIntent:
    return OperationIntent(
        run_id=RUN_ID,
        step_id=RUN_ID,
        item_index=0,
        tool=PIN,
        fencing=fencing,
        args_digest="0" * 64,
    )


def _ledger(*answers: Any, fencing: int = 3) -> tuple[BoxLedger, list[httpx.Request]]:
    seen: list[httpx.Request] = []
    queue = list(answers)

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        answer = queue.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, httpx.Response) else httpx.Response(200, json=answer)

    tokens = BoxTokens(
        run_id=RUN_ID,
        fencing=fencing,
        run_token=SecretStr(RUN_TOKEN),
        api_url=API_BASE_URL,
        broker_url=None,
        broker_token=None,
        provider_base_url=None,
    )
    client = BoxClient(tokens, httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    return BoxLedger(client, first_poll_s=0.0, longest_poll_s=0.0), seen


def _decision(action: str = "proceed", pending: str | None = None) -> dict[str, Any]:
    return {"key": KEY, "action": action, "entry": None, "pending_action_id": pending}


def _refusal(status: int, code: str) -> httpx.Response:
    return httpx.Response(status, json={"error": {"code": code, "message": "x"}})


async def test_begin_and_complete_carry_the_claims_fencing_and_the_run_token() -> None:
    ledger, seen = _ledger(_decision(), {"key": KEY})
    decision = await ledger.begin_operation(_intent())
    assert decision.action == "proceed" and decision.key == KEY
    await ledger.complete_operation(KEY, 3, OperationOutcome(state="succeeded", result={}))
    bodies = [json.loads(r.content) for r in seen]
    assert [b["fencing"] for b in bodies] == [3, 3]
    assert bodies[0]["tool"]["tool_id"] == "tool.send"
    assert {r.headers["authorization"] for r in seen} == {f"Bearer {RUN_TOKEN}"}
    assert [r.url.path for r in seen] == [
        f"/v1/runs/{RUN_ID}/operations",
        f"/v1/runs/{RUN_ID}/operations/{KEY}",
    ]


async def test_an_intent_of_another_generation_is_refused_before_anything_is_sent() -> None:
    ledger, seen = _ledger()
    with pytest.raises(ApiError) as raised:
        await ledger.begin_operation(_intent(fencing=2))
    assert raised.value.code == "run_operation.stale_fencing"
    with pytest.raises(ApiError):
        await ledger.complete_operation(KEY, 2, OperationOutcome(state="succeeded"))
    assert seen == []


async def test_a_stale_claim_or_a_revoked_token_stops_the_box_with_the_code_main_reads() -> None:
    for status, code in ((409, "run_operation.stale_fencing"), (401, "auth.unauthenticated")):
        ledger, _ = _ledger(_refusal(status, code))
        with pytest.raises(ApiError) as raised:
            await ledger.begin_operation(_intent())
        assert raised.value.code == code


async def test_an_unreachable_api_is_retried_then_raised_never_read_as_a_decision() -> None:
    ledger, seen = _ledger(httpx.ConnectError("down"), _decision())
    assert (await ledger.begin_operation(_intent())).action == "proceed"
    assert len(seen) == 2
    ledger, seen = _ledger(*[httpx.ConnectError("down")] * 4)
    with pytest.raises(ApiError) as raised:
        await ledger.begin_operation(_intent())
    assert raised.value.code == LEDGER_UNREACHABLE
    assert len(seen) == 4


async def test_a_completion_whose_first_answer_was_lost_is_accepted_when_m09_says_it_landed() -> (
    None
):
    ledger, _ = _ledger(httpx.ReadTimeout("lost"), _refusal(409, "run_operation.already_completed"))
    await ledger.complete_operation(KEY, 3, OperationOutcome(state="succeeded"))
    # The same refusal with no earlier attempt that could have landed is a real refusal.
    ledger, _ = _ledger(_refusal(409, "run_operation.already_completed"))
    with pytest.raises(ApiError):
        await ledger.complete_operation(KEY, 3, OperationOutcome(state="succeeded"))


async def test_wait_polls_until_the_action_is_answered_and_an_outage_is_not_an_answer() -> None:
    ledger, seen = _ledger(
        {"id": "pa_1", "status": "open"},
        httpx.ConnectError("down"),
        {"id": "pa_1", "status": "approved"},
    )
    action = await ledger.wait_for_answer("pa_1")
    assert action["status"] == "approved"
    assert len(seen) == 3
    assert {r.url.path for r in seen} == {"/v1/pending-actions/pa_1"}


def test_the_default_factory_builds_a_client_from_the_spec_and_shows_no_token() -> None:
    ledger = box_ledger(run_spec(fencing=7))
    assert isinstance(ledger, BoxLedger)
    assert "fencing=7" in repr(ledger)
    assert RUN_TOKEN not in repr(ledger)


async def test_begin_operation_sends_the_proposed_call_to_the_box() -> None:
    """**The sixth place this field was dropped, and the one in this repository.**

    This line passed four fields of a six-field `OperationIntent`, so `proposed_call` went no
    further than the box however carefully the engine had built it. Every other component was
    already correct -- the kernel declared the field, M9 stored and served it, the box's client
    accepts it and its own three callers pass it -- and a live build on the fully pinned release
    still showed `proposed_call` **NULL on every ledger row**, because the assistant's calls arrive
    here and nowhere else.

    **It is asserted on the HTTP body**, not on the intent handed in. Asserting what the engine
    built is exactly what passed while this call site dropped it: the intent was always right.
    """
    import json

    from oaf_kernel.contracts.m09_orchestrator import ProposedCall, args_digest

    ledger, seen = _ledger(_decision())
    args = {"title": "Add the thing", "body": "as discussed"}
    intent = OperationIntent(
        run_id=RUN_ID,
        step_id="step-1",
        item_index=0,
        tool=pinned("files.write")[0].pin,
        fencing=3,
        args_digest=args_digest(args),
        proposed_call=ProposedCall(schema_version=1, input=args),
    )

    await ledger.begin_operation(intent)

    body = json.loads(seen[-1].content)
    assert body.get("proposed_call") is not None, "the harness still sends only the digest"
    assert body["proposed_call"] == {"schema_version": 1, "input": args}
    # The digest travels with the call it is the digest of, which is what M9 and the engine both
    # check before anything is executed.
    assert body["args_digest"] == args_digest(args)


async def test_begin_operation_omits_the_call_when_the_intent_has_none() -> None:
    """A call whose approval is off carries none, and the key is then absent rather than null.

    M9's models are `extra="forbid"`, so a key an older reader does not know is refused rather than
    ignored -- which is why the box's client omits it instead of sending null, and why this asserts
    absence rather than `is None`.
    """
    import json

    from oaf_kernel.contracts.m09_orchestrator import args_digest

    ledger, seen = _ledger(_decision())
    intent = OperationIntent(
        run_id=RUN_ID,
        step_id="step-1",
        item_index=0,
        tool=pinned("files.write")[0].pin,
        fencing=3,
        args_digest=args_digest({"title": "x"}),
    )

    await ledger.begin_operation(intent)

    assert "proposed_call" not in json.loads(seen[-1].content)
