# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Every tool call id a resumed box sends is one an OpenAI model accepts (oaf-engines#93).

A resumed box shows the approved call from M9's ledger under an id it makes up. That id was
``stored:<run id>:<step>:<item>``, 80 characters and more, and OpenAI refused the request outright:
``Invalid 'input[2].call_id': string too long. Expected a string with maximum length 64``. Anthropic
models through the same OpenRouter route accepted it, so every test and every live build that used
one passed. These tests read the request **as the OpenAI chat adapter encodes it**, because that is
the body the provider validates, and check every id on it against the rule both providers hold.
"""

import re
from typing import Any

from oaf_kernel.providers import ChatRequest
from oaf_kernel.providers.openai_chat import encode_request
from oaf_kernel.providers.types import Message, TextPart, ToolCallPart, ToolResultPart

from oaf_engines.minimal.memory import (
    for_replay,
    is_provider_call_id,
    legacy_stored_call_id,
    provider_call_id,
    stored_call_id,
)
from tests.minimal.test_finish_the_approved_call import (
    ARGS,
    WAITING,
    _digest_of,
    _finish,
    _key,
    _row,
    _settled_row,
    _show,
)

#: OpenAI's limit and Anthropic's alphabet, written out here rather than imported, so the test
#: does not pass because it shares a mistake with the code.
PROVIDER_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

#: A key of the shape M9 gives a live run: run id, step id, item.
LIVE_KEY = "run_01a21c4edcff73e980c698f9bf7234b0:stp_0123456789abcdef0123456789abcdef:0"


def _openai_ids(messages: list[Message]) -> tuple[list[str], list[str]]:
    """The call ids and result ids on the body an OpenAI-family model is sent."""
    body: dict[str, Any] = encode_request(ChatRequest(model="openai/gpt-6-luna", messages=messages))
    calls = [c["id"] for m in body["messages"] for c in m.get("tool_calls") or []]
    results = [m["tool_call_id"] for m in body["messages"] if m["role"] == "tool"]
    return calls, results


def _assert_accepted(messages: list[Message]) -> list[str]:
    calls, results = _openai_ids(messages)
    assert calls and results, "nothing to check: the body carried no tool call"
    for call_id in [*calls, *results]:
        assert PROVIDER_ID.match(call_id), f"a provider refuses this call id: {call_id!r}"
    # Each result names a call made before it, or the provider refuses the turn for that instead.
    assert set(results) <= set(calls), (calls, results)
    return calls


def test_the_old_id_is_one_openai_refuses() -> None:
    """The negative control: without it the checks below could pass on a key too short to fail."""
    assert not PROVIDER_ID.match(legacy_stored_call_id(LIVE_KEY))
    assert not PROVIDER_ID.match(legacy_stored_call_id(_key(3)))


def test_a_stored_call_id_is_accepted_and_stable() -> None:
    made = stored_call_id(LIVE_KEY)
    assert PROVIDER_ID.match(made), made
    assert is_provider_call_id(made)
    assert made == stored_call_id(LIVE_KEY), "the call and its result must carry one id"
    assert made != stored_call_id(LIVE_KEY[:-1] + "1"), "two rows must not share an id"


async def test_the_approved_call_a_resumed_box_runs_is_sent_under_an_accepted_id() -> None:
    """The path the live run took: approved, new box, the call run from M9's copy, then asked."""
    digest = _digest_of(ARGS)
    finished, _, _, _ = await _finish(
        [_row(3, digest)],
        {_key(3): {**_row(3, digest), "proposed_call": {"schema_version": 1, "input": ARGS}}},
    )
    assert isinstance(finished, list) and len(finished) == 2, finished
    sent = [Message(role="user", parts=[TextPart(text="build it")]), *finished]
    assert _assert_accepted(sent) == [stored_call_id(_key(3))]


async def test_a_settled_call_shown_from_the_ledger_is_sent_under_an_accepted_id() -> None:
    finished, _, _ = await _show("succeeded", {_key(3): _settled_row(result=WAITING)})
    assert isinstance(finished, list) and len(finished) == 2, finished
    sent = [Message(role="user", parts=[TextPart(text="build it")]), *finished]
    assert _assert_accepted(sent) == [stored_call_id(_key(3))]


def test_a_remembered_old_id_is_replayed_under_the_new_one() -> None:
    """A conversation that already holds ``stored:<key>`` can still be continued with OpenAI, and
    the old turn names the call exactly as a new box would."""
    old = legacy_stored_call_id(LIVE_KEY)
    history = [
        Message(role="assistant", parts=[ToolCallPart(id=old, name="agents.create", arguments={})]),
        Message(role="tool", parts=[ToolResultPart(tool_call_id=old, content="ok")]),
    ]
    assert _assert_accepted(for_replay(history)) == [stored_call_id(LIVE_KEY)]
    assert provider_call_id(old) == stored_call_id(LIVE_KEY)


def test_a_models_own_id_is_sent_as_it_came() -> None:
    """Only an id a provider would refuse is rewritten; the model's own is its to match."""
    own = "call_8f6833e7f5864e7a83bc86461e90c812"
    history = [
        Message(role="assistant", parts=[ToolCallPart(id=own, name="x", arguments={})]),
        Message(role="tool", parts=[ToolResultPart(tool_call_id=own, content="ok")]),
    ]
    assert _assert_accepted(for_replay(history)) == [own]


async def test_a_call_answered_under_the_new_id_is_not_repeated() -> None:
    """The dedupe reads the new spelling as well as the old (the old one has its own test)."""
    digest = _digest_of(ARGS)
    history = [
        Message(
            role="tool",
            parts=[ToolResultPart(tool_call_id=stored_call_id(_key(3)), content="ok")],
        ),
    ]
    finished, ledger, _, _ = await _finish(
        [_row(3, digest)],
        {_key(3): {**_row(3, digest), "proposed_call": {"schema_version": 1, "input": ARGS}}},
        history=history,
    )
    assert finished == [], finished
    assert ledger.intents == []


async def test_a_result_shown_under_the_new_id_is_not_shown_twice() -> None:
    new = stored_call_id(_key(3))
    history = [
        Message(role="assistant", parts=[ToolCallPart(id=new, name="x", arguments={})]),
        Message(role="tool", parts=[ToolResultPart(tool_call_id=new, content="ok")]),
    ]
    finished, ledger, _ = await _show(
        "succeeded", {_key(3): _settled_row(result=WAITING)}, history=history
    )
    assert finished == [], finished
    assert ledger.fetched == []
