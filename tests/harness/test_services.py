# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``BoxServices``: memory, knowledge and child runs over the API relay under the run token."""

import json
from typing import Any

import httpx
import pytest
from oaf_box.agent.client import BoxClient
from oaf_box.agent.tokens import BoxTokens
from oaf_kernel.contracts.m07_engines import MemoryBinding, SnapshotRef
from oaf_kernel.contracts.m09_orchestrator import DefinitionRef, ParentLink, StartRunRequest
from oaf_kernel.errors import ApiError
from oaf_kernel.providers import Message, TextPart, ToolCallPart
from pydantic import SecretStr

from oaf_engines.harness.services import APPEND_BATCH, BoxServices

RUN = "run_0190c0de000070008000000000000011"
THREAD = "thr_0190c0de00007000800000000000006a"
TOKEN = "run-PLANTED-3f28c6e5aa71"
BINDING = MemoryBinding(kind="agent_thread", thread_id=THREAD)


def _services(
    handler: Any, workspace: str | None = None
) -> tuple[BoxServices, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    tokens = BoxTokens(
        run_id=RUN,
        fencing=3,
        run_token=SecretStr(TOKEN),
        api_url="http://api.test",
        broker_url=None,
        broker_token=None,
        provider_base_url=None,
    )
    client = BoxClient(tokens, httpx.AsyncClient(transport=httpx.MockTransport(record)))
    return BoxServices(client, workspace_path=workspace, first_poll_s=0, longest_poll_s=0), seen


def _stored(seq: int, message: Message) -> dict[str, Any]:
    return {
        "seq": seq,
        "role": message.role,
        "text": "",
        "parts": [p.model_dump(mode="json") for p in message.parts],
        "run_id": RUN,
        "created_at": "2026-11-19T00:00:00Z",
    }


async def test_memory_is_read_page_by_page_and_written_in_batches():
    call = Message(
        role="assistant", parts=[ToolCallPart(id="c1", name="tool.lookup", arguments={})]
    )
    pages = {
        None: {"items": [_stored(1, call)], "next_cursor": "p2"},
        "p2": {"items": [_stored(2, Message(role="user", parts=[TextPart(text="hi")]))]},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {TOKEN}"
        assert request.url.path == f"/v1/threads/{THREAD}/messages"
        if request.method == "GET":
            return httpx.Response(200, json=pages[request.url.params.get("cursor")])
        return httpx.Response(204)

    services, seen = _services(handler)
    loaded = await services.load_memory(BINDING)
    assert [m.role for m in loaded] == ["assistant", "user"]
    assert isinstance(loaded[0].parts[0], ToolCallPart)

    many = [Message(role="user", parts=[TextPart(text=str(n))]) for n in range(APPEND_BATCH + 1)]
    await services.append_memory(BINDING, many)
    posts = [json.loads(r.content) for r in seen if r.method == "POST"]
    assert [len(p["messages"]) for p in posts] == [APPEND_BATCH, 1]


CONVERSATION = "asc_0190c0de0000700080000000000000aa"


async def test_the_assistant_conversation_is_read_and_written_through_m15():
    """The meta assistant's memory (M15 section 3): ``listAssistantTurns`` page by page, each turn
    carrying its message, and ``appendAssistantTurns`` with ``turns`` in batches."""
    binding = MemoryBinding(kind="assistant_conversation", conversation_id=CONVERSATION)
    said = Message(role="user", parts=[TextPart(text="Build a webhook triage")])
    pages = {
        None: {
            "items": [
                {
                    "id": "atn_1",
                    "conversation_id": CONVERSATION,
                    "seq": 1,
                    "run_id": RUN,
                    "message": said.model_dump(mode="json"),
                    "created_at": "2026-11-19T00:00:00Z",
                }
            ],
            "next_cursor": None,
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {TOKEN}"
        assert request.url.path == f"/v1/assistant/conversations/{CONVERSATION}/turns"
        if request.method == "GET":
            return httpx.Response(200, json=pages[request.url.params.get("cursor")])
        return httpx.Response(204)

    services, seen = _services(handler)
    assert await services.load_memory(binding) == [said]
    many = [Message(role="user", parts=[TextPart(text=str(n))]) for n in range(APPEND_BATCH + 1)]
    await services.append_memory(binding, many)
    posts = [json.loads(r.content) for r in seen if r.method == "POST"]
    assert [list(p) for p in posts] == [["turns"], ["turns"]]
    assert [len(p["turns"]) for p in posts] == [APPEND_BATCH, 1]
    assert not any("/threads/" in str(r.url) for r in seen)


async def test_a_binding_with_no_memory_is_refused_not_skipped():
    services, seen = _services(lambda r: httpx.Response(500))
    with pytest.raises(ApiError) as refused:
        await services.load_memory(MemoryBinding())
    assert refused.value.code == "engine.setting_unsupported" and seen == []


async def test_search_sends_the_query_and_reads_the_result():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/knowledge-sets/kset_1/search"
        assert json.loads(request.content) == {"query": "refunds", "top_k": 8, "token_budget": 400}
        return httpx.Response(
            200, json={"chunks": [], "text_only": True, "reason": "no_embedding_model"}
        )

    services, _ = _services(handler)
    result = await services.search_knowledge("kset_1", "refunds", 8, 400)
    assert result.text_only and result.reason == "no_embedding_model"


async def test_a_refusal_keeps_its_code_and_a_stale_claim_stops():
    services, _ = _services(
        lambda r: httpx.Response(404, json={"error": {"code": "knowledge.set_not_found"}})
    )
    with pytest.raises(ApiError) as refused:
        await services.search_knowledge("kset_1", "q", 1, 1)
    assert refused.value.code == "knowledge.set_not_found"

    services, _ = _services(
        lambda r: httpx.Response(409, json={"error": {"code": "run_operation.stale_fencing"}})
    )
    with pytest.raises(ApiError) as stale:
        await services.load_memory(BINDING)
    assert stale.value.code == "run_operation.stale_fencing"


async def test_a_child_is_started_awaited_and_polled_until_it_ended():
    polls = iter(["running", "succeeded"])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            body = json.loads(request.content)
            assert body["parent_run_id"] == RUN and body["awaited"] is True
            assert request.headers["Idempotency-Key"] == f"{RUN}:child:0"
            return httpx.Response(202, json={"id": "run_child"})
        return httpx.Response(200, json=_run("run_child", next(polls)))

    services, _ = _services(handler)
    request = StartRunRequest(
        definition=DefinitionRef(kind="agent", id="agt_1", version=2),
        input={"message": "help"},
        parent=ParentLink(run_id=RUN, awaited=True),
        idempotency_key=f"{RUN}:child:0",
    )
    child_id = await services.start_child_run(request)
    child = await services.await_child(child_id)
    assert child.status == "succeeded" and child.output == {"answer": "ok"}


async def test_the_restored_workspace_is_read_as_text_and_bounded(tmp_path):
    (tmp_path / "notes.txt").write_text("MARKER")
    (tmp_path / "blob.bin").write_bytes(b"\xff\xfe\x00")
    services, _ = _services(lambda r: httpx.Response(500), workspace=str(tmp_path))
    files = await services.restore_snapshot(SnapshotRef(snapshot_id="snap_1"))
    assert files == {"notes.txt": "MARKER"}


def _run(run_id: str, status: str) -> dict[str, Any]:
    return {
        "id": run_id,
        "kind": "agent",
        "definition": {"kind": "agent", "id": "agt_1", "version": 2},
        "status": status,
        "status_reason": None,
        "failed_step": None,
        "limit_hit": None,
        "parent_run_id": RUN,
        "root_run_id": RUN,
        "awaited": True,
        "trigger": None,
        "started_by": {"kind": "run", "id": RUN},
        "test": False,
        "summary_only": False,
        "long_lived": False,
        "untrusted_input_seen": False,
        "input": {"message": "help"},
        "output": {"answer": "ok"} if status == "succeeded" else None,
        "data_kept": True,
        "started_at": None,
        "ended_at": None,
    }
