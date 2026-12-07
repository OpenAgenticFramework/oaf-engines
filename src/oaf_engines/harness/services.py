# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``RunServices``: what the minimal engine asks of the platform besides events, inputs and the
ledger, and ``BoxServices``, the box's side of it over oaf-box's ``BoxClient``.

Five things (M07 *Depends on*), each a public operation a run credential may call on its own run:

* **memory**: ``listThreadMessages`` and ``appendThreadMessages`` on the run's own thread (M06
  section 3, oaf-api#481), or, for the meta assistant's run (binding ``assistant_conversation``),
  ``listAssistantTurns`` and ``appendAssistantTurns`` on its conversation (M15 section 3,
  oaf-engines#5). Stored messages are ADR 0001's neutral format, tool calls and results included;
* **knowledge**: ``searchKnowledge`` on the set its frozen agent pins (M06 section 3, oaf-api#482);
* **child agents**: ``startRun`` with ``parent_run_id`` and ``awaited`` (M09), then ``getRun`` on
  the child until it ended;
* **the saved workspace** of a paused run, which M10 restores into the box before a resumed engine
  starts: read back from ``workspace_path``.

``RunLedger`` (``harness.ledger``) stays its own, narrower protocol: the client that decides
nothing about approvals must not grow a way to create a pending action.

The conformance harness hands the engine the kernel's ``FakeBox`` (which has these methods over a
real ``FakeOrchestrator``) plus a planted search; production uses ``BoxServices``.
"""

import asyncio
import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote

from oaf_box.agent.client import BoxClient
from oaf_box.agent.errors import BoxStop, Refused, Unreachable
from oaf_kernel.contracts.m06_agents import SearchResult
from oaf_kernel.contracts.m07_engines import EngineRunSpec, MemoryBinding, SnapshotRef
from oaf_kernel.contracts.m09_orchestrator import Run, StartRunRequest
from oaf_kernel.errors import ApiError
from oaf_kernel.providers import Message

from oaf_engines.harness.ledger import LEDGER_UNREACHABLE, _as_api_error, _client_for

__all__ = [
    "APPEND_BATCH",
    "ENDED",
    "MEMORY_PAGES",
    "WORKSPACE_MAX_BYTES",
    "BoxServices",
    "RunServices",
    "ServicesFactory",
    "box_services",
]

#: Run statuses after which a child run will not change again (M09).
ENDED = frozenset({"succeeded", "failed", "cancelled", "timed_out"})

#: Messages per ``appendThreadMessages`` call.
APPEND_BATCH = 50
#: The most pages of ``listThreadMessages`` read at start. A thread longer than this is refused
#: rather than replayed in part: half a conversation is a different conversation.
MEMORY_PAGES = 40
#: The most text read back from a restored workspace, over all files; beyond it a file is named
#: and its content left out.
WORKSPACE_MAX_BYTES = 64 * 1024
#: Attempts for a call that got no usable answer, as the ledger does.
_ATTEMPTS = 4
_FIRST_POLL_S = 0.5
_LONGEST_POLL_S = 15.0


class RunServices(Protocol):
    """Memory, knowledge, child runs and the saved workspace, for one run."""

    async def load_memory(self, binding: MemoryBinding) -> list[Message]: ...

    async def append_memory(self, binding: MemoryBinding, messages: Sequence[Message]) -> None: ...

    async def search_knowledge(
        self, knowledge_set_id: str, query: str, top_k: int, token_budget: int
    ) -> SearchResult: ...

    async def start_child_run(self, req: StartRunRequest) -> str: ...

    async def await_child(self, child_id: str) -> Run: ...

    async def restore_snapshot(self, snapshot: SnapshotRef) -> dict[str, str]: ...


ServicesFactory = Callable[[EngineRunSpec], RunServices]


def _unsupported(what: str) -> ApiError:
    return ApiError(
        "engine.setting_unsupported", status=422, details={"reason": f"{what} is not available"}
    )


class BoxServices:
    """``RunServices`` over the box's ``BoxClient`` (the run token on every call)."""

    def __init__(
        self,
        client: BoxClient,
        *,
        workspace_path: str | None = None,
        first_poll_s: float = _FIRST_POLL_S,
        longest_poll_s: float = _LONGEST_POLL_S,
    ) -> None:
        self._client = client
        self._workspace = workspace_path
        self._first_poll_s = first_poll_s
        self._longest_poll_s = longest_poll_s

    def __repr__(self) -> str:
        return f"BoxServices({self._client!r})"

    async def _call(self, method: str, path: str, **kw: Any) -> Any:
        """One call, retried while unreachable; a stop answer ends the box (C43)."""
        for attempt in range(_ATTEMPTS):
            try:
                return await self._client._api(method, path, **kw)
            except BoxStop as stop:
                raise _as_api_error(stop) from None
            except Refused as refused:
                raise ApiError(refused.code, status=refused.status) from None
            except Unreachable:
                await asyncio.sleep(self._first_poll_s * 2**attempt)
        raise ApiError(LEDGER_UNREACHABLE, status=503)

    @staticmethod
    def _where(binding: MemoryBinding) -> tuple[str, str]:
        """The memory's path and the field one ``append`` sends its messages under: the agent's
        thread (M06) or the assistant's conversation (M15)."""
        if binding.kind == "agent_thread" and binding.thread_id is not None:
            return f"/v1/threads/{quote(binding.thread_id, safe='')}/messages", "messages"
        if binding.kind == "assistant_conversation" and binding.conversation_id is not None:
            conversation = quote(binding.conversation_id, safe="")
            return f"/v1/assistant/conversations/{conversation}/turns", "turns"
        raise _unsupported(f"memory for a {binding.kind} binding")

    async def load_memory(self, binding: MemoryBinding) -> list[Message]:
        path, _ = self._where(binding)
        messages: list[Message] = []
        cursor: str | None = None
        for _ in range(MEMORY_PAGES):
            params: dict[str, str | int] = {"limit": 100}
            if cursor is not None:
                params["cursor"] = cursor
            page = await self._call("GET", path, params=params)
            if not isinstance(page, dict) or not isinstance(page.get("items"), list):
                raise ApiError(LEDGER_UNREACHABLE, status=503)
            for item in page["items"]:
                # A thread message is the message; an assistant turn carries it (M15 ``Turn``).
                stored = item["message"] if binding.kind == "assistant_conversation" else item
                messages.append(Message(role=stored["role"], parts=stored["parts"]))
            cursor = page.get("next_cursor")
            if not cursor:
                return messages
        raise ApiError(
            "engine.setting_unsupported",
            status=422,
            details={"reason": "the thread is longer than the engine replays"},
        )

    async def append_memory(self, binding: MemoryBinding, messages: Sequence[Message]) -> None:
        path, field = self._where(binding)
        for start in range(0, len(messages), APPEND_BATCH):
            batch = messages[start : start + APPEND_BATCH]
            await self._call("POST", path, body={field: [m.model_dump(mode="json") for m in batch]})

    async def search_knowledge(
        self, knowledge_set_id: str, query: str, top_k: int, token_budget: int
    ) -> SearchResult:
        answer = await self._call(
            "POST",
            f"/v1/knowledge-sets/{knowledge_set_id}/search",
            body={"query": query, "top_k": top_k, "token_budget": token_budget},
        )
        return SearchResult.model_validate(answer)

    async def start_child_run(self, req: StartRunRequest) -> str:
        if req.parent is None:
            raise ValueError("a child run names its parent")
        try:
            started = await self._client.start_child(
                req.definition.model_dump(mode="json"),
                req.input,
                awaited=req.parent.awaited,
                idempotency_key=req.idempotency_key,
            )
        except BoxStop as stop:
            raise _as_api_error(stop) from None
        except Refused as refused:
            raise ApiError(refused.code, status=refused.status) from None
        except Unreachable:
            raise ApiError(LEDGER_UNREACHABLE, status=503) from None
        return str(started["id"])

    async def await_child(self, child_id: str) -> Run:
        """Poll ``getRun`` on the child until it ended, with a backoff. Unbounded on purpose: M09
        owns the parent's time limit, and a parent paused while it waits has its credential
        revoked, which ends this box as ``auth.unauthenticated``."""
        delay = self._first_poll_s
        while True:
            child = await self._call("GET", f"/v1/runs/{child_id}")
            if isinstance(child, dict) and child.get("status") in ENDED:
                return Run.model_validate(child)
            await asyncio.sleep(delay)
            delay = min(delay * 2, self._longest_poll_s)

    async def restore_snapshot(self, snapshot: SnapshotRef) -> dict[str, str]:
        """The workspace M10 restored into the box, as text: path -> content, bounded."""
        if self._workspace is None:
            return {}
        return await asyncio.to_thread(_read_workspace, Path(self._workspace))


def _read_workspace(root: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    used = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
        for name in sorted(filenames):
            path = Path(dirpath, name)
            if path.is_symlink() or not path.is_file():
                continue
            rel = str(path.relative_to(root))
            try:
                data = path.read_bytes()[: WORKSPACE_MAX_BYTES + 1]
                text = data.decode("utf-8")
            except (OSError, UnicodeDecodeError):
                continue  # not text: the model is not shown binary content
            if used + len(text) > WORKSPACE_MAX_BYTES:
                found[rel] = "(left out: the workspace is larger than the engine shows)"
                continue
            used += len(text)
            found[rel] = text
    return found


def box_services(spec: EngineRunSpec) -> RunServices:
    """The default ``ServicesFactory``: ``BoxServices`` over a client built from the spec."""
    return BoxServices(_client_for(spec), workspace_path=spec.workspace_path)
