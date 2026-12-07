# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""An in-memory ``RunServices`` for the minimal engine's unit tests: memory by thread, planted
search answers, child runs that end the way a test says, and saved workspaces. Every id here is
planted."""

from collections.abc import Sequence
from typing import Any

from oaf_kernel.contracts.m06_agents import SearchChunk, SearchResult
from oaf_kernel.contracts.m07_engines import MemoryBinding, SnapshotRef
from oaf_kernel.contracts.m09_orchestrator import Run, StartRunRequest
from oaf_kernel.errors import ApiError
from oaf_kernel.providers import Message

THREAD = "thr_0190c0de00007000800000000000006a"
KSET = "kset_0190c0de00007000800000000000007b"


def chunk(text: str = "Refunds are paid within 14 days.") -> SearchChunk:
    return SearchChunk(
        source_id="ksrc_0190c0de00007000800000000000007c",
        source_name="handbook.md",
        chunk_no=0,
        text=text,
        tokens=7,
    )


class Services:
    def __init__(
        self,
        *,
        memory: dict[str, list[Message]] | None = None,
        searches: Sequence[SearchResult | ApiError] = (),
        child_status: Sequence[str] = (),
        child_untrusted: Sequence[bool | None] = (),
        workspace: dict[str, str] | None = None,
        append_error: ApiError | None = None,
    ) -> None:
        self.memory = {} if memory is None else memory
        self.searches = list(searches)
        self.queries: list[str] = []
        self.child_status = list(child_status)
        self.child_untrusted = list(child_untrusted)
        self.children: list[StartRunRequest] = []
        self.workspace = workspace or {}
        self.append_error = append_error
        self.appended: list[list[Message]] = []

    async def load_memory(self, binding: MemoryBinding) -> list[Message]:
        return list(self.memory.get(binding.thread_id or "", []))

    async def append_memory(self, binding: MemoryBinding, messages: Sequence[Message]) -> None:
        if self.append_error is not None:
            raise self.append_error
        self.appended.append(list(messages))
        self.memory.setdefault(binding.thread_id or "", []).extend(messages)

    async def search_knowledge(
        self, knowledge_set_id: str, query: str, top_k: int, token_budget: int
    ) -> SearchResult:
        assert knowledge_set_id == KSET
        self.queries.append(query)
        answer = self.searches.pop(0) if self.searches else SearchResult(text_only=False)
        if isinstance(answer, ApiError):
            raise answer
        return answer

    async def start_child_run(self, req: StartRunRequest) -> str:
        self.children.append(req)
        return f"run_child_{len(self.children)}"

    async def await_child(self, child_id: str) -> Run:
        status = self.child_status.pop(0) if self.child_status else "succeeded"
        output: dict[str, Any] | None = {"answer": f"from {child_id}"}
        seen = self.child_untrusted.pop(0) if self.child_untrusted else False
        if seen is None:  # a child whose taint M09 did not say
            return Run.model_construct(id=child_id, status=status, output=output)
        return Run.model_construct(
            id=child_id, status=status, output=output, untrusted_input_seen=seen
        )

    async def restore_snapshot(self, snapshot: SnapshotRef) -> dict[str, str]:
        return dict(self.workspace)
