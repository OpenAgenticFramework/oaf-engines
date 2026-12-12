# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The engine's side of the platform toolset: the socket the stdio tool server talks to, the
toolset's own three tools, and the platform calls behind them.

**CLI-agnostic.** Nothing here is particular to one coding CLI: a CLI reaches the toolset through
the stdio tool server (``coding.toolset_server``), which every CLI of this shape starts the same
way, and the only per-CLI part is the file that names it (``engine_a.cli.write_tool_servers``).

M07 *Engine A* gives the CLI "a small platform-provided toolset — report progress, ask the human a
question (a pending action), save an artifact (M18), search knowledge — so it behaves like other
agents in the UI". The factory-first path (OpenAgenticFramework#149) builds the first three now;
search knowledge is left out. The agent's own pinned tools are offered beside them, through the
same socket, and run exactly as the minimal engine runs them (M09's ledger for write/act calls).

``ToolsetSocket`` serves one JSON line per connection: ``{"op": "list"}`` answers the tools as the
tool-server protocol lists them, ``{"op": "call", "call_id", "name", "arguments"}`` answers
``{"text", "is_error"}``. A ``call_id`` seen before is answered from what that call returned and
never run again: it is the tool server asking again for a call whose answer it lost.
Calls are taken **one at a time**: each may write markers and ledger entries in
order, and the engine's record of them is not safe to interleave.

``ToolsetPlatform`` is what the toolset needs of the platform, and nothing else: create a ``form``
pending action and wait for its answer (M09 ``createPendingAction``, ``getPendingAction``), and save
a file owned by the run (M18 ``createFile``, then ``uploadFileContent``: two calls, so a failure
of the upload is known to have come after a file was created). ``BoxPlatform`` is the
production side over oaf-box's ``BoxClient``, with the run token and nothing else.
"""

import asyncio
import json
import os
from collections.abc import Awaitable, Callable
from typing import Any, Protocol
from urllib.parse import urlsplit

from oaf_box.agent.client import BoxClient
from oaf_box.agent.errors import BoxStop, Unreachable
from oaf_kernel.contracts.m07_engines import EngineRunSpec
from oaf_kernel.contracts.m09_orchestrator import PendingActionCreate

from oaf_engines.harness.ledger import BoxLedger, _as_api_error, _client_for

__all__ = [
    "ASK_HUMAN",
    "PLATFORM_TOOLS",
    "REPORT_PROGRESS",
    "SAVE_ARTIFACT",
    "BoxPlatform",
    "PlatformFactory",
    "ToolsetPlatform",
    "ToolsetSocket",
    "box_platform",
    "field_of",
]

REPORT_PROGRESS = "report_progress"
ASK_HUMAN = "ask_human"
SAVE_ARTIFACT = "save_artifact"

#: The toolset's own tools, as the tool-server protocol lists them.
PLATFORM_TOOLS: dict[str, dict[str, Any]] = {
    REPORT_PROGRESS: {
        "description": (
            "Tell the person watching this run how the work is going. Use it at each milestone."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "message": {"type": "string", "minLength": 1, "maxLength": 500},
                "percent": {"type": "number", "minimum": 0, "maximum": 100},
            },
            "required": ["message"],
            "additionalProperties": False,
        },
    },
    ASK_HUMAN: {
        "description": (
            "Ask the person responsible for this run a question and wait for the answer. Use it "
            "only when the task cannot go on without one."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "minLength": 1, "maxLength": 2000},
                "choices": {
                    "type": "array",
                    "items": {"type": "string", "minLength": 1, "maxLength": 200},
                    "maxItems": 20,
                },
            },
            "required": ["question"],
            "additionalProperties": False,
        },
    },
    SAVE_ARTIFACT: {
        "description": (
            "Save a file from the workspace as an artifact of this run, so the person can "
            "download it. Give its path relative to the workspace."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1, "maxLength": 1024},
                "name": {"type": "string", "minLength": 1, "maxLength": 255},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
}

#: The longest request line accepted from the tool server.
_MAX_LINE = 16 * 1024 * 1024

ToolCaller = Callable[[str, dict[str, Any]], Awaitable[tuple[str, bool]]]


def field_of(value: Any, name: str) -> Any:
    """A field of an answer that is a model (the kernel's fakes) or a mapping (the API's JSON)."""
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


class ToolsetPlatform(Protocol):
    """What the toolset calls on the platform. Three calls."""

    async def create_pending_action(self, req: PendingActionCreate) -> Any:
        """``createPendingAction``; answers the action (its ``id`` at least)."""
        ...

    async def wait_for_answer(self, action_id: str) -> Any:
        """Return once the pending action is no longer open (its ``status``, ``form_values``)."""
        ...

    async def create_file(self, name: str, content_type: str, size: int) -> str:
        """``createFile`` owned by the run; answers the file id. Its upload link is kept by the
        platform object for ``upload_file``."""
        ...

    async def upload_file(self, file_id: str, content_type: str, data: bytes) -> None:
        """``uploadFileContent`` on the link ``create_file`` returned for ``file_id``."""
        ...


PlatformFactory = Callable[[EngineRunSpec], ToolsetPlatform]


class BoxPlatform:
    """``ToolsetPlatform`` over the box's ``BoxClient``: the run token on every call.

    A stop answer (a stale claim, a revoked token) becomes the code ``harness.main`` turns into the
    box's exit status, as for every other box call. ``Unreachable`` and ``Refused`` are let out:
    whether an unanswered call may have landed is the toolset's question (``maybe_delivered``).
    """

    def __init__(self, client: BoxClient) -> None:
        self._client = client
        self._waits = BoxLedger(client)
        #: The upload path and query ``createFile`` answered, by file id.
        self._uploads: dict[str, str] = {}

    def __repr__(self) -> str:
        return f"BoxPlatform({self._client!r})"

    async def create_pending_action(self, req: PendingActionCreate) -> Any:
        try:
            return await self._client.create_pending_action(req)
        except BoxStop as stop:
            raise _as_api_error(stop) from None

    async def wait_for_answer(self, action_id: str) -> Any:
        return await self._waits.wait_for_answer(action_id)

    async def create_file(self, name: str, content_type: str, size: int) -> str:
        """M18 ``createFile`` owned by the run, as oaf-box's ``BoxClient.save_file`` sends it, in a
        call of its own: whether the file was created must be known apart from its upload."""
        try:
            answer = await self._client._api(
                "POST",
                "/v1/files",
                body={
                    "owner": {"kind": "run", "id": self._client.run_id},
                    "name": name,
                    "content_type": content_type,
                    "size": size,
                },
            )
        except BoxStop as stop:
            raise _as_api_error(stop) from None
        try:
            file_id = answer["file"]["id"]
            link = urlsplit(answer["upload"]["url"])
        except (KeyError, TypeError, ValueError):
            raise Unreachable(201, "createFile answered no upload link") from None
        if not isinstance(file_id, str) or not link.path.startswith("/v1/files/"):
            raise Unreachable(201, "createFile answered no upload link")
        self._uploads[file_id] = link.path + (f"?{link.query}" if link.query else "")
        return file_id

    async def upload_file(self, file_id: str, content_type: str, data: bytes) -> None:
        """The upload goes to the relay, never to the host in the link: only its path and query
        are kept. It carries no bearer credential (the signed link is the credential, M18 R27)."""
        client = self._client
        if client.stopped is not None:
            raise _as_api_error(client.stopped)
        target = f"{client.tokens.api_url}{self._uploads[file_id]}"
        try:
            response = await client._send(
                "PUT", target, content=data, headers={"Content-Type": content_type}
            )
            client._answer(response)
        except BoxStop as stop:
            raise _as_api_error(stop) from None


def box_platform(spec: EngineRunSpec) -> ToolsetPlatform:
    """The default ``PlatformFactory``."""
    return BoxPlatform(_client_for(spec))


class ToolsetSocket:
    """The Unix socket the stdio tool server passes every request to."""

    def __init__(
        self,
        path: str,
        *,
        list_tools: Callable[[], list[dict[str, Any]]],
        call: ToolCaller,
    ) -> None:
        self.path = path
        self._list_tools = list_tools
        self._call = call
        self._lock = asyncio.Lock()
        self._server: asyncio.Server | None = None
        #: Answers by the tool server's call id. A call id seen again is a call whose answer was
        #: lost on the way back: it is answered from here and never run a second time.
        self._answers: dict[str, dict[str, Any]] = {}

    async def start(self) -> None:
        self._server = await asyncio.start_unix_server(self._serve, path=self.path, limit=_MAX_LINE)
        # The box user's own, and nobody else's.
        os.chmod(self.path, 0o600)

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            line = await reader.readline()
            answer = await self._answer(line)
            writer.write(json.dumps(answer).encode("utf-8") + b"\n")
            await writer.drain()
        except (ConnectionError, ValueError, asyncio.LimitOverrunError):
            return
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass

    async def _answer(self, line: bytes) -> dict[str, Any]:
        try:
            request = json.loads(line)
        except ValueError:
            return {"text": "the request is not JSON", "is_error": True}
        if not isinstance(request, dict):
            return {"text": "the request is not an object", "is_error": True}
        if request.get("op") == "list":
            return {"tools": self._list_tools()}
        if request.get("op") == "call":
            name = request.get("name")
            arguments = request.get("arguments")
            if not isinstance(name, str):
                return {"text": "the call names no tool", "is_error": True}
            call_id = request.get("call_id")
            async with self._lock:
                if isinstance(call_id, str) and call_id in self._answers:
                    return self._answers[call_id]
                text, is_error = await self._call(
                    name, arguments if isinstance(arguments, dict) else {}
                )
                answer: dict[str, Any] = {"text": text, "is_error": is_error}
                if isinstance(call_id, str):
                    # Kept before the answer is written back: the write is what may be lost.
                    self._answers[call_id] = answer
            return answer
        return {"text": "unknown request", "is_error": True}
