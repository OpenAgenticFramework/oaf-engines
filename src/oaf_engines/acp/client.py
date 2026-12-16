# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The ACP client: one coding tool as a child process, spoken to over its stdin and stdout.

ACP (the Agent Client Protocol, version 1) is newline-delimited JSON-RPC in both directions, so
unlike a CLI that reads its task and prints a stream, the tool here **asks back**: for permission
before a tool call, and (if we offered them) to read files or run a terminal. ``open_acp`` starts
the process and drives one session, and turns what happens into simple JSON lines that
``acp.stream_map`` reads, so the base engine sees a ``CliProcess`` like any other:

* ``{"t": "init", "session": id, "tools": {}}``: the session exists (ACP reports no model, key
  source or tool-server state);
* ``{"t": "log", "line": text}``: a message, a thought, a tool call, a refusal;
* ``{"t": "result", "ok": bool, "text": .., "stop": ..}``: the prompt's end, ``ok`` only on
  ``end_turn``.

**What the client offers the tool: nothing.** ``initialize`` declares no file system and no
terminal, so the tool reads, writes and runs commands itself, in its own process group, where
``kill`` reaches them. Any request from the tool other than a permission request is answered
``-32601`` (method not found).

**Permissions.** A tool call whose ``kind`` is in the settings file's ``allow_kinds`` gets the
first ``allow_once`` option; any other gets the first ``reject_once`` option, or a cancelled
outcome when there is none, and the refusal is logged. Never ``allow_always``: every call is asked
for again.

**The answer** is the tool's last message: the message chunks since its last other update, so a
tool that says "let me look", runs a command, then answers, is judged on the answer.

**Bounded.** A tool that does not answer ``initialize`` or ``session/new`` within
``handshake_timeout_s`` is stopped, with a log line saying so and its stderr kept; the prompt
itself is bounded by the run (its step gate and its stop), not here.
"""

import asyncio
import contextlib
import json
import os
import signal
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

from oaf_engines.coding.cli import CliInvocation
from oaf_engines.coding.stream import cut

__all__ = ["PROTOCOL_VERSION", "AcpProcess", "open_acp", "permission_answer", "result_of_error"]

PROTOCOL_VERSION = 1
#: What the client offers the tool: no file system, no terminal.
CLIENT_CAPABILITIES: dict[str, Any] = {
    "fs": {"readTextFile": False, "writeTextFile": False},
    "terminal": False,
}
METHOD_NOT_FOUND = -32601

_STDERR_TAIL = 4096
_LINE_LIMIT = 16 * 1024 * 1024
#: How long the tool gets after ``session/cancel`` before its process group is signalled.
_CANCEL_GRACE_S = 2.0
#: How long it gets on SIGTERM before SIGKILL.
_KILL_GRACE_S = 5.0
#: How long it gets to exit by itself once its stdin is closed after the prompt.
_EXIT_GRACE_S = 5.0


class _Closed(Exception):
    """The tool's stdout ended before the answer we were waiting for."""


def permission_answer(
    tool_call: Mapping[str, Any], options: Sequence[Mapping[str, Any]], allow_kinds: frozenset[str]
) -> dict[str, Any]:
    """The answer to one ``session/request_permission``. See the module docstring."""
    wanted = "allow_once" if tool_call.get("kind") in allow_kinds else "reject_once"
    for option in options:
        if option.get("kind") == wanted and isinstance(option.get("optionId"), str):
            return {"outcome": {"outcome": "selected", "optionId": option["optionId"]}}
    return {"outcome": {"outcome": "cancelled"}}


def result_of_error(error: Any, text: str) -> dict[str, Any]:
    """The result line of a prompt the tool answered with a JSON-RPC error."""
    return {"t": "result", "ok": False, "text": text, "stop": "error"}


class AcpProcess:
    """One ACP tool process and the session driven in it. Satisfies ``coding.cli.CliProcess``."""

    def __init__(
        self,
        process: asyncio.subprocess.Process,
        *,
        task: str,
        cwd: str,
        allow_kinds: frozenset[str],
        mcp_servers: list[dict[str, Any]],
        load_session: str | None,
        handshake_timeout_s: float,
    ) -> None:
        self._process = process
        self._task_text = task
        self._cwd = cwd
        self._allow = allow_kinds
        self._servers = mcp_servers
        self._load = load_session
        self._handshake_s = handshake_timeout_s
        self.session_id: str | None = None
        self.can_load_session = False
        self._out: asyncio.Queue[str | None] = asyncio.Queue()
        self._tail = bytearray()
        self._ids = iter(range(1, 1 << 62))
        self._pending: dict[int, asyncio.Future[dict[str, Any]]] = {}
        self._write_lock = asyncio.Lock()
        self._replaying = False
        self._buffer_kind: str | None = None
        self._buffer: list[str] = []
        self._last_message = ""
        self._stderr = asyncio.create_task(self._drain_stderr())
        self._reader = asyncio.create_task(self._read())
        self._driver = asyncio.create_task(self._drive())

    @property
    def pid(self) -> int:
        return self._process.pid

    # --- CliProcess -----------------------------------------------------------------------------

    @property
    def stderr_tail(self) -> str:
        return self._tail.decode("utf-8", errors="replace")

    async def lines(self) -> AsyncIterator[str]:
        while (line := await self._out.get()) is not None:
            yield line

    async def wait(self) -> int:
        code = await self._process.wait()
        with contextlib.suppress(asyncio.CancelledError):
            await self._stderr
        return code

    async def kill(self) -> None:
        if self._process.returncode is None:
            if self.session_id is not None:
                with contextlib.suppress(Exception):
                    await self._notify("session/cancel", {"sessionId": self.session_id})
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(asyncio.shield(self._process.wait()), _CANCEL_GRACE_S)
        await self._stop_group()
        for task in (self._driver, self._reader):
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._out.put_nowait(None)

    # --- the process ----------------------------------------------------------------------------

    async def _stop_group(self) -> None:
        """Stop the tool's whole process group. Also when the tool has exited by itself: a child it
        left (a dev server, a shell job) is still in the group, and would outlive the run."""
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self._process.pid, signal.SIGTERM)
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(self._process.wait(), _KILL_GRACE_S)
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self._process.pid, signal.SIGKILL)
        await self._process.wait()

    async def _drain_stderr(self) -> None:
        stream = self._process.stderr
        if stream is None:
            return
        while chunk := await stream.read(4096):
            self._tail += chunk
            del self._tail[:-_STDERR_TAIL]

    def _emit(self, line: dict[str, Any]) -> None:
        self._out.put_nowait(json.dumps(line))

    def _log(self, text: str) -> None:
        self._emit({"t": "log", "line": cut(text)})

    # --- JSON-RPC -------------------------------------------------------------------------------

    async def _write(self, message: dict[str, Any]) -> None:
        stdin = self._process.stdin
        if stdin is None or stdin.is_closing():
            raise _Closed
        async with self._write_lock:
            stdin.write(json.dumps({"jsonrpc": "2.0", **message}).encode("utf-8") + b"\n")
            try:
                await stdin.drain()
            except ConnectionError as err:
                raise _Closed from err

    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        await self._write({"method": method, "params": params})

    async def _request(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        """Send a request and answer its response (``result`` or ``error``)."""
        request_id = next(self._ids)
        future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            await self._write({"id": request_id, "method": method, "params": params})
            return await future
        finally:
            self._pending.pop(request_id, None)

    async def _read(self) -> None:
        stream = self._process.stdout
        assert stream is not None
        try:
            while True:
                try:
                    raw = await stream.readline()
                except ValueError:
                    continue
                if not raw:
                    return
                try:
                    message = json.loads(raw)
                except ValueError:
                    self._log("coding tool: " + raw.decode("utf-8", errors="replace").strip())
                    continue
                if isinstance(message, dict):
                    await self._dispatch(message)
        finally:
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(_Closed())

    async def _dispatch(self, message: dict[str, Any]) -> None:
        method = message.get("method")
        if method is None:
            future = self._pending.get(message.get("id"))  # type: ignore[arg-type]
            if future is not None and not future.done():
                future.set_result(message)
            return
        params = message.get("params") or {}
        if "id" not in message:
            if method == "session/update" and isinstance(params, dict):
                self._on_update(params.get("update") or {})
            return
        if method == "session/request_permission" and isinstance(params, dict):
            answer = self._permission(params)
            await self._write({"id": message["id"], "result": answer})
            return
        self._log(f"refused the coding tool's request {method}: not offered")
        await self._write(
            {
                "id": message["id"],
                "error": {"code": METHOD_NOT_FOUND, "message": f"{method} is not offered"},
            }
        )

    def _permission(self, params: dict[str, Any]) -> dict[str, Any]:
        tool_call = params.get("toolCall") or {}
        options = [o for o in params.get("options") or [] if isinstance(o, dict)]
        answer = permission_answer(tool_call, options, self._allow)
        kind = tool_call.get("kind") or "unnamed"
        title = tool_call.get("title") or tool_call.get("toolCallId") or "a tool call"
        if tool_call.get("kind") in self._allow:
            self._log(f"allowed {kind} for {title}")
        else:
            self._log(f"refused {kind} for {title}: not a kind this coding tool may use")
        return answer

    # --- the session's updates ------------------------------------------------------------------

    def _flush(self) -> None:
        if self._buffer_kind is None:
            return
        text = "".join(self._buffer)
        if self._buffer_kind == "agent_message_chunk":
            self._last_message = text
            if text.strip():
                self._log("agent: " + text.strip())
        elif text.strip():
            self._log("thinking: " + text.strip())
        self._buffer_kind = None
        self._buffer = []

    def _on_update(self, update: dict[str, Any]) -> None:
        if self._replaying:
            return
        kind = update.get("sessionUpdate")
        if kind in ("agent_message_chunk", "agent_thought_chunk"):
            content = update.get("content") or {}
            text = content.get("text") if isinstance(content, dict) else None
            if kind != self._buffer_kind:
                self._flush()
                self._buffer_kind = kind
            if isinstance(text, str):
                self._buffer.append(text)
            return
        self._flush()
        if kind == "agent_message_chunk":
            return
        if kind == "tool_call":
            title = update.get("title") or update.get("toolCallId")
            self._log(f"tool {title} ({update.get('kind', 'other')}): {update.get('status', '')}")
        elif kind == "tool_call_update" and update.get("status"):
            title = update.get("title") or update.get("toolCallId")
            self._log(f"tool {title}: {update['status']}")

    # --- the session ----------------------------------------------------------------------------

    async def _drive(self) -> None:
        try:
            await self._session()
        except _Closed:
            self._flush()
        finally:
            self._out.put_nowait(None)

    async def _handshake(self, method: str, params: dict[str, Any]) -> dict[str, Any] | None:
        try:
            return await asyncio.wait_for(self._request(method, params), self._handshake_s)
        except TimeoutError:
            self._log(f"the coding tool did not answer {method} in {self._handshake_s:g} s")
            await self._stop_group()
            return None

    async def _session(self) -> None:
        init = await self._handshake(
            "initialize",
            {"protocolVersion": PROTOCOL_VERSION, "clientCapabilities": CLIENT_CAPABILITIES},
        )
        if init is None:
            return
        if "error" in init:
            self._log(f"the coding tool refused initialize: {init['error']}")
            await self._stop_group()
            return
        result = init.get("result") or {}
        caps = result.get("agentCapabilities") or {}
        self.can_load_session = bool(caps.get("loadSession"))
        if self._load is not None:
            if not self.can_load_session:
                self._log("the coding tool cannot continue a session")
                await self._stop_group()
                return
            self._replaying = True
            opened = await self._handshake(
                "session/load",
                {"sessionId": self._load, "cwd": self._cwd, "mcpServers": self._servers},
            )
            self._replaying = False
            session_id: Any = self._load
        else:
            opened = await self._handshake(
                "session/new", {"cwd": self._cwd, "mcpServers": self._servers}
            )
            session_id = ((opened or {}).get("result") or {}).get("sessionId")
        if opened is None:
            return
        if "error" in opened or not isinstance(session_id, str):
            self._log(f"the coding tool could not open a session: {opened.get('error')}")
            await self._stop_group()
            return
        self.session_id = session_id
        self._emit({"t": "init", "session": session_id, "tools": {}})
        answer = await self._request(
            "session/prompt",
            {"sessionId": session_id, "prompt": [{"type": "text", "text": self._task_text}]},
        )
        self._flush()
        if "error" in answer:
            self._log(f"the coding tool ended the prompt with an error: {answer['error']}")
            self._emit(result_of_error(answer["error"], self._last_message))
        else:
            stop = (answer.get("result") or {}).get("stopReason")
            self._emit(
                {
                    "t": "result",
                    "ok": stop == "end_turn",
                    "text": self._last_message,
                    "stop": str(stop),
                }
            )
        await self._finish()

    async def _finish(self) -> None:
        """The prompt is over: close the tool's stdin, give it a moment to exit by itself, then stop
        what is left of its group."""
        stdin = self._process.stdin
        if stdin is not None:
            stdin.close()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(asyncio.shield(self._process.wait()), _EXIT_GRACE_S)
        await self._stop_group()


async def open_acp(
    invocation: CliInvocation,
    *,
    allow_kinds: frozenset[str],
    mcp_servers: list[dict[str, Any]],
    load_session: str | None,
    handshake_timeout_s: float = 60.0,
) -> AcpProcess:
    """Start an ACP tool as a child in its own process group (as ``coding.cli.launch`` does, but
    with stdin kept open) and drive one session in it: ``invocation.stdin`` is the task."""
    process = await asyncio.create_subprocess_exec(
        *invocation.argv,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=dict(invocation.env),
        cwd=invocation.cwd,
        start_new_session=True,
        limit=_LINE_LIMIT,
    )
    return AcpProcess(
        process,
        task=invocation.stdin,
        cwd=invocation.cwd,
        allow_kinds=allow_kinds,
        mcp_servers=mcp_servers,
        load_session=load_session,
        handshake_timeout_s=handshake_timeout_s,
    )
