# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The platform toolset as a coding CLI sees it: a local stdio tool server (phase 3 Gaps 19).

**CLI-agnostic**: the tool-server protocol is the same for every CLI that speaks it, so this
module is the base's. What differs per CLI is only the file that tells it to start this module
(``engine_a.cli.write_tool_servers``).

The CLI starts this module as an outside tool server (``python -m
oaf_engines.coding.toolset_server --socket <path>``) and speaks the tool-server protocol to it
over stdin and stdout: newline-delimited JSON-RPC 2.0, ``initialize``, ``tools/list``,
``tools/call`` and ``ping``.

**It holds nothing.** It is a bridge: every ``tools/list`` and ``tools/call`` is passed as one JSON
line over the Unix socket to the engine (``coding.toolset``), which holds the run token and the
fencing, writes the run's events and markers, and calls the platform. So the run token is never in
this process's environment or arguments, nor in the CLI's, which the agent's own shell commands can
read; only the socket path is. Nothing leaves the box except through the API and the broker.

A request it cannot pass on comes back to the CLI as a tool error, never as a silent success. Two
cases are kept apart: a request that never reached the engine was **not made**; a request that was
sent and whose answer never came back has an **unknown** outcome. The second is never reported as
"not made": the call keeps its call id, the same call again is sent under it, and the engine
answers that id from what it already did (``ToolsetSocket``), so it is never made twice.
"""

import argparse
import json
import socket
import sys
import threading
import uuid
from collections.abc import Sequence
from typing import Any, TextIO

__all__ = [
    "PROTOCOL_VERSION",
    "SERVER_NAME",
    "TOOLSET_SERVER_MODULE",
    "AnswerLost",
    "EngineUnreachable",
    "ask_engine",
    "main",
    "serve",
]

#: The protocol version this server speaks when the CLI names none it knows.
PROTOCOL_VERSION = "2025-06-18"
_KNOWN_VERSIONS = frozenset({"2024-11-05", "2025-03-26", "2025-06-18"})

#: The name the CLI knows this server by; its tools are offered as ``mcp__oaf__<tool>``.
SERVER_NAME = "oaf"

#: This module, as a per-CLI tool-server file must name it to start it.
TOOLSET_SERVER_MODULE = "oaf_engines.coding.toolset_server"

#: The longest answer line accepted from the engine.
_MAX_LINE = 16 * 1024 * 1024


class EngineUnreachable(Exception):
    """The request never reached the engine: nothing was done."""


class AnswerLost(Exception):
    """The request reached the engine and no whole answer came back: the outcome is unknown."""


def ask_engine(socket_path: str, request: dict[str, Any]) -> dict[str, Any]:
    """One request to the engine over its socket, one JSON answer back.

    Raises ``EngineUnreachable`` when the request could not be sent, and ``AnswerLost`` when it
    was sent and the socket closed (or answered garbage) before a whole answer arrived: from the
    moment the request is written, the engine may have acted on it."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        try:
            conn.connect(socket_path)
        except OSError:
            raise EngineUnreachable from None
        try:
            conn.sendall(json.dumps(request).encode("utf-8") + b"\n")
            received = bytearray()
            while not received.endswith(b"\n"):
                chunk = conn.recv(65536)
                if not chunk:
                    raise AnswerLost
                received += chunk
                if len(received) > _MAX_LINE:
                    raise AnswerLost
        except OSError:
            # Connected, so a send that failed part-way may still have delivered the request.
            raise AnswerLost from None
    try:
        answer = json.loads(received.decode("utf-8"))
    except ValueError:
        raise AnswerLost from None
    if not isinstance(answer, dict):
        raise AnswerLost
    return answer


class _Server:
    def __init__(self, socket_path: str, out: TextIO) -> None:
        self._socket_path = socket_path
        self._out = out
        self._lock = threading.Lock()
        #: Calls whose answer was lost, by (tool, arguments) -> the call id they were sent under.
        #: The same call again is sent under that id, and the engine answers it from what it
        #: already did; it is never made a second time.
        self._unknown: dict[str, str] = {}

    def _send(self, message: dict[str, Any]) -> None:
        with self._lock:
            self._out.write(json.dumps(message) + "\n")
            self._out.flush()

    def _result(self, request_id: Any, result: dict[str, Any]) -> None:
        self._send({"jsonrpc": "2.0", "id": request_id, "result": result})

    def _error(self, request_id: Any, code: int, message: str) -> None:
        self._send(
            {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}
        )

    def handle(self, message: Any) -> threading.Thread | None:
        if not isinstance(message, dict):
            return None
        method = message.get("method")
        request_id = message.get("id")
        raw_params = message.get("params")
        params: dict[str, Any] = raw_params if isinstance(raw_params, dict) else {}
        if request_id is None:
            return None  # a notification (``notifications/initialized``, a cancel): no answer
        if method == "initialize":
            asked = params.get("protocolVersion")
            version = asked if asked in _KNOWN_VERSIONS else PROTOCOL_VERSION
            self._result(
                request_id,
                {
                    "protocolVersion": version,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": SERVER_NAME, "version": "1"},
                },
            )
        elif method == "ping":
            self._result(request_id, {})
        elif method == "tools/list":
            try:
                answer = ask_engine(self._socket_path, {"op": "list"})
                self._result(request_id, {"tools": list(answer.get("tools") or [])})
            except (EngineUnreachable, AnswerLost):
                self._error(request_id, -32603, "the engine could not be reached")
        elif method == "tools/call":
            # On a thread of its own: "ask the human" waits for a person, and the CLI may call
            # another tool or ping meanwhile.
            worker = threading.Thread(target=self._call, args=(request_id, params), daemon=True)
            worker.start()
            return worker
        else:
            self._error(request_id, -32601, f"unknown method {method}")
        return None

    def _call(self, request_id: Any, params: dict[str, Any]) -> None:
        name = params.get("name")
        raw = params.get("arguments")
        arguments = raw if isinstance(raw, dict) else {}
        key = json.dumps([name, arguments], sort_keys=True, default=str)
        with self._lock:
            call_id = self._unknown.get(key) or uuid.uuid4().hex
        try:
            answer = ask_engine(
                self._socket_path,
                {"op": "call", "call_id": call_id, "name": name, "arguments": arguments},
            )
            with self._lock:
                self._unknown.pop(key, None)
            text = str(answer.get("text", ""))
            is_error = bool(answer.get("is_error", True))
        except EngineUnreachable:
            text, is_error = "the engine could not be reached; the call was not made", True
        except AnswerLost:
            with self._lock:
                self._unknown[key] = call_id
            text = (
                "the engine took the call but its answer was lost: the outcome is unknown. "
                "Calling it again with the same arguments asks for this call's outcome; it is "
                "never made twice."
            )
            is_error = True
        self._result(request_id, {"content": [{"type": "text", "text": text}], "isError": is_error})


def serve(socket_path: str, stdin: TextIO, stdout: TextIO) -> None:
    """Answer the CLI until it closes stdin."""
    server = _Server(socket_path, stdout)
    workers: list[threading.Thread] = []
    for line in stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except ValueError:
            server._error(None, -32700, "not JSON")
            continue
        worker = server.handle(message)
        if worker is not None:
            workers.append(worker)
    for worker in workers:
        worker.join(timeout=5)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="oaf-coding-toolset")
    parser.add_argument("--socket", required=True, help="the engine's toolset socket")
    args = parser.parse_args(argv)
    serve(args.socket, sys.stdin, sys.stdout)
    return 0


if __name__ == "__main__":  # pragma: no cover - started by the CLI
    raise SystemExit(main())
