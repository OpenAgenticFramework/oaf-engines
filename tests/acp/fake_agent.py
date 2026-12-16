# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A stand-in for an ACP coding tool, for every test that does not run a real one.

It is a real child process, started the way the engine starts a tool: ``python <this file>``,
with the environment ``AcpCli`` builds, in the run's workspace. It speaks ACP version 1 as
newline-delimited JSON-RPC on stdin and stdout, and nothing else is on stdout.

What it does is a **script**, a JSON file named by ``FAKE_ACP_SCRIPT`` in its environment:

==========================  ======================================================================
``load_session``            whether it declares ``loadSession`` (default false)
``silent``                  never answer ``initialize``
``steps``                   what one ``session/prompt`` does, in order (below)
``repair``                  what a ``session/prompt`` does after ``session/load``
``stop``                    the prompt's ``stopReason`` (default ``end_turn``)
``record``                  a file every message it received is appended to, one JSON per line
==========================  ======================================================================

A step is one of: ``{"say": text}`` (an answer message), ``{"think": text}``, ``{"write": {"path",
"text"}}`` (a file in its ``cwd``, reported as an ``edit`` tool call), ``{"permission": kind}``
(ask for a tool call of that kind; the outcome is reported as a thought), ``{"request": method}``
(any other request to the client; the error code is reported as a thought), ``{"model": {...}}``
(one model call to the base URL and key in ``FAKE_BASE_URL`` / ``FAKE_KEY`` with model
``FAKE_MODEL``, on ``FAKE_PROTOCOL``; ``fails`` / ``spend_refused`` plant the provider's answers;
a refused call ends the prompt with a JSON-RPC error, as a tool does after its retries),
``{"tool": {"name", "arguments"}}`` (a toolset call through the tool server it was given in
``session/new``), ``{"stderr": text}``, ``{"spawn": pid_file}``, ``{"hang": true}``,
``{"exit": code}``.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from oaf_engines.coding.toolset_server import ask_engine

FAIL_FIELD = "planted_fail"
SPEND_FIELD = "planted_spend_refused"

_script: dict[str, Any] = json.loads(Path(os.environ["FAKE_ACP_SCRIPT"]).read_text("utf-8"))
_ids = iter(range(1000, 1_000_000))
_session = {"id": "fake-ses-1", "cwd": ".", "servers": [], "loaded": False}
_stdin = sys.stdin


def _record(message: dict[str, Any]) -> None:
    path = _script.get("record")
    if path:
        with open(path, "a", encoding="utf-8") as out:
            out.write(json.dumps(message) + "\n")


def _send(message: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
    sys.stdout.flush()


def _read() -> dict[str, Any] | None:
    line = _stdin.readline()
    if not line:
        return None
    message: dict[str, Any] = json.loads(line)
    _record(message)
    return message


def _update(update: dict[str, Any]) -> None:
    _send({"method": "session/update", "params": {"sessionId": _session["id"], "update": update}})


def _text(kind: str, text: str) -> None:
    _update({"sessionUpdate": kind, "content": {"type": "text", "text": text}})


def _ask(method: str, params: dict[str, Any]) -> dict[str, Any]:
    """A request to the client, and its answer (notifications in between are recorded only)."""
    request_id = next(_ids)
    _send({"id": request_id, "method": method, "params": params})
    while True:
        message = _read()
        if message is None:
            sys.exit(3)
        if message.get("id") == request_id and "method" not in message:
            return message


def _model_call(spec: dict[str, Any]) -> int:
    protocol = os.environ.get("FAKE_PROTOCOL", "openai_chat")
    base = os.environ["FAKE_BASE_URL"]
    key = os.environ["FAKE_KEY"]
    body: dict[str, Any] = {
        "model": spec.get("model") or os.environ["FAKE_MODEL"],
        "messages": [{"role": "user", "content": "planted"}],
        "max_tokens": 16,
    }
    if spec.get("fails"):
        body[FAIL_FIELD] = True
    if spec.get("spend_refused"):
        body[SPEND_FIELD] = True
    if protocol == "anthropic_messages":
        url, headers = f"{base}/v1/messages", {"x-api-key": key}
    else:
        url, headers = f"{base}/chat/completions", {"authorization": f"Bearer {key}"}
    with httpx.Client(trust_env=False, timeout=30) as client:
        return client.post(url, headers=headers, json=body).status_code


def _socket_path() -> str:
    [server] = [s for s in _session["servers"] if s.get("name") == "oaf"]
    args = list(server["args"])
    return str(args[args.index("--socket") + 1])


def _prompt(request_id: Any) -> None:
    steps = _script.get("repair" if _session["loaded"] else "steps", [])
    for n, step in enumerate(steps):
        if "say" in step:
            _text("agent_message_chunk", step["say"])
        elif "think" in step:
            _text("agent_thought_chunk", step["think"])
        elif "write" in step:
            Path(_session["cwd"], step["write"]["path"]).write_text(step["write"]["text"])
            _update(
                {
                    "sessionUpdate": "tool_call",
                    "toolCallId": f"call-{n}",
                    "title": f"write {step['write']['path']}",
                    "kind": "edit",
                    "status": "completed",
                }
            )
        elif "permission" in step:
            answer = _ask(
                "session/request_permission",
                {
                    "sessionId": _session["id"],
                    "toolCall": {
                        "toolCallId": f"call-{n}",
                        "title": f"a {step['permission']} call",
                        "kind": step["permission"],
                    },
                    "options": [
                        {"optionId": "yes-once", "name": "Allow", "kind": "allow_once"},
                        {"optionId": "yes-always", "name": "Always", "kind": "allow_always"},
                        {"optionId": "no-once", "name": "Reject", "kind": "reject_once"},
                    ],
                },
            )
            outcome = answer.get("result", {}).get("outcome", {})
            chosen = outcome.get("optionId", outcome.get("outcome"))
            _text("agent_thought_chunk", f"permission {step['permission']}: {chosen}")
        elif "request" in step:
            answer = _ask(step["request"], {"sessionId": _session["id"]})
            code = answer.get("error", {}).get("code")
            _text("agent_thought_chunk", f"request {step['request']}: {code}")
        elif "model" in step:
            status = _model_call(step["model"])
            if status >= 400:
                _send(
                    {
                        "id": request_id,
                        "error": {"code": -32603, "message": f"API error {status}"},
                    }
                )
                return
        elif "tool" in step:
            answer = ask_engine(
                _socket_path(),
                {
                    "op": "call",
                    "name": step["tool"]["name"],
                    "arguments": step["tool"].get("arguments", {}),
                },
            )
            _update(
                {
                    "sessionUpdate": "tool_call",
                    "toolCallId": f"call-{n}",
                    "title": f"oaf {step['tool']['name']}",
                    "kind": "other",
                    "status": "failed" if answer.get("is_error") else "completed",
                }
            )
        elif "stderr" in step:
            sys.stderr.write(step["stderr"] + "\n")
            sys.stderr.flush()
        elif "spawn" in step:
            # A background child in the tool's process group, left running (a dev server, a
            # shell job); its pid goes to the named file.
            child = subprocess.Popen(
                ["sleep", "300"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            Path(step["spawn"]).write_text(str(child.pid))
        elif "hang" in step:
            # Busy until cancelled: a real tool still reads its stdin while it works.
            while (message := _read()) is not None:
                if message.get("method") == "session/cancel":
                    _send({"id": request_id, "result": {"stopReason": "cancelled"}})
                    return
            sys.exit(3)
        elif "exit" in step:
            sys.stdout.flush()
            os._exit(step["exit"])
    _send({"id": request_id, "result": {"stopReason": _script.get("stop", "end_turn")}})


def main() -> int:
    while (message := _read()) is not None:
        method = message.get("method")
        if method == "initialize":
            if _script.get("silent"):
                sys.stderr.write("planted: the tool is stuck before it answers\n")
                sys.stderr.flush()
                while True:
                    time.sleep(3600)
            _send(
                {
                    "id": message["id"],
                    "result": {
                        "protocolVersion": 1,
                        "agentCapabilities": {"loadSession": bool(_script.get("load_session"))},
                        "authMethods": [],
                    },
                }
            )
        elif method in ("session/new", "session/load"):
            params = message["params"]
            _session["cwd"] = params["cwd"]
            _session["servers"] = params.get("mcpServers", [])
            if method == "session/load":
                _session["loaded"] = True
                # A real tool replays the session's history before it answers.
                _text("agent_message_chunk", "replayed history, not an answer")
                _send({"id": message["id"], "result": {}})
            else:
                _send({"id": message["id"], "result": {"sessionId": _session["id"]}})
        elif method == "session/prompt":
            _prompt(message["id"])
        elif method == "session/cancel":
            return 0
        elif "id" in message and method is not None:
            _send({"id": message["id"], "error": {"code": -32601, "message": "unknown"}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
