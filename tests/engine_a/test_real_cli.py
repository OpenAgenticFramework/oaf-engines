# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The real coding CLI, end to end, against a stub provider route: exit line 4's shape with no key.

Collected only when the CLI is on ``PATH`` and ``OAF_REAL_CLI=1`` (``conftest.py``):
with the binary taken from the built ``images/engine-a``. The engine starts the real CLI with its
real arguments and environment; every model call goes through the engine's real step gate to a stub
that speaks the provider's streaming protocol and plays the agent; every toolset call goes through
the real stdio tool server. The stub's agent edits ``README.md`` with the CLI's shell tool, saves it
with ``save_artifact``, and answers.

What this proves that the fake CLI cannot: the pinned CLI accepts these flags, reaches the gate with
its per-box token (swapped by the gate for the broker token), starts the tool server from the
tool-server file and calls it, and its ``stream-json`` maps to a finished run.
"""

import json
import os
from pathlib import Path
from typing import Any

import httpx
from oaf_kernel.fakes.m07_engines import FakeInputSource

from oaf_engines.engine_a import EngineA
from oaf_engines.engine_a.cli import CLI_VERSION
from oaf_engines.harness.record import RunRecord
from tests.engine_a.conftest import RecordingPlatform, engine_a_spec
from tests.fixtures import BROKER_TOKEN, MODEL_NAME
from tests.minimal.conftest import RecordingSink


def _sse(model: str, block: dict[str, Any], delta: dict[str, Any], stop: str) -> bytes:
    events = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_stub",
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 12, "output_tokens": 1},
                },
            },
        ),
        (
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": block},
        ),
        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": delta}),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop, "stop_sequence": None},
                "usage": {"output_tokens": 7},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {e}\ndata: {json.dumps(d)}\n\n" for e, d in events).encode()


class StubAgent:
    """The provider route: answers as an agent that edits the file, saves it, then finishes."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        self.requests.append(
            {
                "path": request.url.path,
                "key": request.headers.get("x-api-key"),
                "model": body.get("model"),
                "tools": [t.get("name") for t in body.get("tools") or []],
            }
        )
        model = body.get("model", MODEL_NAME)
        if request.url.path.endswith("/count_tokens"):
            return httpx.Response(200, json={"input_tokens": 12})
        results = sum(
            1
            for message in body.get("messages", [])
            if isinstance(message.get("content"), list)
            for part in message["content"]
            if isinstance(part, dict) and part.get("type") == "tool_result"
        )
        tools = {t.get("name") for t in body.get("tools") or []}
        if "Bash" in tools and results == 0:
            command = {"command": "sed -i 's/hello/hola/' README.md", "description": "edit"}
            block = {"type": "tool_use", "id": "toolu_1", "name": "Bash", "input": {}}
            delta = {"type": "input_json_delta", "partial_json": json.dumps(command)}
            stream = _sse(model, block, delta, "tool_use")
        elif "mcp__oaf__save_artifact" in tools and results == 1:
            block = {
                "type": "tool_use",
                "id": "toolu_2",
                "name": "mcp__oaf__save_artifact",
                "input": {},
            }
            delta = {"type": "input_json_delta", "partial_json": json.dumps({"path": "README.md"})}
            stream = _sse(model, block, delta, "tool_use")
        else:
            block = {"type": "text", "text": ""}
            stream = _sse(
                model, block, {"type": "text_delta", "text": "Done: saved README.md."}, "end_turn"
            )
        if body.get("stream"):
            return httpx.Response(
                200, headers={"content-type": "text/event-stream"}, content=stream
            )
        return httpx.Response(
            200,
            json={
                "id": "msg_stub",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )


async def test_the_real_cli_edits_a_file_and_saves_it_through_the_gate_and_toolset(
    tmp_path: Path,
) -> None:
    workspace = tmp_path / "w"
    workspace.mkdir()
    (workspace / "README.md").write_text("hello\n")
    stub = StubAgent()
    platform = RecordingPlatform()

    async def no_record(spec: Any) -> RunRecord:
        return RunRecord()

    engine = EngineA(
        platform_factory=lambda spec: platform,
        gate_transport=httpx.MockTransport(stub),
        recover_run=no_record,
        box_env={"PATH": os.environ["PATH"]},
    )
    spec = engine_a_spec(
        workspace,
        task_input={"message": "replace hello with hola in README.md and save it as an artifact"},
    )
    sink = RecordingSink(spec)
    outcome = await engine.start(spec, sink, FakeInputSource(spec.fencing, ()))
    lines = [e.payload.get("line", "") for e in sink.events]
    assert outcome.outcome == "finished", (outcome, lines[-15:], stub.requests)
    assert f"model {MODEL_NAME}, platform toolset connected" in " ".join(lines)
    assert (workspace / "README.md").read_text() == "hola\n"
    [(name, _ctype, data)] = platform.saved
    assert name == "README.md" and b"hola" in data and b"hello" not in data
    assert outcome.files == ("fil_planted_1",)
    assert {r["key"] for r in stub.requests} == {BROKER_TOKEN}
    assert {r["model"] for r in stub.requests} == {MODEL_NAME}
    print("cli", CLI_VERSION, "calls", len(engine.llm_calls), "requests", stub.requests)
