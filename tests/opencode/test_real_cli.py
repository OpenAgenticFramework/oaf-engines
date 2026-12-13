# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The real opencode binary, end to end, against a stub provider route: no key, no network.

Collected only when the CLI is on ``PATH`` and ``OAF_REAL_CLI=1`` (``conftest.py``), with the
binary taken from the built ``images/engine-opencode``. The engine starts the real CLI with its
real arguments and its real configuration document; every model call goes through the engine's real
step gate to a stub that speaks the OpenAI chat streaming protocol and plays the agent; every
toolset call goes through the real stdio tool server. The stub's agent edits ``README.md`` with the
CLI's shell tool, saves it with the toolset's ``save_artifact``, and answers.

**What this proves that the fake CLI cannot.** The fake CLI is written from the same reading of
upstream as the engine is, so it cannot disprove that reading: it would agree with a wrong one. This
test is the one that can disagree — that the pinned binary accepts these flags, reads this
configuration, resolves the engine's provider without fetching anything, reaches the gate with its
per-box token (swapped by the gate for the broker token), starts the tool server from the document
and calls it, and that its ``--format json`` lines map to a finished run.

The stub's event shape is read from opencode 1.19.6's own decoder
(``packages/llm/src/protocols/openai-chat.ts``), and the tool it asks for is chosen from the tool
list the request carries rather than from a name guessed here.
"""

import json
import os
from pathlib import Path
from typing import Any

import httpx
from oaf_kernel.fakes.m07_engines import FakeInputSource

from oaf_engines.harness.record import RunRecord
from oaf_engines.opencode import EngineOpencode
from oaf_engines.opencode.cli import CLI_VERSION
from tests.fixtures import BROKER_TOKEN, MODEL_NAME
from tests.minimal.conftest import RecordingSink
from tests.opencode.conftest import RecordingPlatform, opencode_spec

#: The names this CLI may offer its shell tool under, most likely first.
SHELL_TOOLS = ("bash", "shell")
#: The toolset's tools, as this CLI names an outside tool server's (``<server>_<tool>``).
SAVE_ARTIFACT = "oaf_save_artifact"


def _sse(chunks: list[dict[str, Any]]) -> bytes:
    body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return (body + "data: [DONE]\n\n").encode()


def _text(text: str) -> list[dict[str, Any]]:
    return [
        {"choices": [{"delta": {"content": text}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 7}},
    ]


def _tool_call(name: str, arguments: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": f"call_{name}",
                                "function": {"name": name, "arguments": json.dumps(arguments)},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        },
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
        {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 7}},
    ]


class StubAgent:
    """The provider route: answers as an agent that edits the file, saves it, then finishes."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        tools = {
            (tool.get("function") or {}).get("name") for tool in body.get("tools") or [] if tool
        }
        self.requests.append(
            {
                "path": request.url.path,
                "key": request.headers.get("x-api-key"),
                "model": body.get("model"),
                "tools": sorted(name for name in tools if name),
                "answers": body.get("n"),
            }
        )
        # How far the agent has got: one assistant tool call per round already in the messages.
        done = sum(
            1
            for message in body.get("messages") or []
            if message.get("role") == "tool" or message.get("tool_calls")
        )
        shell = next((name for name in SHELL_TOOLS if name in tools), None)
        if done == 0 and shell is not None:
            chunks = _tool_call(shell, {"command": "sed -i 's/hello/hola/' README.md"})
        elif SAVE_ARTIFACT in tools and done <= 2:
            chunks = _tool_call(SAVE_ARTIFACT, {"path": "README.md"})
        else:
            chunks = _text("Done: saved README.md.")
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=_sse(chunks)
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

    engine = EngineOpencode(
        platform_factory=lambda spec: platform,
        gate_transport=httpx.MockTransport(stub),
        recover_run=no_record,
        box_env={"PATH": os.environ["PATH"]},
    )
    spec = opencode_spec(
        workspace,
        task_input={"message": "replace hello with hola in README.md and save it as an artifact"},
    )
    sink = RecordingSink(spec)
    outcome = await engine.start(spec, sink, FakeInputSource(spec.fencing, ()))
    lines = [e.payload.get("line", "") for e in sink.events]
    assert outcome.outcome == "finished", (outcome, lines[-15:], stub.requests)
    # Every call reached the broker route with the broker token, named the pinned model, and asked
    # for one answer (this CLI sends no ``n``, which the gate reads as one).
    assert stub.requests, "the CLI made no model call"
    assert {r["key"] for r in stub.requests} == {BROKER_TOKEN}
    assert {r["model"] for r in stub.requests} == {MODEL_NAME}
    assert {r["path"] for r in stub.requests} == {"/v1/chat/completions"}
    assert all(r["answers"] in (None, 1) for r in stub.requests), stub.requests
    # The toolset was started from the document and called through it.
    assert (workspace / "README.md").read_text() == "hola\n"
    [(name, _ctype, data)] = platform.saved
    assert name == "README.md" and b"hola" in data and b"hello" not in data
    assert outcome.files == ("fil_planted_1",)
    print("cli", CLI_VERSION, "calls", len(engine.llm_calls), "requests", stub.requests)
