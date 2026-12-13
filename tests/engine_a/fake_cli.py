# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A stand-in for the coding CLI, for every engine A test that does not run the real one.

It is started by ``EngineA`` exactly as the real CLI is (a ``CliInvocation``: arguments, built
environment, workspace, task on stdin) and behaves as the real one does on the outside:

* a **model call** is an HTTP request to ``ANTHROPIC_BASE_URL`` with ``ANTHROPIC_API_KEY`` as its
  ``x-api-key`` and ``ANTHROPIC_MODEL`` as its model, so it goes through the engine's real step gate
  to the gate's upstream (a mock provider route in these tests). An error answer ends the session
  with an error result, as the real CLI does after its retries. ``call_path`` is the path it posts
  to: the real CLI speaks the Anthropic protocol, and a run whose route names another one is served
  by the gate on that protocol's path, so a test of one passes its path here.
* a **tool call** goes to the platform toolset through the socket named in the tool-server file
  passed with ``--mcp-config``, with the same client function the stdio tool server uses.
* its stdout is the CLI's ``stream-json``: an init line, assistant lines, tool result lines, and a
  result line.

What it does is a **script** of the steps below, one script per start; a start with ``--resume``
(the structured repair turn) plays ``repair`` instead. Every token here is planted.
"""

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from oaf_kernel.errors import error_body

from oaf_engines.coding.toolset_server import ask_engine
from oaf_engines.engine_a.cli import CliInvocation, CliProcess

#: Where the real CLI posts a model call: the Anthropic protocol's path, with the beta marker it
#: sends. ``ANTHROPIC_CALL_PATH`` is the default for every fake start.
ANTHROPIC_CALL_PATH = "/v1/messages?beta=true"

#: The body field the mock provider route reads to answer an error instead of a message.
FAIL_FIELD = "planted_fail"
#: The body field the mock route reads to answer as the broker does for a call over the run's max
#: spend (oaf-runner#73): ``403`` with the kernel error body ``broker.max_spend_reached``.
SPEND_FIELD = "planted_spend_refused"


@dataclass(frozen=True)
class Say:
    """An assistant text line."""

    text: str


@dataclass(frozen=True)
class Model:
    """One model call through the base URL. ``fails``: the provider answers 500.
    ``spend_refused``: the broker refuses it for the run's max spend."""

    fails: bool = False
    spend_refused: bool = False
    model: str | None = None  # another model than the pinned one (the gate must refuse it)


@dataclass(frozen=True)
class Tool:
    """One call of a toolset tool, by the name the toolset lists."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Finish:
    text: str
    usage: dict[str, int] | None = None


@dataclass(frozen=True)
class Crash:
    """Exit with ``code`` and no result line."""

    code: int = 1


@dataclass(frozen=True)
class Hang:
    """Wait until killed."""


Step = Say | Model | Tool | Finish | Crash | Hang


def mock_provider(seen: list[dict[str, Any]] | None = None) -> httpx.MockTransport:
    """The provider route behind the gate: a message for every call, 500 when asked to fail, and
    the broker's own max-spend refusal when asked for it.

    ``seen`` collects each request as the route received it: the URL and the headers it carried,
    which is how a test checks what reached the broker."""

    def answer(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content or b"{}")
        if seen is not None:
            seen.append({"url": str(request.url), "headers": dict(request.headers), "body": body})
        if body.get(SPEND_FIELD):
            return httpx.Response(
                403,
                json=error_body("broker.max_spend_reached", language="en", request_id="req_x"),
            )
        if body.get(FAIL_FIELD):
            return httpx.Response(500, json={"type": "error", "error": {"type": "api_error"}})
        return httpx.Response(
            200,
            json={
                "id": "msg_planted",
                "type": "message",
                "role": "assistant",
                "model": body.get("model"),
                "content": [{"type": "text", "text": "ok"}],
                # Both namings in one answer, so the same route serves a gate reading Anthropic's
                # names and one reading the OpenAI protocol's (``coding.protocols``).
                "usage": {
                    "input_tokens": 3,
                    "output_tokens": 1,
                    "prompt_tokens": 3,
                    "completion_tokens": 1,
                },
            },
        )

    return httpx.MockTransport(answer)


def _socket_path(argv: Sequence[str]) -> str:
    config = Path(argv[list(argv).index("--mcp-config") + 1])
    server = json.loads(config.read_text("utf-8"))["mcpServers"]["oaf"]
    args = server["args"]
    return str(args[args.index("--socket") + 1])


class FakeProcess:
    def __init__(
        self,
        invocation: CliInvocation,
        script: Sequence[Step],
        call_path: str = ANTHROPIC_CALL_PATH,
    ) -> None:
        self.invocation = invocation
        self.call_path = call_path
        self.script = tuple(script)
        self._lines: asyncio.Queue[str | None] = asyncio.Queue()
        self._code: int | None = None
        self._task = asyncio.get_running_loop().create_task(self._play())
        self.tool_answers: list[dict[str, Any]] = []
        self.model_answers: list[int] = []

    @property
    def stderr_tail(self) -> str:
        return "planted stderr line"

    def _emit(self, line: dict[str, Any]) -> None:
        self._lines.put_nowait(json.dumps(line))

    async def _play(self) -> None:
        env = self.invocation.env
        argv = self.invocation.argv
        session = argv[argv.index("--resume") + 1] if "--resume" in argv else "planted-session"
        self._emit(
            {
                "type": "system",
                "subtype": "init",
                "session_id": session,
                "model": env.get("ANTHROPIC_MODEL"),
                "apiKeySource": "ANTHROPIC_API_KEY",
                "mcp_servers": [{"name": "oaf", "status": "connected"}],
            }
        )
        code = 0
        try:
            for n, step in enumerate(self.script):
                match step:
                    case Say(text=text):
                        self._emit(
                            {
                                "type": "assistant",
                                "message": {
                                    "id": f"msg_{n}",
                                    "model": env.get("ANTHROPIC_MODEL"),
                                    "content": [{"type": "text", "text": text}],
                                },
                            }
                        )
                    case Model(fails=fails, spend_refused=spend_refused, model=model):
                        status = await self._model_call(fails, model, spend_refused)
                        self.model_answers.append(status)
                        if status >= 400:
                            self._emit(
                                {
                                    "type": "result",
                                    "subtype": "error_during_execution",
                                    "is_error": True,
                                    "result": f"API Error: {status}",
                                    "session_id": session,
                                }
                            )
                            code = 1
                            return
                    case Tool(name=name, arguments=arguments):
                        self._emit(
                            {
                                "type": "assistant",
                                "message": {
                                    "id": f"msg_{n}",
                                    "content": [
                                        {
                                            "type": "tool_use",
                                            "id": f"tu_{n}",
                                            "name": f"mcp__oaf__{name}",
                                            "input": arguments,
                                        }
                                    ],
                                },
                            }
                        )
                        answer = await asyncio.to_thread(
                            ask_engine,
                            _socket_path(argv),
                            {"op": "call", "name": name, "arguments": arguments},
                        )
                        self.tool_answers.append(answer)
                        self._emit(
                            {
                                "type": "user",
                                "message": {
                                    "content": [
                                        {
                                            "type": "tool_result",
                                            "tool_use_id": f"tu_{n}",
                                            "content": answer.get("text", ""),
                                            "is_error": bool(answer.get("is_error")),
                                        }
                                    ]
                                },
                            }
                        )
                    case Finish(text=text, usage=usage):
                        line: dict[str, Any] = {
                            "type": "result",
                            "subtype": "success",
                            "is_error": False,
                            "result": text,
                            "session_id": session,
                        }
                        if usage is not None:
                            line["usage"] = usage
                        self._emit(line)
                        return
                    case Crash(code=crash):
                        code = crash
                        return
                    case Hang():
                        await asyncio.Event().wait()
        finally:
            self._code = code
            self._lines.put_nowait(None)

    async def _model_call(self, fails: bool, model: str | None, spend_refused: bool = False) -> int:
        env = self.invocation.env
        body: dict[str, Any] = {
            "model": model or env.get("ANTHROPIC_MODEL"),
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "planted"}],
        }
        if fails:
            body[FAIL_FIELD] = True
        if spend_refused:
            body[SPEND_FIELD] = True
        async with httpx.AsyncClient(trust_env=False) as client:
            response = await client.post(
                f"{env['ANTHROPIC_BASE_URL']}{self.call_path}",
                headers={"x-api-key": env["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
                json=body,
            )
        return response.status_code

    async def lines(self) -> AsyncIterator[str]:
        while (line := await self._lines.get()) is not None:
            yield line

    async def wait(self) -> int:
        with contextlib.suppress(asyncio.CancelledError):
            await self._task
        return -15 if self._code is None else self._code

    async def kill(self) -> None:
        if not self._task.done():
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._code = -15


class FakeCli:
    """A ``CliLauncher``: each start plays ``script``, or ``repair`` when it resumes the session."""

    def __init__(
        self,
        script: Sequence[Step],
        repair: Sequence[Step] = (),
        call_path: str = ANTHROPIC_CALL_PATH,
    ) -> None:
        self.script = tuple(script)
        self.repair = tuple(repair)
        self.call_path = call_path
        self.invocations: list[CliInvocation] = []
        self.processes: list[FakeProcess] = []

    async def __call__(self, invocation: CliInvocation) -> CliProcess:
        self.invocations.append(invocation)
        script = self.repair if "--resume" in invocation.argv else self.script
        process = FakeProcess(invocation, script, self.call_path)
        self.processes.append(process)
        return process
