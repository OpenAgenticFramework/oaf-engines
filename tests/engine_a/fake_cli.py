# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A stand-in for opencode, for every test of this engine that does not run the real one.

It is started by ``EngineA`` exactly as the real CLI is (a ``CliInvocation``: arguments,
built environment, workspace, task on stdin) and behaves as the real one does on the outside:

* it reads **its whole configuration from ``OPENCODE_CONFIG_CONTENT``**, as the real CLI does, and
  uses nothing else: a test that breaks the configuration breaks this CLI the same way.
* a **model call** is an HTTP request to the configured provider's ``baseURL`` +
  ``/chat/completions``, with its ``apiKey`` as a bearer token and the configured model's own name
  in the body — which is the OpenAI chat protocol, so it goes through the engine's real step gate
  to the gate's upstream (a mock provider route in these tests). An error answer ends the session
  with an error line, as the real CLI does after its retries.
* a **tool call** goes to the platform toolset through the socket named in the configuration's
  ``mcp`` entry, with the same client function the stdio tool server uses.
* its stdout is the CLI's ``--format json``: one JSON object per line, each with a ``type``, the
  session id and the message part (opencode 1.19.6, ``packages/opencode/src/cli/cmd/run.ts``).
  There is **no closing line**: the real CLI's loop ends when the session goes idle.

What it does is a **script** of the steps below, one script per start; a start with ``--continue``
(the structured repair turn) plays ``repair`` instead. Every token here is planted.
"""

import asyncio
import contextlib
import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from oaf_engines.coding.cli import DEFAULT_OUTPUT_CEILING
from oaf_engines.coding.toolset_server import ask_engine
from oaf_engines.engine_a.cli import RESPONSES_PACKAGE, CliInvocation, CliProcess
from tests.coding.provider import FAIL_FIELD, SPEND_FIELD

#: Where the real CLI posts a model call, under the configured provider's base URL. It is the
#: default for every fake start; ``call_path`` overrides it, which is how a test drives a CLI
#: posting a path the run's protocol does not serve -- a real failure mode, since the path the gate
#: answers on is the run's protocol's and not the CLI's habit.
CHAT_PATH = "/chat/completions"
#: Where it posts instead when the configuration names OpenAI's own package, as the real CLI does
#: (measured on the release image, oaf-engines#87), with the Responses API's body.
RESPONSES_PATH = "/responses"

# The planted body fields are defined beside the route that reads them, so the fake and the route
# cannot drift (``tests.coding.provider``).

#: The session id this CLI makes for itself. The real one makes its own too, which is why the
#: engine continues the repair turn with ``--continue`` rather than with an id of its own.
SESSION_ID = "ses_planted_opencode"


@dataclass(frozen=True)
class Say:
    """An assistant text part, finished. The last one of a run is the run's answer."""

    text: str


@dataclass(frozen=True)
class Model:
    """One model call through the configured base URL. ``fails``: the provider answers 500.
    ``spend_refused``: the broker refuses it for the run's max spend. ``model``: a model other than
    the configured one (the gate must refuse it). ``answers``: ask the provider for this many
    answers in one call (``n``; the gate must refuse anything but one). ``tokens``: the counts the
    step reports, or ``reports_tokens=False`` for a step that reports none — which the real CLI's
    schema does not allow, and a stream from another version might."""

    fails: bool = False
    spend_refused: bool = False
    model: str | None = None
    answers: int | None = None
    tokens: dict[str, Any] | None = None
    reports_tokens: bool = True


@dataclass(frozen=True)
class Tool:
    """One call of a toolset tool, by the name the toolset lists."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Crash:
    """Exit with ``code`` and no text part."""

    code: int = 1


@dataclass(frozen=True)
class Hang:
    """Wait until killed."""


Step = Say | Model | Tool | Crash | Hang


def _config(invocation: CliInvocation) -> dict[str, Any]:
    """The configuration the engine gave this CLI, read where the real CLI reads it."""
    return dict(json.loads(invocation.env["OPENCODE_CONFIG_CONTENT"]))


def _provider(config: dict[str, Any]) -> dict[str, Any]:
    """The one configured provider: its id, base URL, key and model."""
    providers = config["provider"]
    [(provider_id, provider)] = list(providers.items())
    [(model_id, model)] = list(provider["models"].items())
    return {
        "id": provider_id,
        "base_url": provider["options"]["baseURL"],
        "api_key": provider["options"]["apiKey"],
        "model": model_id,
        "npm": provider["npm"],
        # What the real CLI puts in each call's ``max_tokens``: the cap the engine wrote into this
        # model's ``limit.output``, and its own ceiling when the agent declared none. Measured
        # against opencode 1.19.6 -- an uncapped agent's three calls each carried 32000 -- and the
        # fake has to carry it too, because the gate refuses a call that names no output limit.
        "max_tokens": (model.get("limit") or {}).get("output") or DEFAULT_OUTPUT_CEILING,
    }


def _socket_path(config: dict[str, Any]) -> str:
    server = config["mcp"]["oaf"]
    command = server["command"]
    return str(command[command.index("--socket") + 1])


class FakeProcess:
    def __init__(
        self, invocation: CliInvocation, script: Sequence[Step], call_path: str | None = None
    ) -> None:
        self.invocation = invocation
        self.config = _config(invocation)
        self.provider = _provider(self.config)
        self.responses = self.provider["npm"] == RESPONSES_PACKAGE
        self.call_path = call_path or (RESPONSES_PATH if self.responses else CHAT_PATH)
        self.script = tuple(script)
        self._lines: asyncio.Queue[str | None] = asyncio.Queue()
        self._code: int | None = None
        self._part = 0
        self._task = asyncio.get_running_loop().create_task(self._play())
        self.tool_answers: list[dict[str, Any]] = []
        self.model_answers: list[int] = []

    @property
    def stderr_tail(self) -> str:
        return "planted stderr line"

    def _emit(self, kind: str, **data: Any) -> None:
        self._lines.put_nowait(
            json.dumps({"type": kind, "timestamp": 1, "sessionID": SESSION_ID, **data})
        )

    def _emit_part(self, kind: str, part_type: str, **part: Any) -> None:
        self._part += 1
        self._emit(
            kind,
            part={
                "id": f"prt_{self._part}",
                "sessionID": SESSION_ID,
                "messageID": "msg_planted",
                "type": part_type,
                **part,
            },
        )

    async def _play(self) -> None:
        code = 0
        try:
            self._emit_part("step_start", "step-start")
            for step in self.script:
                match step:
                    case Say(text=text):
                        self._emit_part("text", "text", text=text, time={"start": 1, "end": 2})
                    case Model(
                        fails=fails,
                        spend_refused=spend_refused,
                        model=model,
                        answers=answers,
                        tokens=tokens,
                        reports_tokens=reports_tokens,
                    ):
                        status = await self._model_call(fails, model, spend_refused, answers)
                        self.model_answers.append(status)
                        if status >= 400:
                            self._emit(
                                "error",
                                error={
                                    "name": "APIError",
                                    "data": {
                                        "message": f"API error {status}",
                                        "statusCode": status,
                                        "isRetryable": False,
                                    },
                                },
                            )
                            code = 1
                            return
                        counts = (
                            {}
                            if not reports_tokens
                            else {
                                "tokens": tokens
                                or {
                                    "input": 3,
                                    "output": 1,
                                    "reasoning": 0,
                                    "cache": {"read": 0, "write": 0},
                                }
                            }
                        )
                        self._emit_part(
                            "step_finish", "step-finish", reason="stop", cost=0, **counts
                        )
                    case Tool(name=name, arguments=arguments):
                        answer = await asyncio.to_thread(
                            ask_engine,
                            _socket_path(self.config),
                            {"op": "call", "name": name, "arguments": arguments},
                        )
                        self.tool_answers.append(answer)
                        state: dict[str, Any] = {"status": "completed", "input": arguments}
                        if answer.get("is_error"):
                            state = {
                                "status": "error",
                                "input": arguments,
                                "error": {
                                    "type": "unknown",
                                    "message": str(answer.get("text", "")),
                                },
                            }
                        self._emit_part(
                            "tool_use",
                            "tool",
                            callID=f"call_{self._part}",
                            tool=f"oaf_{name}",
                            state=state,
                        )
                    case Crash(code=crash):
                        code = crash
                        return
                    case Hang():
                        await asyncio.Event().wait()
        finally:
            self._code = code
            self._lines.put_nowait(None)

    async def _model_call(
        self,
        fails: bool,
        model: str | None,
        spend_refused: bool = False,
        answers: int | None = None,
    ) -> int:
        body: dict[str, Any]
        if self.responses:
            body = {
                "model": model or self.provider["model"],
                "input": [{"role": "user", "content": "planted"}],
                "stream": True,
                "store": False,
                "max_output_tokens": self.provider["max_tokens"],
            }
        else:
            body = {
                "model": model or self.provider["model"],
                "messages": [{"role": "user", "content": "planted"}],
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_tokens": self.provider["max_tokens"],
            }
        if answers is not None:
            body["n"] = answers
        if fails:
            body[FAIL_FIELD] = True
        if spend_refused:
            body[SPEND_FIELD] = True
        async with httpx.AsyncClient(trust_env=False) as client:
            response = await client.post(
                f"{self.provider['base_url']}{self.call_path}",
                headers={"authorization": f"Bearer {self.provider['api_key']}"},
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
    """A ``CliLauncher``: each start plays ``script``, or ``repair`` when it continues the
    session."""

    def __init__(
        self,
        script: Sequence[Step],
        repair: Sequence[Step] = (),
        call_path: str | None = None,
    ) -> None:
        self.script = tuple(script)
        self.repair = tuple(repair)
        self.call_path = call_path
        self.invocations: list[CliInvocation] = []
        self.processes: list[FakeProcess] = []

    async def __call__(self, invocation: CliInvocation) -> CliProcess:
        self.invocations.append(invocation)
        script = self.repair if "--continue" in invocation.argv else self.script
        process = FakeProcess(invocation, script, self.call_path)
        self.processes.append(process)
        return process
