# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The seam between the CLI-agnostic engine and one coding CLI, and the process behind it.

**This module is the whole of what a second CLI has to write.** The base adapter
(``coding.adapter``) knows nothing about a CLI's arguments, settings or output format; it knows
only the four answers in ``CodingCli``:

====================  ========================================================================
``key_source``        where the CLI must say its API key came from. The base stops the run when
                      the CLI names anything else: that is a login or a key helper, never the
                      per-box token the gate accepts (design 6.6, repo rule 2)
``tool_server_file``  write the file that tells the CLI to start the platform toolset's stdio
                      server (``coding.toolset_server``) on the engine's socket
``invocation``        the arguments, environment, working directory and stdin for one session:
                      what the base knows about it is a ``CliSession``
``mapper``            a ``StreamSource`` for one process's output (``coding.stream``)
====================  ========================================================================

Starting the process is **not** per-CLI: ``launch`` runs any of them as a child in its own process
group, so stopping it stops the tool server and every shell command it started, keeps the tail of
its stderr for the run's log, and reads its stdout as lines. A test passes a ``CliLauncher`` of its
own in its place.

**The environment is built, never inherited** (``ENV_PASSED``): whatever else the box was started
with -- a provider key put there by mistake, a login token, cloud credentials -- never reaches the
CLI or the agent's shell commands, which inherit the CLI's environment. Which settings carry the
gate's address and the per-box token is the CLI's own business, so ``build`` of them lives in the
per-CLI module; the rule that nothing else is copied lives here.
"""

import asyncio
import contextlib
import os
import signal
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

from pydantic import SecretStr

from oaf_engines.coding.stream import StreamSource

__all__ = [
    "DEFAULT_OUTPUT_CEILING",
    "ENV_PASSED",
    "CliInvocation",
    "CliLauncher",
    "CliProcess",
    "CliRefused",
    "CliSession",
    "CodingCli",
    "launch",
]

#: The only variables copied from the box's environment. None holds a secret.
ENV_PASSED: tuple[str, ...] = ("PATH", "LANG", "LC_ALL", "TZ")

#: How much of the CLI's stderr is kept for the run's log when it exits badly.
_STDERR_TAIL = 4096
#: How long the CLI gets to stop on SIGTERM before SIGKILL.
_KILL_GRACE_S = 5.0
#: The longest stdout line read from the CLI.
_LINE_LIMIT = 16 * 1024 * 1024

#: What the step gate bounds a model call to when the **agent** declares no output cap of its own
#: (``m06_agents.ModelSettings.max_tokens`` is optional and defaults to ``None``, as does the run's
#: ``max_spend``, so an uncapped agent would otherwise have no token brake at all and the broker no
#: spending one). A CLI whose own ceiling is lower says so by overriding ``output_ceiling``; this
#: is the value for one that does not, and it is deliberately a number this repository commits to
#: rather than a reading of any CLI's internals.
DEFAULT_OUTPUT_CEILING = 32000


class CliRefused(Exception):
    """A CLI that must not be started in this workspace, and why, in words for the run's error."""


@dataclass(frozen=True)
class CliInvocation:
    """One start of the CLI. ``env`` holds the CLI's token, so ``repr`` names keys only."""

    argv: tuple[str, ...]
    env: Mapping[str, str] = field(repr=False)
    cwd: str
    stdin: str = field(repr=False)

    def __repr__(self) -> str:
        return f"CliInvocation(argv={self.argv!r}, env_keys={sorted(self.env)!r}, cwd={self.cwd!r})"


@dataclass(frozen=True)
class CliSession:
    """What the base engine knows about one CLI session, for the per-CLI part to turn into an
    invocation. Everything in it the base owns: the gate's address and the token only the gate
    accepts, the pinned model, a ``HOME`` that is new and empty per run, the toolset's file, the
    system prompt as a file, and the run's workspace."""

    model: str
    gate_url: str
    cli_token: SecretStr = field(repr=False)
    max_tokens: int | None
    home: Path
    tool_servers: Path
    system_prompt_file: Path | None
    session_id: str
    workspace: str
    #: The box's own environment, the only source ``ENV_PASSED`` is copied from.
    box_env: Mapping[str, str] = field(repr=False, default_factory=dict)
    #: The gate serves OpenAI's Responses API (``protocols.OPENAI_RESPONSES``), so the CLI must
    #: call ``<gate_url>/responses`` rather than the chat API.
    openai_responses: bool = False


class CliProcess(Protocol):
    """A running CLI: its stdout lines, its exit, and a way to end it."""

    def lines(self) -> AsyncIterator[str]: ...

    async def wait(self) -> int: ...

    async def kill(self) -> None: ...

    @property
    def stderr_tail(self) -> str: ...


CliLauncher = Callable[[CliInvocation], Awaitable[CliProcess]]


@runtime_checkable
class CodingCli(Protocol):
    """One coding CLI, as the base engine needs it. See the module docstring.

    ``runtime_checkable`` so a test can assert a per-CLI class answers the whole seam (the names
    only: what each one must do is in the docstrings above)."""

    @property
    def key_source(self) -> str:
        """Where the CLI must say its API key came from."""
        ...

    @property
    def output_ceiling(self) -> int:
        """The most output tokens one model call of this CLI may ask for when the agent declares
        no cap. The gate enforces the agent's own cap when the agent declares one, and this only
        when it does not -- never the smaller of the two, so an agent may legitimately ask for more
        than this -- and refuses a call asking for more than whichever applies. It has to be
        enforced there and not here, because the CLI is in the box with the agent and the gate is
        the only part of this that the agent's shell cannot reach."""
        ...

    @property
    def speaks_openai_responses(self) -> bool:
        """Whether this CLI can call OpenAI's Responses API when ``CliSession.openai_responses``
        says so. The gate serves it only to a CLI that can; any other gets the chat API."""
        ...

    def tool_server_file(self, directory: Path, *, socket_path: str) -> Path:
        """Write the CLI's tool-server file and answer its path."""
        ...

    def invocation(self, session: CliSession, *, stdin: str, resume: bool) -> CliInvocation:
        """One start of the CLI. ``resume`` continues the session rather than starting it (the
        structured repair turn is a second start of the same session). Raises ``CliRefused`` when
        this CLI must not be started in this workspace."""
        ...

    def mapper(self) -> StreamSource:
        """A reader for one process's output stream."""
        ...

    async def launch(self, invocation: CliInvocation) -> CliProcess:
        """Start the CLI. Usually ``launch`` below; a test passes its own."""
        ...


class _Subprocess:
    def __init__(self, process: asyncio.subprocess.Process) -> None:
        self._process = process
        self._tail = bytearray()
        self._stderr = asyncio.create_task(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        stream = self._process.stderr
        if stream is None:
            return
        while chunk := await stream.read(4096):
            self._tail += chunk
            del self._tail[:-_STDERR_TAIL]

    @property
    def stderr_tail(self) -> str:
        return self._tail.decode("utf-8", errors="replace")

    async def lines(self) -> AsyncIterator[str]:
        stream = self._process.stdout
        if stream is None:
            return
        while True:
            try:
                raw = await stream.readline()
            except ValueError:
                # A line longer than the limit: what was read is dropped, the stream goes on.
                continue
            if not raw:
                return
            yield raw.decode("utf-8", errors="replace")

    async def wait(self) -> int:
        code = await self._process.wait()
        with contextlib.suppress(asyncio.CancelledError):
            await self._stderr
        return code

    async def kill(self) -> None:
        if self._process.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self._process.pid, signal.SIGTERM)
        try:
            await asyncio.wait_for(self._process.wait(), _KILL_GRACE_S)
        except TimeoutError:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(self._process.pid, signal.SIGKILL)
            await self._process.wait()


async def launch(invocation: CliInvocation) -> CliProcess:
    """The default ``CliLauncher``: the CLI as a child process in its own process group, so
    stopping it stops the tool server and every shell command it started."""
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
    assert process.stdin is not None
    process.stdin.write(invocation.stdin.encode("utf-8"))
    with contextlib.suppress(ConnectionError):
        await process.stdin.drain()
    process.stdin.close()
    return _Subprocess(process)
