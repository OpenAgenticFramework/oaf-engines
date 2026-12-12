# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""How **this** coding CLI is started: its arguments, its settings, its tool-server file.

This module and ``engine_a.stream_map`` are the per-CLI half of engine A (the seam is
``coding.cli``); everything else -- the step gate, the toolset, the toolset server, the adapter --
is CLI-agnostic and lives under ``oaf_engines.coding``. ``ClaudeCodeCli`` at the bottom is what the
base engine is given.

**Pointed at the broker, and at nothing else** (ADR 0019 rule 1, repo rule 1). The CLI's base-URL
setting is the engine's step gate, which forwards to the run's provider broker route
(``coding.gate``), and its API-key setting is a **token of its own, random per box**, which only
the gate accepts. The gate swaps it for the broker token, so the broker token is never in the CLI's
environment, nor in that of the agent's shell commands. Its environment is **built**, never
inherited: only ``ENV_PASSED`` is copied from the box's own, so whatever else the box was started
with — a provider key put there by mistake, a login token, cloud credentials — never reaches the CLI
or the agent's shell commands, which inherit the CLI's environment.

**Never a subscription login** (design 6.6, repo rule 2). The CLI runs with ``--bare``, under which
it authenticates strictly with the API-key setting and never reads a login or a keychain; with
``--setting-sources user`` and a ``HOME`` that is a new, empty directory per run, so no settings
file in the image or the workspace can name another key, another address or a key helper. The
image carries no login state (``images/engine-a``; ``--self-test`` checks it). If the CLI still says
its key came from anywhere but that setting, the adapter stops it.

**Non-interactive.** ``-p`` with the task on stdin, ``--output-format stream-json`` (one JSON line
per event, ``engine_a.stream_map``), ``--permission-mode dontAsk`` with an explicit tool list: the
CLI's file and shell tools inside the workspace, and the platform toolset, and nothing that asks a
person at a terminal nobody is at.
"""

import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path

from pydantic import SecretStr

from oaf_engines.coding.cli import (
    ENV_PASSED,
    CliInvocation,
    CliLauncher,
    CliProcess,
    CliSession,
    launch,
)
from oaf_engines.coding.stream import StreamSource
from oaf_engines.coding.toolset_server import SERVER_NAME, TOOLSET_SERVER_MODULE
from oaf_engines.engine_a.stream_map import StreamMapper

__all__ = [
    "BUILTIN_TOOLS",
    "CLI_COMMAND",
    "CLI_PACKAGE",
    "CLI_VERSION",
    "ENV_PASSED",
    "EXPECTED_KEY_SOURCE",
    "LOGIN_SETTINGS",
    "ClaudeCodeCli",
    "CliInvocation",
    "CliLauncher",
    "CliProcess",
    "build_argv",
    "build_env",
    "launch",
    "login_state",
    "write_tool_servers",
]

#: The vendor's public package and the version the image installs (phase 3 Gaps 20, decision D4).
#: The version is the one ADR 0019's spike measured working through the broker.
CLI_PACKAGE = "@anthropic-ai/claude-code"
CLI_VERSION = "2.1.312"
#: The command the package installs.
CLI_COMMAND = "claude"

#: Where this CLI must say its API key came from: the API-key setting, which holds its per-box
#: token. Anything else is a login or a key helper, and the run is stopped.
EXPECTED_KEY_SOURCE = "ANTHROPIC_API_KEY"

#: The CLI's own tools the agent gets: files and a shell, inside the box. No web tools: the box
#: reaches the outside only through broker routes, and a tool that cannot work is noise.
BUILTIN_TOOLS: tuple[str, ...] = ("Bash", "Edit", "Glob", "Grep", "Read", "Write")

#: Settings that would give the CLI a credential other than its per-box token, or another place to
#: send it. Never copied (the environment is built from ``ENV_PASSED`` only); listed so a test can
#: plant each one in the box's environment and see it stay out.
LOGIN_SETTINGS: tuple[str, ...] = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_VERTEX",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_BEARER_TOKEN_BEDROCK",
    "GOOGLE_APPLICATION_CREDENTIALS",
)

#: The CLI's model settings: every one names the pinned model, so the CLI has no other model to
#: pick for a side task (the gate refuses one it picks anyway).
_MODEL_SETTINGS: tuple[str, ...] = (
    "ANTHROPIC_MODEL",
    "ANTHROPIC_SMALL_FAST_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "CLAUDE_CODE_SUBAGENT_MODEL",
)

#: Nothing but model calls leaves the CLI: no telemetry, error reports, update checks or other
#: background traffic (the network refuses it anyway; the CLI should not depend on it).
_QUIET: dict[str, str] = {
    "DISABLE_TELEMETRY": "1",
    "DISABLE_ERROR_REPORTING": "1",
    "DISABLE_AUTOUPDATER": "1",
    "DISABLE_NON_ESSENTIAL_MODEL_CALLS": "1",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    # "Ask the human" waits for a person; the CLI must not give up on the tool first. M09 owns
    # the run's time limit and stops the box when it is reached.
    "MCP_TOOL_TIMEOUT": str(7 * 24 * 3600 * 1000),
    "MCP_TIMEOUT": "30000",
}

#: Where the CLI keeps a login, relative to a home directory.
_LOGIN_FILES: tuple[str, ...] = (".claude", ".claude.json", ".config/claude")


def login_state(homes: "tuple[Path, ...] | None" = None) -> list[str]:
    """Every login file or directory the CLI would read under ``homes`` (default: ``/root``, every
    ``/home/*`` and ``$HOME``). The engine A image must have none; each run's CLI gets a new, empty
    ``HOME`` besides."""
    if homes is None:
        candidates = [Path("/root"), *sorted(Path("/home").glob("*"))]
        if os.environ.get("HOME"):
            candidates.append(Path(os.environ["HOME"]))
        homes = tuple(candidates)
    found: list[str] = []
    for home in homes:
        for name in _LOGIN_FILES:
            path = home / name
            try:
                exists = path.exists() or path.is_symlink()
            except OSError:
                exists = False
            if exists:
                found.append(str(path))
    return sorted(set(found))


def write_tool_servers(directory: Path, *, python: str, socket_path: str) -> Path:
    """The CLI's tool-server file: the platform toolset, started as the base's stdio server."""
    config = {
        "mcpServers": {
            SERVER_NAME: {
                "type": "stdio",
                "command": python,
                "args": ["-m", TOOLSET_SERVER_MODULE, "--socket", socket_path],
                "env": {},
            }
        }
    }
    path = directory / "tool-servers.json"
    path.write_text(json.dumps(config, indent=2), "utf-8")
    path.chmod(0o600)
    return path


def build_argv(
    *,
    model: str,
    tool_servers: Path,
    system_prompt_file: Path | None,
    session_id: str,
    resume: bool,
) -> tuple[str, ...]:
    """The CLI's arguments. ``resume`` continues the same session (the structured repair turn)."""
    argv = [
        CLI_COMMAND,
        "-p",
        "--bare",
        "--setting-sources",
        "user",
        "--output-format",
        "stream-json",
        "--verbose",
        "--model",
        model,
        "--mcp-config",
        str(tool_servers),
        "--strict-mcp-config",
        "--permission-mode",
        "dontAsk",
        "--tools",
        ",".join(BUILTIN_TOOLS),
        "--allowedTools",
        ",".join((*BUILTIN_TOOLS, f"mcp__{SERVER_NAME}")),
        "--disallowedTools",
        "WebFetch,WebSearch",
    ]
    if resume:
        argv += ["--resume", session_id]
    else:
        argv += ["--session-id", session_id]
    if system_prompt_file is not None:
        argv += ["--append-system-prompt-file", str(system_prompt_file)]
    return tuple(argv)


def build_env(
    *,
    gate_url: str,
    cli_token: SecretStr,
    model: str,
    home: Path,
    max_tokens: int | None,
    box_env: Mapping[str, str],
) -> dict[str, str]:
    """The CLI's whole environment. See the module docstring for what is in it and why."""
    env = {name: box_env[name] for name in ENV_PASSED if name in box_env}
    env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    env.update(_QUIET)
    env["HOME"] = str(home)
    env["ANTHROPIC_BASE_URL"] = gate_url
    # The CLI's own token, never the broker token: only the gate accepts it (``coding.gate``).
    env["ANTHROPIC_API_KEY"] = cli_token.get_secret_value()
    for name in _MODEL_SETTINGS:
        env[name] = model
    if max_tokens is not None:
        env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = str(max_tokens)
    return env


class ClaudeCodeCli:
    """``coding.cli.CodingCli`` for the CLI of design 6.6: the four answers the base engine needs,
    each one of this module's functions.

    ``python`` is the interpreter the tool-server file names (this package's own, so the stdio
    server runs with the engine's dependencies); ``launcher`` is how the process is started, which
    a test replaces with a fake CLI."""

    def __init__(self, *, launcher: CliLauncher = launch, python: str = sys.executable) -> None:
        self._launch = launcher
        self._python = python

    def __repr__(self) -> str:
        return f"ClaudeCodeCli(python={self._python!r})"

    @property
    def key_source(self) -> str:
        return EXPECTED_KEY_SOURCE

    def tool_server_file(self, directory: Path, *, socket_path: str) -> Path:
        return write_tool_servers(directory, python=self._python, socket_path=socket_path)

    def invocation(self, session: CliSession, *, stdin: str, resume: bool) -> CliInvocation:
        return CliInvocation(
            argv=build_argv(
                model=session.model,
                tool_servers=session.tool_servers,
                system_prompt_file=session.system_prompt_file,
                session_id=session.session_id,
                resume=resume,
            ),
            env=build_env(
                gate_url=session.gate_url,
                cli_token=session.cli_token,
                model=session.model,
                home=session.home,
                max_tokens=session.max_tokens,
                box_env=session.box_env,
            ),
            cwd=session.workspace,
            stdin=stdin,
        )

    def mapper(self) -> StreamSource:
        return StreamMapper()

    async def launch(self, invocation: CliInvocation) -> CliProcess:
        return await self._launch(invocation)
