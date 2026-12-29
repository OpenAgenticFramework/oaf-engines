# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""How **opencode** is started: its arguments, its one configuration document, its tool server.

This module and ``engine_a.stream_map`` are the per-CLI half of ``engine_a.opencode`` (the seam is
``coding.cli``); everything else — the step gate, the toolset, the toolset server, the adapter — is
CLI-agnostic and lives under ``oaf_engines.coding``, unchanged by this engine existing.
``OpencodeCli`` at the bottom is what the base engine is given.

**One document, in one environment variable.** opencode merges configuration from several places
(a global file, the project's own, ``.opencode`` directories, then ``OPENCODE_CONFIG_CONTENT``,
which wins over all of them). The engine writes **all** of it as inline JSON in
``OPENCODE_CONFIG_CONTENT``: the provider, the model, the tool server, the permissions and the
instructions file. Nothing is left for a file in the image or the workspace to supply: a repository
the agent was asked to work on must not be able to name another base URL, another key or another
tool server, or run a plugin inside the CLI.

**That takes a check of the workspace, not only a flag.** ``OPENCODE_DISABLE_PROJECT_CONFIG`` is
set, and opencode 1.19.6 honours it in one of its two configuration loaders. The other one
(``packages/core/src/config.ts``) reads the project's files whatever the flag says and imports the
plugins it finds there (its "no external plugins" switch, ``OPENCODE_PURE``, does not stop it
either, so it is not set). So a workspace that carries opencode
configuration is refused before the CLI starts (``project_config``), and the configuration
directories of the run's own ``HOME`` are emptied before every start, because the agent could have
written there before the repair turn (``clear_home_config``).

**Pointed at the broker, and at nothing else** (ADR 0019 rule 1, repo rule 1). The configured
provider is an OpenAI-compatible one whose ``baseURL`` is the engine's step gate and whose
``apiKey`` is a **token of its own, random per box**, which only the gate accepts. The gate swaps
it for the broker token and forwards the call to the run's provider broker route (``coding.gate``),
so the broker token is in no environment the CLI or the agent's shell commands can read. The CLI
posts ``<baseURL>/chat/completions``, which is the ``openai_chat`` protocol the gate serves and the
only one this engine's descriptor declares; on a route to OpenAI itself it is configured with
OpenAI's own package and posts ``<baseURL>/responses`` on that same route (``RESPONSES_PACKAGE``).

**Never a login** (design 6.6, repo rule 2). opencode keeps a provider login in
``<data>/opencode/auth.json`` under the user's home; the image carries none (``--self-test``
checks, ``login_state``), each run gets a **new, empty ``HOME``** with every XDG directory inside
it, and the environment is **built**, never inherited — only ``ENV_PASSED`` is copied, so a
provider key, a login token or cloud credentials the box was started with never reach the CLI or
the agent's shell commands, which inherit the CLI's environment (``LOGIN_SETTINGS`` is the list a
test plants one by one). The configured provider is the only one opencode has: its model catalogue
is not fetched (``OPENCODE_DISABLE_MODELS_FETCH``), so there is no other provider for a key to
belong to.

**Non-interactive.** ``opencode run`` with the task on **stdin** (the CLI reads a piped stdin as
the message), ``--format json`` (one JSON object per line, ``engine_a.stream_map``) and ``--auto``,
which answers its own permission requests rather than waiting at a terminal nobody is at. Asking a
person is the platform's to do, through the toolset's ``ask_human``, so the CLI's own ``question``
tool is denied, as are its web tools: the box reaches the outside only through broker routes.

**The output cap.** opencode sends ``max_tokens`` with every call: the model's declared output
limit, which is where an agent's ``max_tokens`` is written, and never more than its own ceiling of
32000 (``ProviderTransform.maxOutputTokens``). An agent with no cap gets that ceiling.

**Reasoning.** opencode asks for ``reasoning_effort: medium`` on every model with ``gpt-5`` in its
name, whatever this configuration says (``ProviderTransform.options``). OpenAI refuses that beside
tools, and the gate answers the refusal (``coding.gate``).

**Every model call is the agent's.** With no title given, opencode asks the model for one first, and
that call would take one of the run's steps. The title is an argument, so it does not.

Read against opencode 1.19.6, whose behaviour each of the above comes from:
``packages/opencode/src/cli/cmd/run.ts`` (the command and its flags),
``packages/core/src/v1/config/{provider,mcp}.ts`` (the configuration shape),
``packages/core/src/flag/flag.ts`` (the variables), ``packages/core/src/global.ts`` (the XDG
directories) and ``packages/core/src/session/runner/model.ts`` (an OpenAI-compatible provider is
served by the CLI's own client, so no package is fetched at run time).
"""

import json
import os
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from oaf_engines.coding.cli import (
    DEFAULT_OUTPUT_CEILING,
    ENV_PASSED,
    CliInvocation,
    CliLauncher,
    CliProcess,
    CliRefused,
    CliSession,
    launch,
)
from oaf_engines.coding.stream import StreamSource
from oaf_engines.coding.toolset import SAVE_ARTIFACT
from oaf_engines.coding.toolset_server import SERVER_NAME, TOOLSET_SERVER_MODULE
from oaf_engines.engine_a.stream_map import StreamMapper

__all__ = [
    "CLI_COMMAND",
    "CLI_OUTPUT_CEILING",
    "CLI_PACKAGE",
    "CLI_VERSION",
    "ENV_PASSED",
    "EXPECTED_KEY_SOURCE",
    "IMAGE_CACHE_DIR",
    "LOGIN_SETTINGS",
    "PERMISSIONS",
    "PROJECT_CONFIG",
    "PROVIDER_ID",
    "PROVIDER_PACKAGE",
    "RESPONSES_PACKAGE",
    "SESSION_TITLE",
    "TOOL_SERVER_TIMEOUT_MS",
    "CliInvocation",
    "CliLauncher",
    "CliProcess",
    "OpencodeCli",
    "build_argv",
    "build_config",
    "build_env",
    "cache_dir",
    "clear_home_config",
    "launch",
    "login_state",
    "project_config",
    "write_run_note",
    "write_tool_servers",
]

#: The upstream package and the version the image installs. opencode is MIT (its ``LICENSE``), so
#: the image carrying it is public; the binary statically links an LGPL-2 component, which the
#: image's third-party notice points at (``images/engine-a``).
CLI_PACKAGE = "opencode-ai"
CLI_VERSION = "1.19.6"
#: What the gate bounds a call to when the agent declares no cap. opencode's own transform caps
#: each request at the same number (``ProviderTransform.maxOutputTokens``), so for a call this CLI
#: makes the gate's refusal is unreachable -- which is the point: the gate enforces it for calls
#: the CLI did not make, from an agent's shell command posting to the gate directly.
CLI_OUTPUT_CEILING = DEFAULT_OUTPUT_CEILING
#: The command the package installs.
CLI_COMMAND = "opencode"

#: The id of the one provider the engine configures: the step gate, as an OpenAI-compatible
#: provider. The model the run pins is named ``<PROVIDER_ID>/<model>`` to the CLI, and the CLI
#: sends the bare model name to the gate, which refuses any other (``coding.gate``).
PROVIDER_ID = "oaf"
#: The provider implementation the configuration names. opencode serves this one with its own HTTP
#: client (``session/runner/model.ts``), so naming it fetches nothing at run time -- which matters
#: in a box whose only route out is the broker's.
PROVIDER_PACKAGE = "@ai-sdk/openai-compatible"
#: The one the configuration names when the gate serves OpenAI's Responses API
#: (``CliSession.openai_responses``): this package calls ``<baseURL>/responses``, with the cap as
#: ``max_output_tokens`` and ``store: false``. Bundled in the CLI like the other, so nothing is
#: fetched: measured 29 Dec 2026 on the release image with no network, its first call reached the
#: gate (oaf-engines#87).
RESPONSES_PACKAGE = "@ai-sdk/openai"

#: Where this CLI would say its API key came from, if it said so at all: the provider the engine
#: configured. **Its JSON stream names no credential source**, so this
#: answer is never contradicted in the stream and the base's check cannot fire for it
#: (``engine_a.stream_map``). What stands in its place is the gate: it answers ``401`` to any
#: request not carrying this box's own token, so a call made with any other credential reaches no
#: provider and the run fails on the failed call.
EXPECTED_KEY_SOURCE = PROVIDER_ID

#: How long the CLI waits for one platform-toolset call. opencode's default is seconds, and "ask
#: the human" waits for a person; M09 owns the run's time limit and stops the box when it is
#: reached.
TOOL_SERVER_TIMEOUT_MS = 7 * 24 * 3600 * 1000

#: What the agent may do, by the CLI's own permission names; the last rule that matches decides.
#: ``*`` first refuses everything, so a tool a later version adds is refused until it is named here,
#: and then the tools a coding agent needs: the shell, reading, searching and editing
#: files (``edit`` covers writing and patching), plus the agent's own to-do list and the platform
#: toolset. Left out on purpose: its web tools (the box reaches the outside only through broker
#: routes), its question tool (asking a person is the toolset's ``ask_human``, which M09 holds as a
#: pending action), sub-agents, skills, and file tools outside the run's workspace.
#: ``doom_loop`` is not a tool: it is asked when the agent repeats a call, and a refusal would end
#: a run the step budget already bounds.
PERMISSIONS: dict[str, str] = {
    "*": "deny",
    "bash": "allow",
    "read": "allow",
    "glob": "allow",
    "grep": "allow",
    "edit": "allow",
    "todowrite": "allow",
    f"{SERVER_NAME}_*": "allow",
    "doom_loop": "allow",
    "external_directory": "deny",
}

#: The session's title. Any fixed text will do: see *Every model call is the agent's* above.
SESSION_TITLE = "agent run"

#: What opencode reads as a project's configuration, in the workspace or any directory above it.
PROJECT_CONFIG: tuple[str, ...] = (".opencode", "opencode.json", "opencode.jsonc")

#: Settings that would give the CLI a credential other than its per-box token, another place to
#: send it, or another configuration document. Never copied (the environment is built from
#: ``ENV_PASSED`` only); listed so a test can plant each one in the box's environment and see it
#: stay out.
LOGIN_SETTINGS: tuple[str, ...] = (
    "OPENCODE_API_KEY",
    "OPENCODE_CONFIG",
    "OPENCODE_CONFIG_CONTENT",
    "OPENCODE_CONFIG_DIR",
    "OPENCODE_PERMISSION",
    "OPENCODE_MODELS_URL",
    "OPENCODE_MODELS_PATH",
    "OPENCODE_DB",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "OPENROUTER_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_GENERATIVE_AI_API_KEY",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_BEARER_TOKEN_BEDROCK",
    "XDG_CONFIG_HOME",
    "XDG_DATA_HOME",
    "XDG_STATE_HOME",
)

#: Nothing but model calls leaves the CLI: no update check, and no model catalogue fetched from the
#: network (the configuration names the only provider there is). ``OPENCODE_DISABLE_PROJECT_CONFIG``
#: covers one of the CLI's two configuration loaders; ``project_config`` covers both.
_QUIET: dict[str, str] = {
    "OPENCODE_DISABLE_AUTOUPDATE": "1",
    "OPENCODE_DISABLE_MODELS_FETCH": "1",
    "OPENCODE_DISABLE_PROJECT_CONFIG": "1",
    "OPENCODE_DISABLE_TERMINAL_TITLE": "1",
    "NO_COLOR": "1",
}

#: Where the CLI keeps state, relative to a home directory, when no XDG variable says otherwise.
_DATA = ".local/share/opencode"
_STATE = ".local/state/opencode"
_CONFIG = ".config/opencode"
_CACHE = ".cache/opencode"

#: Files and directories that are a login, or hold one. The image must have none of them
#: (``--self-test``); each run's CLI gets a new, empty ``HOME`` besides.
_LOGIN_FILES: tuple[str, ...] = (
    f"{_DATA}/auth.json",
    f"{_DATA}/mcp-auth.json",
    _DATA,
    _CONFIG,
)

#: The read-only directory the image leaves for the CLI's cache, so a box does not start by
#: building one. Used only when it is there: a developer's checkout has none and the run's own
#: ``HOME`` serves instead.
IMAGE_CACHE_DIR = "/opt/oaf/opencode-cache"


def login_state(homes: "tuple[Path, ...] | None" = None) -> list[str]:
    """Every login file or directory the CLI would read under ``homes`` (default: ``/root``, every
    ``/home/*`` and ``$HOME``). The opencode image must have none."""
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


def cache_dir(home: Path, image_cache: str = IMAGE_CACHE_DIR) -> Path:
    """Where the CLI may keep its cache: the image's own prepared directory when this is the image
    (it is read-only, and the CLI writes nothing it needs there), and the run's ``HOME`` otherwise,
    so the same engine runs on a developer's machine."""
    prepared = Path(image_cache)
    return prepared if prepared.is_dir() else home / ".cache"


def project_config(workspace: Path) -> list[str]:
    """The opencode configuration files and directories the CLI would find from ``workspace``: in it
    and in every directory above it, which is how far the CLI may look when the workspace is not a
    repository. A name that cannot be looked at counts as found."""
    found: list[str] = []
    start = Path(os.path.abspath(workspace))
    for directory in (start, *start.parents):
        for name in PROJECT_CONFIG:
            path = directory / name
            try:
                path.lstat()
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError:
                pass
            found.append(str(path))
    return found


def clear_home_config(home: Path) -> None:
    """Remove every configuration and login the CLI would read from the run's own ``HOME``. It is
    new and empty at the first start; the agent's shell can write there before the second. A home
    that cannot be cleared, or whose directories the agent replaced with links (following one would
    delete somewhere else), is refused."""
    try:
        for name in (_CONFIG, ".opencode", f"{_DATA}/auth.json", f"{_DATA}/mcp-auth.json"):
            path = home / name
            above = path.parent
            while above != home:
                if above.is_symlink():
                    raise CliRefused("the coding agent's home directory was replaced with a link")
                above = above.parent
            if path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
            else:
                path.unlink(missing_ok=True)
    except OSError as failed:
        raise CliRefused(
            f"the coding agent's home directory could not be cleared: {type(failed).__name__}"
        ) from failed


def write_tool_servers(directory: Path, *, python: str, socket_path: str) -> Path:
    """The CLI's tool-server entry: the platform toolset, started as the base's stdio server.

    This CLI has no separate tool-server file — its servers are one key of its single
    configuration document — so what is written here is **that key**, and ``invocation`` reads it
    back into the document it builds. The file is still the seam's: it is what the base hands the
    per-CLI half as ``CliSession.tool_servers``, and a reader of a live box can see exactly what
    the CLI was told to start."""
    config = {
        "mcp": {
            SERVER_NAME: {
                "type": "local",
                "command": [python, "-m", TOOLSET_SERVER_MODULE, "--socket", socket_path],
                "enabled": True,
                "environment": {},
                "timeout": TOOL_SERVER_TIMEOUT_MS,
            }
        }
    }
    path = directory / "tool-servers.json"
    path.write_text(json.dumps(config, indent=2), "utf-8")
    path.chmod(0o600)
    return path


def write_run_note(directory: Path, *, workspace: str) -> Path:
    """What every agent is told after its own instructions: the folder it works in, and how a file
    reaches the person. This CLI names the folder in its own prompt, and some models still write to
    the root of the disk, which is refused, and end the run as if the file were there."""
    path = directory / "run-note.txt"
    path.write_text(
        f"Your working folder is {os.path.abspath(workspace)}. Create and change files only inside "
        "it, and give every file tool a path inside it.\n\n"
        "Writing a file does not save it for the person you are working for. A file is saved only "
        f"when you call the {SERVER_NAME}_{SAVE_ARTIFACT} tool on it. Never say a file is saved "
        "unless that call succeeded.\n",
        "utf-8",
    )
    return path


def build_config(session: CliSession, *, tool_servers: Mapping[str, Any]) -> dict[str, Any]:
    """The CLI's whole configuration, as the one document ``OPENCODE_CONFIG_CONTENT`` carries.

    ``tool_servers`` is what ``write_tool_servers`` wrote (its ``mcp`` key). See the module
    docstring for what is in here and why; ``model`` and ``small_model`` are both the pinned model,
    so the CLI has no second model to pick for a side task (the gate refuses one it picks anyway).
    """
    model_ref = f"{PROVIDER_ID}/{session.model}"
    model: dict[str, Any] = {"name": session.model}
    if session.max_tokens is not None:
        # The model's declared output limit, which this CLI sends as each call's ``max_tokens``.
        # It refuses the document without a context size beside it; 0 is how it spells unknown.
        model["limit"] = {"context": 0, "output": session.max_tokens}
    config: dict[str, Any] = {
        "$schema": "https://opencode.ai/config.json",
        "autoupdate": False,
        "share": "disabled",
        "snapshot": False,
        "model": model_ref,
        "small_model": model_ref,
        "provider": {
            PROVIDER_ID: {
                "npm": RESPONSES_PACKAGE if session.openai_responses else PROVIDER_PACKAGE,
                "name": "OpenAgenticFramework step gate",
                "options": {
                    "baseURL": session.gate_url,
                    # The CLI's own token, never the broker token: only the gate accepts it.
                    "apiKey": session.cli_token.get_secret_value(),
                },
                "models": {session.model: model},
            }
        },
        "permission": dict(PERMISSIONS),
        "mcp": dict(tool_servers.get("mcp") or {}),
    }
    if session.system_prompt_file is not None:
        config["instructions"] = [str(session.system_prompt_file)]
    return config


def build_argv(*, model: str, workspace: str, resume: bool) -> tuple[str, ...]:
    """The CLI's arguments. The task itself goes on stdin, not here: a task is as long as the
    agent's input and an argument list is not.

    ``resume`` continues the session the first start made (the structured repair turn). It is
    ``--continue``, "the last session", rather than a session id: this CLI makes the id itself, and
    a run's ``HOME`` is new and holds exactly one session, so the last one is that one."""
    argv = [
        CLI_COMMAND,
        "run",
        "--format",
        "json",
        # Answer the CLI's own permission requests rather than wait at a terminal nobody is at.
        # An explicit "deny" in the configuration still stands (PERMISSIONS).
        "--auto",
        "--model",
        f"{PROVIDER_ID}/{model}",
        "--title",
        SESSION_TITLE,
        "--dir",
        workspace,
    ]
    if resume:
        argv.append("--continue")
    return tuple(argv)


def build_env(
    *,
    config: Mapping[str, Any],
    home: Path,
    box_env: Mapping[str, str],
) -> dict[str, str]:
    """The CLI's whole environment. See the module docstring for what is in it and why."""
    env = {name: box_env[name] for name in ENV_PASSED if name in box_env}
    env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    env.update(_QUIET)
    env["HOME"] = str(home)
    # Every directory the CLI keeps state in, inside this run's own home: it makes them all at
    # startup, and a run must not find — or leave — another run's session, log or login.
    env["XDG_CONFIG_HOME"] = str(home / ".config")
    env["XDG_DATA_HOME"] = str(home / ".local" / "share")
    env["XDG_STATE_HOME"] = str(home / ".local" / "state")
    env["XDG_CACHE_HOME"] = str(cache_dir(home))
    env["OPENCODE_CONFIG_CONTENT"] = json.dumps(config, sort_keys=True)
    return env


class OpencodeCli:
    """``coding.cli.CodingCli`` for opencode: the four answers the base engine needs, each one of
    this module's functions.

    ``python`` is the interpreter the tool-server entry names (this package's own, so the stdio
    server runs with the engine's dependencies); ``launcher`` is how the process is started, which
    a test replaces with a fake CLI."""

    def __init__(self, *, launcher: CliLauncher = launch, python: str = sys.executable) -> None:
        self._launch = launcher
        self._python = python

    def __repr__(self) -> str:
        return f"OpencodeCli(python={self._python!r})"

    @property
    def key_source(self) -> str:
        return EXPECTED_KEY_SOURCE

    @property
    def output_ceiling(self) -> int:
        return CLI_OUTPUT_CEILING

    @property
    def speaks_openai_responses(self) -> bool:
        return True

    def tool_server_file(self, directory: Path, *, socket_path: str) -> Path:
        return write_tool_servers(directory, python=self._python, socket_path=socket_path)

    def invocation(self, session: CliSession, *, stdin: str, resume: bool) -> CliInvocation:
        found = project_config(Path(session.workspace))
        if found:
            raise CliRefused(
                "the workspace carries opencode configuration, which this engine does not run: "
                + ", ".join(found)
            )
        clear_home_config(session.home)
        servers = json.loads(session.tool_servers.read_text("utf-8"))
        config = build_config(session, tool_servers=servers)
        note = write_run_note(session.tool_servers.parent, workspace=session.workspace)
        config["instructions"] = [*config.get("instructions", []), str(note)]
        return CliInvocation(
            argv=build_argv(model=session.model, workspace=session.workspace, resume=resume),
            env=build_env(
                config=config,
                home=session.home,
                box_env=session.box_env,
            ),
            cwd=session.workspace,
            stdin=stdin,
        )

    def mapper(self) -> StreamSource:
        return StreamMapper()

    async def launch(self, invocation: CliInvocation) -> CliProcess:
        return await self._launch(invocation)
