# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``AcpCli``: the ``coding.cli.CodingCli`` seam for any ACP coding tool, from its settings file.

**The environment is built, never inherited.** ``coding.cli.ENV_PASSED`` from the box's own
environment, then the settings file's ``env`` with the session's values filled in, then ``HOME``
and the XDG directories inside the run's own ``HOME``. Nothing else reaches the tool or the
commands it runs.

**A workspace that could reconfigure the tool is refused.** Each of the settings file's
``refuse_paths`` is looked for in the workspace and every directory above it, the way a tool looks
for its project settings; a repository must not be able to name another base URL, another key, a
hook or another tool server.

**``HOME`` is emptied before every start** and the settings file's ``home_files`` are written into
it, because the agent's shell can write there between the first start and the repair turn. A
repair start keeps only the tool's ``session_paths``, where it loads the session from.

**The repair turn** loads the first start's session (``session/load``). A tool that did not declare
``loadSession`` cannot have its answer repaired, and that is refused rather than sending the repair
text to a session that has never seen the task.
"""

import json
import os
import shutil
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Protocol

from oaf_engines.acp.client import open_acp
from oaf_engines.acp.settings import AcpTool
from oaf_engines.acp.stream_map import AcpStreamMap
from oaf_engines.coding.cli import ENV_PASSED, CliInvocation, CliProcess, CliRefused, CliSession
from oaf_engines.coding.stream import StreamSource
from oaf_engines.coding.toolset_server import SERVER_NAME, TOOLSET_SERVER_MODULE

__all__ = ["KEY_SOURCE", "SERVERS_FILE", "AcpCli", "AcpOpener"]

#: ACP reports no key source; this is never matched (``Init.api_key_source`` is ``None``).
KEY_SOURCE = "acp"
SERVERS_FILE = "acp-mcp.json"
CANNOT_REPAIR = "this coding tool cannot continue a session, so its answer cannot be repaired"


class _Started(Protocol):
    session_id: str | None
    can_load_session: bool


class AcpOpener(Protocol):
    def __call__(
        self,
        invocation: CliInvocation,
        *,
        allow_kinds: frozenset[str],
        mcp_servers: list[dict[str, Any]],
        load_session: str | None,
    ) -> Awaitable[Any]: ...


def _found(workspace: Path, names: tuple[str, ...]) -> list[str]:
    found: list[str] = []
    start = Path(os.path.abspath(workspace))
    for directory in (start, *start.parents):
        for name in names:
            path = directory / name
            try:
                path.lstat()
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError:
                pass
            found.append(str(path))
    return found


def _empty(home: Path, keep: tuple[str, ...] = ()) -> None:
    """Remove everything in ``home`` but the real directories named in ``keep`` (relative paths);
    a link is removed, never followed, even where ``keep`` names it."""
    parts = [Path(k).parts for k in keep]
    for entry in home.iterdir():
        if entry.is_symlink() or not entry.is_dir():
            entry.unlink()
            continue
        below = [p[1:] for p in parts if p and p[0] == entry.name]
        if any(not p for p in below):
            continue  # a kept directory
        if below:
            _empty(entry, tuple(str(Path(*p)) for p in below))
        else:
            shutil.rmtree(entry)


#: Sent to every new session after the agent's instructions. Writing a file does not give it to the
#: person; a tool that assumes it does ends the run with nothing saved.
SAVE_NOTE = (
    "Writing a file does not save it for the person you are working for. A file is saved only "
    "when you call the save_artifact tool on it. Never say a file is saved unless that call "
    "succeeded."
)


class AcpCli:
    """``CodingCli`` for one ACP tool. See the module docstring. ``opener`` starts the tool (a test
    passes its own); ``python`` is the interpreter the tool-server entry names."""

    def __init__(
        self,
        tool: AcpTool,
        *,
        python: str = sys.executable,
        opener: AcpOpener | Callable[..., Awaitable[Any]] = open_acp,
    ) -> None:
        self.tool = tool
        self._python = python
        self._open = opener
        #: Per invocation (by identity): the tool servers and the session to load.
        self._planned: dict[int, tuple[list[dict[str, Any]], str | None]] = {}
        #: Per ``CliSession.session_id``: the first start's process.
        self._first: dict[str, _Started] = {}
        self._next_first: dict[int, str] = {}

    def __repr__(self) -> str:
        return f"AcpCli(tool={self.tool.name!r}, python={self._python!r})"

    @property
    def key_source(self) -> str:
        return KEY_SOURCE

    @property
    def output_ceiling(self) -> int:
        return self.tool.output_ceiling

    @property
    def speaks_openai_responses(self) -> bool:
        # Each tool is configured for the chat API only.
        return False

    def tool_server_file(self, directory: Path, *, socket_path: str) -> Path:
        path = directory / SERVERS_FILE
        server = {
            "name": SERVER_NAME,
            "command": self._python,
            "args": ["-m", TOOLSET_SERVER_MODULE, "--socket", socket_path],
            "env": [],
        }
        path.write_text(json.dumps({"mcpServers": [server]}), "utf-8")
        return path

    def invocation(self, session: CliSession, *, stdin: str, resume: bool) -> CliInvocation:
        found = _found(Path(session.workspace), self.tool.refuse_paths)
        if found:
            raise CliRefused(
                f"the workspace carries {self.tool.name} configuration, which this engine does "
                "not run: " + ", ".join(found)
            )
        load: str | None = None
        if resume:
            first = self._first.get(session.session_id)
            if (
                first is None
                or first.session_id is None
                or not first.can_load_session
                or not self.tool.session_paths
            ):
                raise CliRefused(CANNOT_REPAIR)
            load = first.session_id
        try:
            data = json.loads(session.tool_servers.read_text("utf-8"))
        except (OSError, ValueError) as err:
            raise CliRefused(f"the tool server file could not be read: {err}") from err
        servers = [s for s in data.get("mcpServers", []) if isinstance(s, dict)]
        toolset = next((s for s in servers if s.get("name") == SERVER_NAME), None)
        try:
            env_values, files = self.tool.render(session, toolset)
        except ValueError as err:
            raise CliRefused(str(err)) from err
        try:
            _empty(session.home, self.tool.session_paths if resume else ())
            for name, text in files.items():
                target = session.home / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text, "utf-8")
        except OSError as err:
            raise CliRefused(f"the run's home could not be prepared: {err}") from err
        env = {name: session.box_env[name] for name in ENV_PASSED if name in session.box_env}
        env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
        env.update(env_values)
        home = session.home
        env["HOME"] = str(home)
        env["XDG_CONFIG_HOME"] = str(home / ".config")
        env["XDG_DATA_HOME"] = str(home / ".local" / "share")
        env["XDG_STATE_HOME"] = str(home / ".local" / "state")
        env["XDG_CACHE_HOME"] = str(home / ".cache")
        # ACP has no system prompt, so a new session gets the agent's instructions first in its one
        # prompt, then the save note. A repaired session was loaded with them already.
        if not resume:
            system = ""
            if session.system_prompt_file is not None:
                try:
                    system = session.system_prompt_file.read_text("utf-8").strip()
                except OSError as err:
                    raise CliRefused(f"the agent's instructions could not be read: {err}") from err
            stdin = "\n\n".join(part for part in (system, SAVE_NOTE, stdin) if part)
        invocation = CliInvocation(
            argv=self.tool.command, env=env, cwd=session.workspace, stdin=stdin
        )
        self._planned[id(invocation)] = (servers, load)
        if not resume:
            self._next_first[id(invocation)] = session.session_id
        return invocation

    def mapper(self) -> StreamSource:
        return AcpStreamMap()

    async def launch(self, invocation: CliInvocation) -> CliProcess:
        servers, load = self._planned.pop(id(invocation), ([], None))
        process = await self._open(
            invocation,
            allow_kinds=self.tool.allow_kinds,
            mcp_servers=servers,
            load_session=load,
        )
        key = self._next_first.pop(id(invocation), None)
        if key is not None:
            self._first[key] = process
        return process  # type: ignore[no-any-return]
