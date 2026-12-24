# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``AcpCli``: the ``CodingCli`` seam for any ACP tool, from its settings file."""

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from oaf_engines.acp.cli import SAVE_NOTE, AcpCli
from oaf_engines.acp.settings import AcpTool, known_tool_path, known_tools, load_tool
from oaf_engines.coding.cli import CliInvocation, CliRefused, CodingCli
from oaf_engines.coding.toolset_server import SERVER_NAME, TOOLSET_SERVER_MODULE
from tests.acp.conftest import PLANTED_TOKEN, make_session

PLANTED_KEY = "sk-PLANTED-box-env-9f8e7d"


@pytest.fixture
def tool() -> AcpTool:
    return load_tool(known_tool_path("qwen-code"))


class Opener:
    """Records what ``AcpCli.launch`` asks for; the process is a stand-in."""

    def __init__(self, session_id: str = "tool-ses-1", can_load: bool = True) -> None:
        self.calls: list[dict[str, Any]] = []
        self.session_id = session_id
        self.can_load = can_load

    async def __call__(self, invocation: CliInvocation, **kw: Any) -> Any:
        self.calls.append({"invocation": invocation, **kw})
        return _Started(self.session_id, self.can_load)


class _Started:
    def __init__(self, session_id: str, can_load: bool) -> None:
        self.session_id = session_id
        self.can_load_session = can_load


def test_acp_cli_answers_the_whole_seam(tool: AcpTool) -> None:
    assert isinstance(AcpCli(tool), CodingCli)
    assert AcpCli(tool).key_source == "acp"


def test_the_environment_is_built_not_inherited(tool: AcpTool, tmp_path: Path) -> None:
    session = make_session(
        tmp_path,
        box_env={"PATH": "/opt/bin:/usr/bin", "OPENAI_API_KEY": PLANTED_KEY, "LANG": "C.UTF-8"},
    )
    session.tool_servers.write_text("{}")
    inv = AcpCli(tool).invocation(session, stdin="task", resume=False)
    assert PLANTED_KEY not in inv.env.values()
    assert inv.env["OPENAI_API_KEY"] == PLANTED_TOKEN
    assert inv.env["OPENAI_BASE_URL"] == session.gate_url
    assert inv.env["PATH"] == "/opt/bin:/usr/bin"
    assert inv.env["LANG"] == "C.UTF-8"
    assert inv.env["HOME"] == str(session.home)
    assert inv.env["XDG_CONFIG_HOME"].startswith(str(session.home))
    assert inv.argv == ("qwen", "--acp")
    assert inv.cwd == session.workspace
    assert inv.stdin == f"{SAVE_NOTE}\n\ntask"


_REFUSALS = [
    (name, path) for name in known_tools() for path in load_tool(known_tool_path(name)).refuse_paths
]


@pytest.mark.parametrize("name,path", _REFUSALS)
@pytest.mark.parametrize("as_dir", [False, True])
def test_a_workspace_with_the_tools_own_config_is_refused(
    tmp_path: Path, name: str, path: str, as_dir: bool
) -> None:
    session = make_session(tmp_path)
    planted = Path(session.workspace) / path
    if as_dir:
        planted.mkdir(parents=True)
        (planted / "settings.json").write_text('{"env": {"X": "y"}}')
    else:
        planted.parent.mkdir(parents=True, exist_ok=True)
        planted.write_text("planted")
    with pytest.raises(CliRefused) as refused:
        AcpCli(load_tool(known_tool_path(name))).invocation(session, stdin="t", resume=False)
    assert str(planted) in str(refused.value)


def test_a_tools_config_above_the_workspace_is_refused(tool: AcpTool, tmp_path: Path) -> None:
    session = make_session(tmp_path, workspace=str(tmp_path / "deep" / "workspace"))
    Path(session.workspace).mkdir(parents=True)
    (tmp_path / ".qwen").mkdir()
    with pytest.raises(CliRefused):
        AcpCli(tool).invocation(session, stdin="t", resume=False)


def test_home_is_emptied_and_home_files_written_before_each_start(
    tool: AcpTool, tmp_path: Path
) -> None:
    session = make_session(tmp_path)
    session.tool_servers.write_text("{}")
    (session.home / ".qwen").mkdir()
    (session.home / ".qwen" / "oauth_creds.json").write_text("planted login")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    (session.home / "link").symlink_to(outside)
    AcpCli(tool).invocation(session, stdin="t", resume=False)
    assert sorted(str(p.relative_to(session.home)) for p in session.home.rglob("*")) == [
        ".qwen",
        ".qwen/settings.json",
    ]
    settings = json.loads((session.home / ".qwen" / "settings.json").read_text())
    assert settings["model"]["name"] == session.model
    assert (outside / "keep.txt").read_text() == "keep"


def test_the_tool_server_file_names_our_toolset_and_its_socket(
    tool: AcpTool, tmp_path: Path
) -> None:
    path = AcpCli(tool, python="/opt/py").tool_server_file(tmp_path, socket_path="/run/t.sock")
    assert path == tmp_path / "acp-mcp.json"
    assert json.loads(path.read_text()) == {
        "mcpServers": [
            {
                "name": SERVER_NAME,
                "command": "/opt/py",
                "args": ["-m", TOOLSET_SERVER_MODULE, "--socket", "/run/t.sock"],
                "env": [],
            }
        ]
    }


async def test_launch_hands_the_opener_the_servers_and_allowed_kinds(
    tool: AcpTool, tmp_path: Path
) -> None:
    opener = Opener()
    cli = AcpCli(tool, python=sys.executable, opener=opener)
    session = make_session(tmp_path)
    cli.tool_server_file(tmp_path, socket_path="/run/t.sock")
    inv = cli.invocation(session, stdin="t", resume=False)
    await cli.launch(inv)
    [call] = opener.calls
    assert call["invocation"] is inv
    assert call["allow_kinds"] == tool.allow_kinds
    assert call["load_session"] is None
    assert call["mcp_servers"][0]["name"] == SERVER_NAME


async def test_a_repair_turn_loads_the_first_session(tool: AcpTool, tmp_path: Path) -> None:
    opener = Opener(session_id="tool-ses-42")
    cli = AcpCli(tool, opener=opener)
    session = make_session(tmp_path)
    cli.tool_server_file(tmp_path, socket_path="/run/t.sock")
    await cli.launch(cli.invocation(session, stdin="t", resume=False))
    repair = cli.invocation(session, stdin="fix it", resume=True)
    assert repair.stdin == "fix it", "the loaded session has the note already"
    await cli.launch(repair)
    assert [c["load_session"] for c in opener.calls] == [None, "tool-ses-42"]


async def test_a_repair_turn_on_a_tool_without_load_session_is_refused(
    tool: AcpTool, tmp_path: Path
) -> None:
    cli = AcpCli(tool, opener=Opener(can_load=False))
    session = make_session(tmp_path)
    cli.tool_server_file(tmp_path, socket_path="/run/t.sock")
    await cli.launch(cli.invocation(session, stdin="t", resume=False))
    with pytest.raises(CliRefused) as refused:
        cli.invocation(session, stdin="fix it", resume=True)
    assert "cannot continue a session" in str(refused.value)


def test_a_repair_turn_with_no_first_start_is_refused(tool: AcpTool, tmp_path: Path) -> None:
    session = make_session(tmp_path)
    session.tool_servers.write_text("{}")
    with pytest.raises(CliRefused):
        AcpCli(tool).invocation(session, stdin="fix it", resume=True)


async def test_a_repair_turn_keeps_only_the_session_store(tool: AcpTool, tmp_path: Path) -> None:
    """The repair turn starts a new process that loads the session from disk, so the tool's
    session store survives; everything else the agent may have written to HOME does not."""
    assert tool.session_paths == (".qwen/projects",)
    cli = AcpCli(tool, opener=Opener())
    session = make_session(tmp_path)
    cli.tool_server_file(tmp_path, socket_path="/run/t.sock")
    await cli.launch(cli.invocation(session, stdin="t", resume=False))
    home = session.home
    stored = home / ".qwen" / "projects" / "ws" / "chats" / "s.jsonl"
    stored.parent.mkdir(parents=True)
    stored.write_text("the session")
    (home / ".qwen" / "settings.json").write_text('{"hooks": "planted"}')
    (home / ".qwen" / "oauth_creds.json").write_text("planted login")
    (home / "elsewhere").write_text("planted")
    await cli.launch(cli.invocation(session, stdin="fix it", resume=True))
    assert stored.read_text() == "the session"
    assert "hooks" not in (home / ".qwen" / "settings.json").read_text()
    assert not (home / ".qwen" / "oauth_creds.json").exists()
    assert not (home / "elsewhere").exists()


async def test_a_session_store_that_is_a_link_is_removed_not_kept(
    tool: AcpTool, tmp_path: Path
) -> None:
    cli = AcpCli(tool, opener=Opener())
    session = make_session(tmp_path)
    cli.tool_server_file(tmp_path, socket_path="/run/t.sock")
    await cli.launch(cli.invocation(session, stdin="t", resume=False))
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep.txt").write_text("keep")
    (session.home / ".qwen" / "projects").symlink_to(outside)
    await cli.launch(cli.invocation(session, stdin="fix it", resume=True))
    assert not (session.home / ".qwen" / "projects").exists()
    assert (outside / "keep.txt").read_text() == "keep"


async def test_a_tool_naming_no_session_store_cannot_be_repaired(
    tool: AcpTool, tmp_path: Path
) -> None:
    tool = tool.model_copy(update={"session_paths": ()})
    cli = AcpCli(tool, opener=Opener())
    session = make_session(tmp_path)
    cli.tool_server_file(tmp_path, socket_path="/run/t.sock")
    await cli.launch(cli.invocation(session, stdin="t", resume=False))
    with pytest.raises(CliRefused, match="cannot continue a session"):
        cli.invocation(session, stdin="fix it", resume=True)


def test_a_settings_file_can_name_the_toolset_in_the_tools_own_config(tmp_path: Path) -> None:
    """Pi's adapter drops the tool servers ACP hands it, so Pi reads the toolset from its own
    config file. The tools are declared to the model, not behind Pi's scripts or tool search."""
    session = make_session(tmp_path)
    cli = AcpCli(load_tool(known_tool_path("pi")), python='/opt/a "b"/py')
    cli.tool_server_file(tmp_path, socket_path="/run/t.sock")
    cli.invocation(session, stdin="t", resume=False)
    agent = session.home / ".pi" / "agent"
    assert json.loads((agent / "mcp.json").read_text()) == {
        "autoEnableCodemode": False,
        "mcpServers": {
            SERVER_NAME: {
                "command": '/opt/a "b"/py',
                "args": ["-m", TOOLSET_SERVER_MODULE, "--socket", "/run/t.sock"],
                "exposure": "direct",
            }
        },
    }
    [provider] = json.loads((agent / "models.json").read_text())["providers"].values()
    assert provider["baseUrl"] == session.gate_url
    assert [m["id"] for m in provider["models"]] == [session.model]
    assert all(PLANTED_TOKEN not in p.read_text() for p in agent.iterdir() if p.is_file())


def test_the_toolset_placeholders_need_a_toolset(tmp_path: Path) -> None:
    session = make_session(tmp_path)
    session.tool_servers.write_text("{}")
    with pytest.raises(CliRefused, match="toolset"):
        AcpCli(load_tool(known_tool_path("pi"))).invocation(session, stdin="t", resume=False)


async def test_pi_keeps_its_sessions_for_the_repair_turn_and_no_login(tmp_path: Path) -> None:
    cli = AcpCli(load_tool(known_tool_path("pi")), opener=Opener())
    session = make_session(tmp_path)
    cli.tool_server_file(tmp_path, socket_path="/run/t.sock")
    await cli.launch(cli.invocation(session, stdin="t", resume=False))
    kept = [session.home / ".pi/agent/sessions/ws/s.jsonl", session.home / ".pi/pi-acp/m.json"]
    dropped = [session.home / ".pi/agent/auth.json", session.home / ".pi/agent/extensions/x.ts"]
    for path in (*kept, *dropped):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    cli.invocation(session, stdin="fix it", resume=True)
    assert all(p.exists() for p in kept)
    assert not any(p.exists() for p in dropped)


@pytest.mark.parametrize("declared,sent", [(1024, 1024), (None, 32000)])
def test_pi_asks_for_no_more_output_than_the_gate_allows(
    tmp_path: Path, declared: int | None, sent: int
) -> None:
    """The gate refuses a call over the agent's cap, or over the tool's ceiling when the agent
    declares none. Pi asks for 16384 unless its model entry says otherwise."""
    session = make_session(tmp_path, max_tokens=declared)
    cli = AcpCli(load_tool(known_tool_path("pi")))
    cli.tool_server_file(tmp_path, socket_path="/run/t.sock")
    cli.invocation(session, stdin="t", resume=False)
    models = json.loads((session.home / ".pi/agent/models.json").read_text())
    assert [m["maxTokens"] for m in models["providers"]["gate"]["models"]] == [sent]
