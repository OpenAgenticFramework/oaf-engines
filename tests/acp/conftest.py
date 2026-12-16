# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""What the ACP engine's tests share: a ``CliSession`` with a planted token, and a settings file
for the fake ACP tool. ``test_live.py`` is collected only with a test key and an installed tool."""

import os
from pathlib import Path

import pytest
from pydantic import SecretStr

from oaf_engines.coding.cli import CliSession

collect_ignore: list[str] = []
if not (os.environ.get("OAF_LIVE_KEY") and os.environ.get("OAF_CODING_TOOL")):
    collect_ignore.append("test_live.py")

#: The per-box token a session carries in these tests. Planted.
PLANTED_TOKEN = "tok-PLANTED-acp-5e4d3c2b1a"


def make_session(tmp_path: Path, **kw: object) -> CliSession:
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    servers = tmp_path / "acp-mcp.json"
    fields: dict[str, object] = {
        "model": "planted-model",
        "gate_url": "http://127.0.0.1:1/gate",
        "cli_token": SecretStr(PLANTED_TOKEN),
        "max_tokens": 1024,
        "home": home,
        "tool_servers": servers,
        "system_prompt_file": None,
        "session_id": "ses-planted",
        "workspace": str(workspace),
        "box_env": {"PATH": "/usr/bin:/bin"},
    }
    fields.update(kw)
    return CliSession(**fields)  # type: ignore[arg-type]


@pytest.fixture
def session(tmp_path: Path) -> CliSession:
    return make_session(tmp_path)


# --- a fake ACP tool, for runs of the whole engine ----------------------------------------------

import json  # noqa: E402
import sys  # noqa: E402
from typing import Any  # noqa: E402

from oaf_engines.acp.settings import AcpTool  # noqa: E402

FAKE_AGENT = str(Path(__file__).with_name("fake_agent.py"))
FAKE_ALLOW = frozenset({"read", "edit", "delete", "move", "search", "execute", "think"})


def fake_tool(
    script_dir: Path,
    script: dict[str, Any],
    *,
    protocol: str = "openai_chat",
    name: str = "fake-acp",
) -> AcpTool:
    """A settings file for ``fake_agent.py`` playing ``script``, pointed at the gate."""
    script_file = script_dir / f"{name}-script.json"
    script_file.write_text(json.dumps(script), "utf-8")
    return AcpTool(
        name=name,
        version="0.1.0",
        package="fake-acp",
        command=(sys.executable, FAKE_AGENT),
        version_command=(sys.executable, FAKE_AGENT, "--version"),
        protocol=protocol,  # type: ignore[arg-type]
        env={
            "FAKE_ACP_SCRIPT": str(script_file),
            "FAKE_BASE_URL": "{gate_url}",
            "FAKE_KEY": "{token}",
            "FAKE_MODEL": "{model}",
            "FAKE_PROTOCOL": protocol,
        },
        allow_kinds=FAKE_ALLOW,
        refuse_paths=(".fake-acp",),
        session_paths=(".fake-sessions",),
        licence="Apache-2.0",
    )
