# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""What the ACP engine's tests share: a ``CliSession`` with a planted token."""

from pathlib import Path

import pytest
from pydantic import SecretStr

from oaf_engines.coding.cli import CliSession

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
