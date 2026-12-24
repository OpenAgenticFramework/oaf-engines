# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The settings file that describes one ACP coding tool."""

from pathlib import Path
from typing import Any

import pytest
import yaml

from oaf_engines.acp.settings import (
    TOOL_ENV,
    installed_tool,
    known_tool_path,
    known_tools,
    load_tool,
)
from oaf_engines.coding.cli import CliSession
from oaf_engines.engine_a.adapter import SUPPLIED_OPTIONAL_EVENTS
from tests.acp.conftest import make_session


def test_engine_id_and_descriptor_follow_the_settings_file() -> None:
    tool = load_tool(known_tool_path("qwen-code"))
    assert tool.engine_id == "engine_a.qwen_code"
    d = tool.descriptor()
    assert (d.engine_id, d.version) == ("engine_a.qwen_code", "0.30.0")
    assert d.supported_provider_protocols == frozenset({"openai_chat"})
    assert d.optional_events == SUPPLIED_OPTIONAL_EVENTS
    assert (d.can_resume, d.needs_workspace, d.needs_git_checkout) == (False, True, False)
    assert d.supported_settings == frozenset()


def test_pi_is_an_openai_chat_tool_with_its_adapter_pinned() -> None:
    tool = load_tool(known_tool_path("pi"))
    assert (tool.engine_id, tool.version, tool.protocol) == (
        "engine_a.pi",
        "1.11.0",
        "openai_chat",
    )
    assert tool.platform_package == "pi-acp@0.0.36"


def test_claude_code_keeps_the_old_engine_id() -> None:
    tool = load_tool(known_tool_path("claude-code"))
    assert (tool.engine_id, tool.version, tool.protocol) == (
        "engine_a.claude_code",
        "0.117.1",
        "anthropic_messages",
    )


@pytest.mark.parametrize("name", ["qwen-code", "claude-code", "pi"])
def test_render_fills_only_the_known_placeholders(session: CliSession, name: str) -> None:
    toolset = {"command": "/opt/py", "args": ["-m", "server"]}
    env, files = load_tool(known_tool_path(name)).render(session, toolset)
    assert session.cli_token.get_secret_value() in env.values()
    assert any(session.gate_url in v for v in (*env.values(), *files.values()))
    assert all("{" not in v for v in env.values())
    for text in files.values():
        assert "{gate_url}" not in text and "{token}" not in text and "{home}" not in text


@pytest.mark.parametrize("name", ["qwen-code", "claude-code", "pi"])
def test_no_known_tool_may_ask_to_fetch(name: str) -> None:
    assert "fetch" not in load_tool(known_tool_path(name)).allow_kinds


@pytest.mark.parametrize(
    "field,value",
    [
        ("protocol", "openai_responses"),
        ("name", "Bad Name"),
        ("version", "latest"),
        ("command", []),
        ("env", {"X": "{secret}"}),
        ("home_files", {"a.json": "{secret}"}),
        ("home_files", {"../escape": "x"}),
        ("session_paths", ["/abs"]),
        ("unknown_field", 1),
    ],
)
def test_a_bad_settings_file_is_refused_naming_the_field(
    tmp_path: Path, field: str, value: Any
) -> None:
    data = yaml.safe_load(known_tool_path("qwen-code").read_text("utf-8"))
    data[field] = value
    path = tmp_path / "tool.yaml"
    path.write_text(yaml.safe_dump(data), "utf-8")
    with pytest.raises(ValueError) as err:
        load_tool(path)
    assert field in str(err.value)


def test_installed_tool_is_none_without_the_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(TOOL_ENV, raising=False)
    assert installed_tool() is None


def test_installed_tool_reads_the_file_the_variable_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(TOOL_ENV, str(known_tool_path("qwen-code")))
    tool = installed_tool()
    assert tool is not None and tool.name == "qwen-code"


def test_an_unreadable_installed_tool_is_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(TOOL_ENV, str(tmp_path / "missing.yaml"))
    with pytest.raises(ValueError):
        installed_tool()


def test_known_tools_lists_them_all() -> None:
    assert known_tools() == ["claude-code", "pi", "qwen-code"]


@pytest.mark.parametrize("name", known_tools())
@pytest.mark.parametrize("declared,told", [(1023, "1023"), (None, "32000")])
def test_every_known_tool_is_told_the_output_cap(
    tmp_path: Path, name: str, declared: int | None, told: str
) -> None:
    """The gate refuses a call that asks for more, so a tool left on its own default fails every
    call of an agent with a lower cap."""
    session = make_session(tmp_path, max_tokens=declared)
    env, files = load_tool(known_tool_path(name)).render(session, {"command": "p", "args": []})
    assert any(told in text for text in (*env.values(), *files.values()))


def test_an_unknown_tool_name_is_a_key_error() -> None:
    with pytest.raises(KeyError):
        known_tool_path("nope")
