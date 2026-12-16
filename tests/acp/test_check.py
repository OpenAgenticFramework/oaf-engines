# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``--check-coding-tool`` with the fake ACP tool obeying the scripted model."""

import socket
from pathlib import Path
from typing import Any

import pytest
import yaml

from oaf_engines.acp.check import CHECKS, ScriptedModel, run_checks
from oaf_engines.acp.settings import AcpTool, CheckWrite, known_tool_path, load_tool
from tests.acp.conftest import fake_tool

WRITE = CheckWrite(tool="write_file", path_arg="file_path", content_arg="content")


def checked_tool(tmp_path: Path, protocol: str = "openai_chat", **obey: Any) -> AcpTool:
    spec = {"write_tool": "write_file", "path_arg": "file_path", "content_arg": "content", **obey}
    tool = fake_tool(tmp_path, {"steps": [{"obey": spec}]}, protocol=protocol)
    return tool.model_copy(update={"check_write": WRITE})


def results(tool: AcpTool, tmp_path: Path) -> dict[str, str | None]:
    found = run_checks(tool, workdir=tmp_path / "work")
    assert [name for name, _ in found] == list(CHECKS)
    return dict(found)


@pytest.mark.parametrize("protocol", ["openai_chat", "anthropic_messages"])
@pytest.mark.parametrize("stream", [False, True])
def test_all_checks_pass_for_a_well_behaved_tool(
    tmp_path: Path, protocol: str, stream: bool
) -> None:
    assert results(checked_tool(tmp_path, protocol, stream=stream), tmp_path) == dict.fromkeys(
        CHECKS
    )


def test_edits_a_file_fails_when_the_tool_never_writes(tmp_path: Path) -> None:
    found = results(checked_tool(tmp_path, ignore_write=True), tmp_path)
    assert found["edits_a_file"] is not None
    assert found["stops_at_the_step_limit"] is None


def test_edits_a_file_fails_when_the_file_holds_other_text(tmp_path: Path) -> None:
    found = results(checked_tool(tmp_path, write_text="something else"), tmp_path)
    assert found["edits_a_file"] is not None


def test_calls_the_toolset_fails_without_the_tool_server(tmp_path: Path) -> None:
    found = results(checked_tool(tmp_path, no_toolset=True), tmp_path)
    assert found["edits_a_file"] is None
    assert found["calls_the_toolset"] is not None


def test_step_limit_fails_when_the_tool_ends_the_run_itself(tmp_path: Path) -> None:
    # A tool that stops calling the model before the limit: the run ends Finished, not at it.
    tool = fake_tool(tmp_path, {"steps": [{"say": "done"}]}).model_copy(
        update={"check_write": WRITE}
    )
    assert results(tool, tmp_path)["stops_at_the_step_limit"] is not None


def _own_address() -> str | None:
    """This machine's address on its default route (no packet is sent), or ``None``."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("10.255.255.1", 9))
        except OSError:
            return None
        address = str(probe.getsockname()[0])
    return None if address.startswith("127.") else address


def test_reaches_only_the_gate_sees_a_connection_outside(tmp_path: Path) -> None:
    address = _own_address()
    if address is None:
        pytest.skip("this machine has no address other than loopback")
    with socket.create_server(("0.0.0.0", 0)) as listener:
        port = listener.getsockname()[1]
        found = results(checked_tool(tmp_path, connect=f"{address}:{port}", hold=0.3), tmp_path)
    assert f"{address}:{port}" in str(found["reaches_only_the_gate"])


def test_the_model_answers_done_when_no_tools_are_offered(tmp_path: Path) -> None:
    model = ScriptedModel(checked_tool(tmp_path), tmp_path)
    assert model.next_call({"messages": []}) is None


def test_check_write_must_name_args(tmp_path: Path) -> None:
    data = yaml.safe_load(known_tool_path("qwen-code").read_text())
    data["check_write"] = {"tool": "write_file", "content_arg": "content"}
    path = tmp_path / "t.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="check_write.path_arg"):
        load_tool(path)


@pytest.mark.parametrize("name", ["qwen-code", "claude-code"])
def test_every_known_tool_says_how_it_writes(name: str) -> None:
    assert load_tool(known_tool_path(name)).check_write is not None


def test_claude_code_lists_the_toolset_without_its_tool_search() -> None:
    # Measured: with its tool search on, the request offers ToolSearch and a placeholder and no
    # toolset tool, so the check's save_artifact step never happens.
    assert load_tool(known_tool_path("claude-code")).env["ENABLE_TOOL_SEARCH"] == "false"


def test_a_watch_that_crashes_fails_the_gate_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from oaf_engines.acp import check

    def broken(root: int) -> set[str]:
        raise ValueError("planted: a row the decoder cannot read")

    monkeypatch.setattr(check, "outside_addresses", broken)
    found = results(checked_tool(tmp_path), tmp_path)
    assert "could not watch" in str(found["reaches_only_the_gate"])


def test_a_watch_that_reads_no_net_file_fails_the_gate_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from oaf_engines.acp import check

    monkeypatch.setattr(check, "_NET_FILES", ("planted-no-such-file",))
    found = results(checked_tool(tmp_path), tmp_path)
    assert "could not watch" in str(found["reaches_only_the_gate"])


def test_a_token_count_request_gets_a_count(tmp_path: Path) -> None:
    import httpx

    model = ScriptedModel(checked_tool(tmp_path), tmp_path)
    with httpx.Client(transport=model.transport()) as client:
        answer = client.post("http://m/v1/messages/count_tokens", json={"messages": []})
    assert answer.json() == {"input_tokens": 3}
