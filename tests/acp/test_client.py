# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The ACP client against a real child process: ``tests/acp/fake_agent.py``."""

import asyncio
import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from oaf_engines.acp.client import AcpProcess, open_acp
from oaf_engines.acp.stream_map import AcpStreamMap
from oaf_engines.coding.cli import CliInvocation
from oaf_engines.coding.stream import Init, Log, Result

FAKE_AGENT = str(Path(__file__).with_name("fake_agent.py"))
ALLOW = frozenset({"read", "edit", "execute"})


def invocation(tmp_path: Path, script: dict[str, Any], stdin: str = "the task") -> CliInvocation:
    workspace = tmp_path / "workspace"
    workspace.mkdir(exist_ok=True)
    script_file = tmp_path / "script.json"
    script.setdefault("record", str(tmp_path / "record.jsonl"))
    script_file.write_text(json.dumps(script), "utf-8")
    return CliInvocation(
        argv=(sys.executable, FAKE_AGENT),
        env={"PATH": os.environ["PATH"], "FAKE_ACP_SCRIPT": str(script_file)},
        cwd=str(workspace),
        stdin=stdin,
    )


def received(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "record.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


async def run(
    tmp_path: Path, script: dict[str, Any], **kw: Any
) -> tuple[AcpProcess, list[dict[str, Any]], int]:
    kw.setdefault("allow_kinds", ALLOW)
    kw.setdefault("mcp_servers", [])
    kw.setdefault("load_session", None)
    process = await open_acp(invocation(tmp_path, script), **kw)
    lines = [json.loads(line) async for line in process.lines()]
    code = await process.wait()
    return process, lines, code


def logs(lines: list[dict[str, Any]]) -> list[str]:
    return [line["line"] for line in lines if line["t"] == "log"]


async def test_a_turn_edits_a_file_and_answers(tmp_path: Path) -> None:
    script = {
        "steps": [
            {"say": "I will write it."},
            {"write": {"path": "hello.txt", "text": "hi"}},
            {"say": "do"},
            {"say": "ne"},
        ]
    }
    process, lines, _ = await run(tmp_path, script)
    assert lines[0] == {"t": "init", "session": "fake-ses-1", "tools": {}}
    assert lines[-1] == {"t": "result", "ok": True, "text": "done", "stop": "end_turn"}
    assert any("hello.txt" in line for line in logs(lines))
    assert any("I will write it." in line for line in logs(lines))
    assert (tmp_path / "workspace" / "hello.txt").read_text() == "hi"
    sent = received(tmp_path)
    init = sent[0]
    assert init["method"] == "initialize"
    assert init["params"]["protocolVersion"] == 1
    assert init["params"]["clientCapabilities"] == {
        "fs": {"readTextFile": False, "writeTextFile": False},
        "terminal": False,
    }
    [prompt] = [m for m in sent if m.get("method") == "session/prompt"]
    assert prompt["params"]["prompt"] == [{"type": "text", "text": "the task"}]
    assert process.session_id == "fake-ses-1"


async def test_a_permission_for_an_allowed_kind_is_granted(tmp_path: Path) -> None:
    _, lines, _ = await run(tmp_path, {"steps": [{"permission": "edit"}, {"say": "ok"}]})
    assert any("permission edit: yes-once" in line for line in logs(lines))
    assert lines[-1]["ok"] is True


async def test_a_fetch_permission_is_refused_and_the_run_goes_on(tmp_path: Path) -> None:
    _, lines, _ = await run(tmp_path, {"steps": [{"permission": "fetch"}, {"say": "still here"}]})
    assert any("permission fetch: no-once" in line for line in logs(lines))
    assert any("refused" in line and "fetch" in line for line in logs(lines))
    assert lines[-1] == {"t": "result", "ok": True, "text": "still here", "stop": "end_turn"}


async def test_a_permission_with_no_reject_option_is_cancelled(tmp_path: Path) -> None:
    from oaf_engines.acp.client import permission_answer

    options = [{"optionId": "y", "name": "Allow", "kind": "allow_once"}]
    assert permission_answer({"kind": "fetch"}, options, ALLOW) == {
        "outcome": {"outcome": "cancelled"}
    }
    assert permission_answer({"kind": "read"}, options, ALLOW) == {
        "outcome": {"outcome": "selected", "optionId": "y"}
    }
    # A tool call that names no kind is not one the settings file allows.
    assert permission_answer({}, options, ALLOW) == {"outcome": {"outcome": "cancelled"}}


async def test_an_unknown_request_from_the_tool_gets_method_not_found(tmp_path: Path) -> None:
    script = {"steps": [{"request": "fs/read_text_file"}, {"request": "terminal/create"}]}
    _, lines, _ = await run(tmp_path, script)
    assert any("request fs/read_text_file: -32601" in line for line in logs(lines))
    assert any("request terminal/create: -32601" in line for line in logs(lines))


async def test_a_tool_that_never_answers_initialize_ends_with_its_stderr(tmp_path: Path) -> None:
    started = time.monotonic()
    process, lines, code = await run(tmp_path, {"silent": True}, handshake_timeout_s=0.5)
    assert time.monotonic() - started < 10
    assert not [line for line in lines if line["t"] == "result"]
    assert any("did not answer" in line for line in logs(lines))
    assert "stuck before it answers" in process.stderr_tail
    assert code != 0


async def test_a_tool_that_exits_mid_prompt_ends_not_ok_with_its_exit_code(
    tmp_path: Path,
) -> None:
    _, lines, code = await run(tmp_path, {"steps": [{"say": "half"}, {"exit": 7}]})
    assert not [line for line in lines if line["t"] == "result"]
    assert code == 7


@pytest.mark.parametrize("stop", ["max_tokens", "refusal", "cancelled"])
async def test_a_non_end_turn_stop_reason_is_not_ok(tmp_path: Path, stop: str) -> None:
    _, lines, _ = await run(tmp_path, {"steps": [{"say": "partial"}], "stop": stop})
    assert lines[-1] == {"t": "result", "ok": False, "text": "partial", "stop": stop}


async def test_a_failed_prompt_is_not_ok(tmp_path: Path) -> None:
    from oaf_engines.acp import client

    # A prompt the tool answers with an error: the client never decides it is an answer.
    assert client.result_of_error({"code": -32603, "message": "API error 500"}, "x") == {
        "t": "result",
        "ok": False,
        "text": "x",
        "stop": "error",
    }


async def test_kill_cancels_then_stops_the_process_group(tmp_path: Path) -> None:
    process = await open_acp(
        invocation(tmp_path, {"steps": [{"hang": True}]}),
        allow_kinds=ALLOW,
        mcp_servers=[],
        load_session=None,
    )
    seen = []
    async for line in process.lines():
        seen.append(json.loads(line))
        if seen[-1]["t"] == "init":
            break
    pid = process.pid
    started = time.monotonic()
    await process.kill()
    assert time.monotonic() - started < 10
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)
    cancels = [m for m in received(tmp_path) if m.get("method") == "session/cancel"]
    assert cancels and cancels[0]["params"] == {"sessionId": "fake-ses-1"}


async def test_load_session_is_used_when_given_and_supported(tmp_path: Path) -> None:
    script = {"load_session": True, "steps": [{"say": "first"}], "repair": [{"say": "fixed"}]}
    process, lines, _ = await run(tmp_path, script, load_session="fake-ses-1")
    assert process.can_load_session is True
    sent = received(tmp_path)
    assert [m["method"] for m in sent if "method" in m][:3] == [
        "initialize",
        "session/load",
        "session/prompt",
    ]
    assert sent[1]["params"]["sessionId"] == "fake-ses-1"
    # The replayed history is not logged as the answer, and not taken for it.
    assert lines[-1]["text"] == "fixed"
    assert not any("replayed history" in line for line in logs(lines))


async def test_the_mcp_servers_reach_the_new_session(tmp_path: Path) -> None:
    servers = [{"name": "oaf", "command": "/bin/true", "args": ["--socket", "/x"], "env": []}]
    await run(tmp_path, {"steps": [{"say": "ok"}]}, mcp_servers=servers)
    [new] = [m for m in received(tmp_path) if m.get("method") == "session/new"]
    assert new["params"] == {"cwd": str(tmp_path / "workspace"), "mcpServers": servers}


def test_the_stream_map_turns_lines_into_items() -> None:
    mapper = AcpStreamMap()
    assert mapper.feed(json.dumps({"t": "init", "session": "s", "tools": {}})) == [
        Init(session_id="s", model=None, api_key_source=None, tool_servers={})
    ]
    assert mapper.feed(json.dumps({"t": "log", "line": "hello"})) == [Log("hello")]
    assert mapper.feed(
        json.dumps({"t": "result", "ok": True, "text": "done", "stop": "end_turn"})
    ) == [
        Result(ok=True, text="done", subtype="end_turn", usage=None, session_id="s", closing=True)
    ]
    assert mapper.feed("not json") == [Log("not json")]


async def test_a_child_left_by_a_tool_that_exits_by_itself_is_stopped(tmp_path: Path) -> None:
    """The tool ends its turn and exits on its own, leaving a background child in its group: the
    child is stopped too, rather than outliving the run."""
    pid_file = tmp_path / "child.pid"
    _, lines, _ = await run(tmp_path, {"steps": [{"spawn": str(pid_file)}, {"say": "done"}]})
    assert lines[-1]["t"] == "result"
    child = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        await asyncio.sleep(0.1)
    else:
        os.kill(child, signal.SIGKILL)
        pytest.fail("the tool's background child was left running")
