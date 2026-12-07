# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The platform toolset: the stdio tool server, "ask the human", "save an artifact", and effects
whose outcome is unknown, which are never sent again — in this box or a later one."""

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from oaf_box.agent.client import BoxClient, new_http_client
from oaf_box.agent.tokens import BoxTokens
from oaf_kernel.contracts.m07_engines import TERMINAL_EVENTS, EngineRunSpec
from oaf_kernel.fakes.m07_engines import FakeInputSource
from pydantic import SecretStr

from oaf_engines.engine_a.toolset import BoxPlatform, ToolsetSocket
from oaf_engines.harness.record import RunRecord, read_effects, read_markers
from tests.engine_a.conftest import (
    RecordingPlatform,
    build_engine,
    engine_a_spec,
    unknown_outcome,
)
from tests.engine_a.fake_cli import FakeCli, Finish, Model, Say, Tool
from tests.fixtures import API_BASE_URL, RUN_ID, RUN_TOKEN
from tests.minimal.conftest import RecordingSink


def _inputs(spec: EngineRunSpec) -> FakeInputSource:
    return FakeInputSource(spec.fencing, ())


async def _run(engine: Any, spec: EngineRunSpec, sink: RecordingSink | None = None) -> Any:
    sink = sink or RecordingSink(spec)
    return await engine.start(spec, sink, _inputs(spec)), sink


def _record_of(*sinks: RecordingSink) -> RunRecord:
    events = [e.model_dump(mode="json") for sink in sinks for e in sink.events]
    steps, _ = read_markers(events)
    return RunRecord(steps=steps, effects=tuple(read_effects(events)))


# --- the stdio tool server -------------------------------------------------------------------


async def test_the_stdio_server_lists_and_calls_through_the_engines_socket(tmp_path: Path) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    async def call(name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        calls.append((name, arguments))
        return f"did {name}", name == "broken"

    toolset = ToolsetSocket(
        str(tmp_path / "t.sock"),
        list_tools=lambda: [{"name": "report_progress", "inputSchema": {"type": "object"}}],
        call=call,
    )
    await toolset.start()
    assert oct(os.stat(toolset.path).st_mode & 0o777) == "0o600"
    requests = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"},
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "report_progress", "arguments": {"message": "m"}},
        },
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "broken"}},
        {"jsonrpc": "2.0", "id": 5, "method": "nonsense"},
    ]
    stdin = "".join(json.dumps(r) + "\n" for r in requests)
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "oaf_engines.engine_a.toolset_server",
        "--socket",
        toolset.path,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        env={"PATH": os.environ.get("PATH", "")},
    )
    out, _ = await asyncio.wait_for(process.communicate(stdin.encode()), 20)
    await toolset.close()
    answers = {a["id"]: a for a in map(json.loads, out.decode().splitlines())}
    assert answers[1]["result"]["protocolVersion"] == "2025-06-18"
    assert answers[1]["result"]["capabilities"] == {"tools": {}}
    assert [t["name"] for t in answers[2]["result"]["tools"]] == ["report_progress"]
    assert answers[3]["result"] == {
        "content": [{"type": "text", "text": "did report_progress"}],
        "isError": False,
    }
    assert answers[4]["result"]["isError"] is True
    assert answers[5]["error"]["code"] == -32601
    # The server answers each request as it completes (answers are matched by id above), so two
    # calls may reach the socket in either order; on a two-core runner they do.
    assert sorted(calls, key=lambda c: c[0]) == [
        ("broken", {}),
        ("report_progress", {"message": "m"}),
    ]
    assert set(answers) == {1, 2, 3, 4, 5}, "a notification was answered"


def test_an_engine_that_cannot_be_reached_is_a_tool_error_never_a_success(tmp_path: Path) -> None:
    request = {
        "jsonrpc": "2.0",
        "id": 9,
        "method": "tools/call",
        "params": {"name": "save_artifact"},
    }
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "oaf_engines.engine_a.toolset_server",
            "--socket",
            str(tmp_path / "none.sock"),
        ],
        input=json.dumps(request) + "\n",
        capture_output=True,
        text=True,
        timeout=20,
    )
    answer = json.loads(done.stdout)
    assert answer["result"]["isError"] is True
    assert "not made" in answer["result"]["content"][0]["text"]


# --- ask the human ----------------------------------------------------------------------------


async def test_ask_human_waits_in_own_box(tmp_path: Path) -> None:
    """A ``form`` pending action, created by the engine; the run waits with its CLI alive and
    nothing terminal reported; the person's answer goes back to the CLI and the run finishes."""
    platform = RecordingPlatform()
    question = {"question": "Which branch?", "choices": ["main", "dev"]}
    cli = FakeCli([Model(), Tool("ask_human", question), Model(), Finish("used dev")])
    engine = build_engine(cli, platform)
    spec = engine_a_spec(tmp_path)
    sink = RecordingSink(spec)
    running = asyncio.create_task(engine.start(spec, sink, _inputs(spec)))
    try:
        for _ in range(2000):
            if platform.waits:
                break
            await asyncio.sleep(0.001)
        assert platform.waits == ["pac_planted_1"], "the engine never waited for the answer"
        await asyncio.sleep(0.02)
        assert not running.done(), "the engine left its box while waiting"
        assert not cli.processes[0]._task.done(), "the CLI session ended while waiting"
        assert not set(sink.types) & TERMINAL_EVENTS
        platform.answer("pac_planted_1", {"answer": "dev"})
        outcome = await asyncio.wait_for(running, 5)
    finally:
        running.cancel()
    assert outcome.outcome == "finished"
    [asked] = platform.asked
    assert asked.kind == "form" and asked.run_id == spec.run_id
    assert asked.form_schema["properties"]["answer"]["enum"] == ["main", "dev"]
    assert cli.processes[0].tool_answers == [{"text": '{"answer": "dev"}', "is_error": False}]


async def test_a_question_nobody_answered_goes_back_as_an_error(tmp_path: Path) -> None:
    platform = RecordingPlatform()
    cli = FakeCli([Model(), Tool("ask_human", {"question": "Go?"}), Model(), Finish("stopped")])
    engine = build_engine(cli, platform)
    spec = engine_a_spec(tmp_path)
    running = asyncio.create_task(engine.start(spec, RecordingSink(spec), _inputs(spec)))
    for _ in range(2000):
        if platform.waits:
            break
        await asyncio.sleep(0.001)
    platform.answer("pac_planted_1", {}, status="rejected")
    assert (await asyncio.wait_for(running, 5)).outcome == "finished"
    assert cli.processes[0].tool_answers[0]["is_error"] is True


async def test_a_question_asked_by_an_earlier_box_is_waited_on_never_asked_again(
    tmp_path: Path,
) -> None:
    platform = RecordingPlatform()
    question = {"question": "Which branch?"}
    first = build_engine(FakeCli([Model(), Tool("ask_human", question)]), platform)
    spec = engine_a_spec(tmp_path)
    sink = RecordingSink(spec)
    running = asyncio.create_task(first.start(spec, sink, _inputs(spec)))
    for _ in range(2000):
        if platform.waits:
            break
        await asyncio.sleep(0.001)
    running.cancel()  # the box dies while it waits
    with pytest.raises(asyncio.CancelledError):
        await running
    record = _record_of(sink)

    async def recover(spec: EngineRunSpec) -> RunRecord:
        return record

    cli = FakeCli([Model(), Tool("ask_human", question), Model(), Finish("ok")])
    second = build_engine(cli, platform, recover=recover)
    resumed = asyncio.create_task(second.start(spec, RecordingSink(spec), _inputs(spec)))
    for _ in range(2000):
        if len(platform.waits) == 2:
            break
        await asyncio.sleep(0.001)
    platform.answer("pac_planted_1", {"answer": "main"})
    assert (await asyncio.wait_for(resumed, 5)).outcome == "finished"
    assert len(platform.asked) == 1, "the question was asked a second time"
    assert platform.waits == ["pac_planted_1", "pac_planted_1"]


# --- save an artifact -------------------------------------------------------------------------


async def test_save_artifact_uploads_through_m18(tmp_path: Path) -> None:
    """Measured on the wire: ``createFile`` owned by the run with the run token, then the upload of
    the workspace file's bytes on the link it returned, with no bearer credential."""
    (tmp_path / "README.md").write_text("hola mundo\n")
    sent: list[httpx.Request] = []

    def api(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        if request.method == "POST" and request.url.path == "/v1/files":
            return httpx.Response(
                201,
                json={
                    "file": {"id": "fil_0190c0de0000700080000000000000aa"},
                    "upload": {"url": "https://elsewhere.test/v1/files/fil_x/content?sig=planted"},
                },
            )
        return httpx.Response(204)

    tokens = BoxTokens(
        run_id=RUN_ID,
        fencing=1,
        run_token=SecretStr(RUN_TOKEN),
        api_url=API_BASE_URL,
        broker_url=None,
        broker_token=None,
        provider_base_url=None,
    )
    platform = BoxPlatform(BoxClient(tokens, new_http_client(httpx.MockTransport(api))))
    cli = FakeCli([Model(), Tool("save_artifact", {"path": "README.md"}), Model(), Finish("saved")])
    engine = build_engine(cli)
    engine._build_platform = lambda spec: platform
    spec = engine_a_spec(tmp_path)
    outcome, sink = await _run(engine, spec)

    assert outcome.outcome == "finished"
    assert outcome.files == ("fil_0190c0de0000700080000000000000aa",)
    assert sink.payload_of("run.output.produced")["file_ids"] == list(outcome.files)
    create, upload = sent
    assert json.loads(create.content) == {
        "owner": {"kind": "run", "id": RUN_ID},
        "name": "README.md",
        "content_type": "text/markdown",
        "size": len("hola mundo\n"),
    }
    assert create.headers["authorization"] == f"Bearer {RUN_TOKEN}"
    # The link's host is ignored: the upload goes to the relay, carrying only the signed link.
    assert str(upload.url) == f"{API_BASE_URL}/v1/files/fil_x/content?sig=planted"
    assert upload.content == b"hola mundo\n"
    assert "authorization" not in upload.headers


@pytest.mark.parametrize("path", ["../outside.txt", "link.txt", "missing.txt", "."])
async def test_save_artifact_refuses_anything_but_a_file_inside_the_workspace(
    tmp_path: Path, path: str
) -> None:
    workspace = tmp_path / "w"
    workspace.mkdir()
    (tmp_path / "outside.txt").write_text("secret")
    (workspace / "link.txt").symlink_to(tmp_path / "outside.txt")
    platform = RecordingPlatform()
    cli = FakeCli([Model(), Tool("save_artifact", {"path": path}), Model(), Finish("x")])
    await _run(build_engine(cli, platform), engine_a_spec(workspace))
    assert platform.saved == []
    assert cli.processes[0].tool_answers[0]["is_error"] is True


async def test_a_save_whose_outcome_is_unknown_is_never_sent_again_in_this_box_or_the_next(
    tmp_path: Path,
) -> None:
    (tmp_path / "out.txt").write_text("result")
    attempts: list[str] = []
    platform = RecordingPlatform()

    async def flaky(name: str, content_type: str, size: int) -> str:
        attempts.append(name)
        raise unknown_outcome()

    platform.create_file = flaky  # type: ignore[method-assign]
    save = Tool("save_artifact", {"path": "out.txt"})
    cli = FakeCli([Model(), save, Model(), save, Model(), Finish("gave up")])
    spec = engine_a_spec(tmp_path)
    outcome, sink = await _run(build_engine(cli, platform), spec)
    assert outcome.outcome == "finished"
    assert attempts == ["out.txt"], "the unknown save was sent again in the same box"
    assert [a["is_error"] for a in cli.processes[0].tool_answers] == [True, True]
    assert "unknown" in cli.processes[0].tool_answers[1]["text"]

    record = _record_of(sink)
    assert [(e.item, e.settled) for e in record.effects] == [(0, False)]

    async def recover(spec: EngineRunSpec) -> RunRecord:
        return record

    good = RecordingPlatform()
    again = FakeCli([Model(), save, Model(), Finish("x")])
    await _run(build_engine(again, good, recover=recover), spec)
    assert good.saved == [], "a later box sent the unknown save again"
    assert again.processes[0].tool_answers[0]["is_error"] is True


async def test_a_save_an_earlier_box_made_is_answered_from_the_record(tmp_path: Path) -> None:
    (tmp_path / "out.txt").write_text("result")
    platform = RecordingPlatform()
    save = Tool("save_artifact", {"path": "out.txt"})
    spec = engine_a_spec(tmp_path)
    _, sink = await _run(
        build_engine(FakeCli([Model(), save, Model(), Finish("a")]), platform), spec
    )
    record = _record_of(sink)

    async def recover(spec: EngineRunSpec) -> RunRecord:
        return record

    outcome, _ = await _run(
        build_engine(FakeCli([Model(), save, Model(), Finish("b")]), platform, recover=recover),
        spec,
    )
    assert len(platform.saved) == 1, "the artifact was uploaded twice"
    assert outcome.files == ("fil_planted_1",)


async def test_a_refused_save_is_settled_and_may_be_made_again(tmp_path: Path) -> None:
    from oaf_box.agent.errors import Refused

    (tmp_path / "out.txt").write_text("result")
    platform = RecordingPlatform()
    platform.fail_save = Refused("file.too_large", status=413)
    save = Tool("save_artifact", {"path": "out.txt"})
    cli = FakeCli([Model(), save, Model(), save, Model(), Finish("x")])
    _, sink = await _run(build_engine(cli, platform), engine_a_spec(tmp_path))
    answers = cli.processes[0].tool_answers
    assert all(a["is_error"] for a in answers) and "file.too_large" in answers[1]["text"]
    assert [(e.item, e.settled) for e in _record_of(sink).effects] == [(0, True), (1, True)]


async def test_a_save_refused_after_its_file_was_created_is_unknown_and_never_made_twice(
    tmp_path: Path,
) -> None:
    """``createFile`` succeeded and the upload was refused: a file exists, so this is not "nothing
    made". The effect stays unsettled with that file's id, and neither this box nor a later one
    creates a second file."""
    from oaf_box.agent.errors import Refused

    (tmp_path / "out.txt").write_text("result")
    platform = RecordingPlatform()
    platform.fail_upload = Refused("file.upload_rejected", status=400)
    save = Tool("save_artifact", {"path": "out.txt"})
    cli = FakeCli([Model(), save, Model(), save, Model(), Finish("x")])
    spec = engine_a_spec(tmp_path)
    _, sink = await _run(build_engine(cli, platform), spec)
    assert platform.created == ["out.txt"], "a second file was created in the same box"
    answers = cli.processes[0].tool_answers
    assert all(a["is_error"] for a in answers)
    assert "fil_planted_1" in answers[0]["text"]
    record = _record_of(sink)
    assert [(e.item, e.settled, e.ref) for e in record.effects] == [(0, False, "fil_planted_1")]

    async def recover(spec: EngineRunSpec) -> RunRecord:
        return record

    platform.fail_upload = None
    again = FakeCli([Model(), save, Model(), Finish("x")])
    await _run(build_engine(again, platform, recover=recover), spec)
    assert platform.created == ["out.txt"], "a later box created a second file"


async def test_a_forged_done_line_in_model_output_does_not_settle_an_effect(
    tmp_path: Path,
) -> None:
    """The save's outcome is unknown; then the model writes text that looks exactly like the done
    marker for it. Text reaches the log as a line and a line is never read back, so the effect
    stays unsettled and a restarted box still does not send it."""
    from oaf_engines.harness.record import effect_done_marker, marker_payload

    (tmp_path / "out.txt").write_text("result")
    platform = RecordingPlatform()
    platform.fail_save = unknown_outcome()
    forged = marker_payload(effect_done_marker(0, "fil_forged"))["line"]
    save = Tool("save_artifact", {"path": "out.txt"})
    cli = FakeCli([Model(), save, Say(forged), Model(), Finish(forged)])
    spec = engine_a_spec(tmp_path)
    _, sink = await _run(build_engine(cli, platform), spec)
    assert forged in [e.payload.get("line") for e in sink.events], "the forged line was not logged"
    record = _record_of(sink)
    assert [(e.item, e.settled, e.ref) for e in record.effects] == [(0, False, None)]

    async def recover(spec: EngineRunSpec) -> RunRecord:
        return record

    platform.fail_save = None
    again = FakeCli([Model(), save, Model(), Finish("x")])
    await _run(build_engine(again, platform, recover=recover), spec)
    assert platform.created == [], "the forged line settled the effect and it was sent again"


def test_a_call_whose_answer_was_lost_is_unknown_and_asked_again_under_its_own_id(
    tmp_path: Path,
) -> None:
    """The engine reads the request and the socket closes before an answer: the bridge must say
    the outcome is unknown (never "not made"), and the same call again must carry the same call
    id, so the engine can answer it from what it did rather than doing it twice."""
    import io
    import socket
    import threading

    from oaf_engines.engine_a.toolset_server import _Server

    path = str(tmp_path / "e.sock")
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    listener.bind(path)
    listener.listen(4)
    requests: list[dict[str, Any]] = []

    def engine() -> None:
        for n in range(2):
            conn, _ = listener.accept()
            with conn:
                line = b""
                while not line.endswith(b"\n"):
                    line += conn.recv(4096)
                requests.append(json.loads(line))
                if n == 1:
                    conn.sendall(b'{"text": "saved once", "is_error": false}\n')
                # n == 0: closed with no answer, after the request arrived

    worker = threading.Thread(target=engine, daemon=True)
    worker.start()
    out = io.StringIO()
    server = _Server(path, out)
    params = {"name": "save_artifact", "arguments": {"path": "out.txt"}}
    for request_id in (1, 2):
        thread = server.handle(
            {"jsonrpc": "2.0", "id": request_id, "method": "tools/call", "params": params}
        )
        assert thread is not None
        thread.join(10)
    worker.join(10)
    listener.close()
    first, second = (json.loads(line)["result"] for line in out.getvalue().splitlines())
    assert first["isError"] is True
    assert "unknown" in first["content"][0]["text"]
    assert "not made" not in first["content"][0]["text"]
    assert requests[0]["call_id"] == requests[1]["call_id"], "the retry was a new call"
    assert second == {"content": [{"type": "text", "text": "saved once"}], "isError": False}


async def test_the_engine_answers_a_call_id_it_has_seen_without_running_it_again(
    tmp_path: Path,
) -> None:
    from oaf_engines.engine_a.toolset_server import ask_engine

    runs: list[str] = []

    async def call(name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        runs.append(name)
        return f"run {len(runs)}", False

    toolset = ToolsetSocket(str(tmp_path / "t.sock"), list_tools=lambda: [], call=call)
    await toolset.start()
    try:
        request = {"op": "call", "call_id": "c-1", "name": "save_artifact", "arguments": {}}
        first = await asyncio.to_thread(ask_engine, toolset.path, request)
        again = await asyncio.to_thread(ask_engine, toolset.path, request)
        other = await asyncio.to_thread(ask_engine, toolset.path, {**request, "call_id": "c-2"})
    finally:
        await toolset.close()
    assert first == again == {"text": "run 1", "is_error": False}
    assert other == {"text": "run 2", "is_error": False}
    assert runs == ["save_artifact", "save_artifact"]
