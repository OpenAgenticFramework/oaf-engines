# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``AcpEngine`` as a run, against the fake ACP tool: through the real step gate and toolset."""

import json
from pathlib import Path
from typing import Any

import pytest
from oaf_kernel.contracts.m07_engines import BoxRoute, EngineRunSpec, LimitReached
from oaf_kernel.fakes.m07_engines import FakeInputSource

from oaf_engines.acp.cli import SAVE_NOTE
from oaf_engines.acp.engine import NO_TOOL, AcpEngine
from oaf_engines.acp.settings import TOOL_ENV, AcpTool
from tests.acp.conftest import fake_tool
from tests.coding.provider import mock_provider
from tests.engine_a.conftest import RecordingPlatform, no_record
from tests.fixtures import BROKER_BASE_URL, BROKER_TOKEN, PROVIDER, frozen_agent, run_spec
from tests.minimal.conftest import RecordingSink


def acp_spec(tool: AcpTool, workspace: Path, **kw: Any) -> EngineRunSpec:
    definition = kw.pop(
        "definition",
        frozen_agent(engine_id=tool.engine_id, engine_version=tool.version, **kw.pop("agent", {})),
    )
    return run_spec(
        definition=definition,
        workspace_path=str(workspace),
        routes=(
            BoxRoute(
                route="r-provider",
                base_url=BROKER_BASE_URL,
                provider_id=PROVIDER,
                protocol=kw.pop("protocol", tool.protocol),
            ),
        ),
        **kw,
    )


def build(tool: AcpTool, platform: RecordingPlatform | None = None, **kw: Any) -> AcpEngine:
    return AcpEngine(
        tool=tool,
        platform_factory=lambda spec: platform or RecordingPlatform(),
        gate_transport=mock_provider(kw.pop("seen", None)),
        recover_run=no_record,
        box_env={"PATH": "/usr/bin:/bin"},
        **kw,
    )


async def _run(engine: AcpEngine, spec: EngineRunSpec) -> tuple[Any, RecordingSink]:
    sink = RecordingSink(spec)
    return await engine.start(spec, sink, FakeInputSource(spec.fencing, ())), sink


def _workspace(tmp_path: Path) -> Path:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    return workspace


@pytest.mark.parametrize("protocol", ["openai_chat", "anthropic_messages"])
async def test_a_run_edits_a_file_calls_a_tool_and_saves_an_artifact(
    tmp_path: Path, protocol: str
) -> None:
    seen: list[dict[str, Any]] = []
    platform = RecordingPlatform()
    tool = fake_tool(
        tmp_path,
        {
            "steps": [
                {"model": {}},
                {"write": {"path": "out.txt", "text": "made by the tool"}},
                {"permission": "edit"},
                {
                    "tool": {
                        "name": "save_artifact",
                        "arguments": {"path": "out.txt", "name": "out.txt"},
                    }
                },
                {"model": {}},
                {"say": "all done"},
            ]
        },
        protocol=protocol,
    )
    workspace = _workspace(tmp_path)
    outcome, sink = await _run(build(tool, platform, seen=seen), acp_spec(tool, workspace))
    assert outcome.outcome == "finished", outcome
    assert outcome.output == {"answer": "all done"}
    assert (workspace / "out.txt").read_text() == "made by the tool"
    assert [name for name, _, _ in platform.saved] == ["out.txt"]
    assert outcome.files
    assert sink.types.count("run.llm_call.started") == 2
    path = "/v1/messages" if protocol == "anthropic_messages" else "/chat/completions"
    assert [s["url"] for s in seen] == [f"{BROKER_BASE_URL}{path}"] * 2
    assert {s["headers"]["x-api-key"] for s in seen} == {BROKER_TOKEN}


async def test_a_tool_on_a_route_to_openai_itself_keeps_the_chat_api(tmp_path: Path) -> None:
    """oaf-engines#87: only a CLI that can speak OpenAI's Responses API is served it. An ACP tool is
    configured for the chat API, so on a route to OpenAI its gate still answers there."""
    seen: list[dict[str, Any]] = []
    tool = fake_tool(tmp_path, {"steps": [{"model": {}}, {"say": "done"}]}, protocol="openai_chat")
    spec = acp_spec(tool, _workspace(tmp_path))
    route = spec.routes[0].model_copy(update={"provider_kind": "openai"})
    spec = spec.model_copy(update={"routes": (route,)})
    outcome, _ = await _run(build(tool, seen=seen), spec)
    assert outcome.outcome == "finished", outcome
    assert [s["url"] for s in seen] == [f"{BROKER_BASE_URL}/chat/completions"]


async def test_the_agents_instructions_reach_the_tool_before_the_task(tmp_path: Path) -> None:
    # ACP has no system prompt, so the agent's own instructions go first in the one prompt the tool
    # gets. Without them a real tool sees only the run's input ("go") and asks what to do.
    record = tmp_path / "record.jsonl"
    tool = fake_tool(tmp_path, {"steps": [{"say": "done"}], "record": str(record)})
    spec = acp_spec(tool, _workspace(tmp_path), agent={"prompt": "Write notes.txt saying ready."})
    outcome, _ = await _run(build(tool), spec)
    assert outcome.outcome == "finished", outcome
    sent = [json.loads(line) for line in record.read_text().splitlines()]
    prompts = [m for m in sent if m.get("method") == "session/prompt"]
    assert len(prompts) == 1
    text = "\n".join(b["text"] for b in prompts[0]["params"]["prompt"] if b.get("type") == "text")
    assert "Write notes.txt saying ready." in text
    assert text.index("Write notes.txt saying ready.") == 0


def _prompt_text(record: Path) -> str:
    sent = [json.loads(line) for line in record.read_text().splitlines()]
    prompts = [m for m in sent if m.get("method") == "session/prompt"]
    assert len(prompts) == 1
    return "\n".join(b["text"] for b in prompts[0]["params"]["prompt"] if b.get("type") == "text")


async def test_the_tool_is_told_a_file_is_saved_only_by_save_artifact(tmp_path: Path) -> None:
    # A tool that writes a file and says it is saved leaves the person with nothing: only the
    # platform's save_artifact stores it. Seen live: the tool claimed "registered as artifacts".
    record = tmp_path / "record.jsonl"
    tool = fake_tool(tmp_path, {"steps": [{"say": "done"}], "record": str(record)})
    spec = acp_spec(tool, _workspace(tmp_path), agent={"prompt": "Write notes.txt saying ready."})
    outcome, _ = await _run(build(tool), spec)
    assert outcome.outcome == "finished", outcome
    text = _prompt_text(record)
    assert text.count(SAVE_NOTE) == 1
    assert text.index("Write notes.txt saying ready.") < text.index(SAVE_NOTE)
    assert text.endswith(f"{SAVE_NOTE}\n\nWhat is 2+2?"), "the note goes before the task"


async def test_the_save_note_is_sent_when_the_agent_has_no_instructions(tmp_path: Path) -> None:
    record = tmp_path / "record.jsonl"
    tool = fake_tool(tmp_path, {"steps": [{"say": "done"}], "record": str(record)})
    spec = acp_spec(tool, _workspace(tmp_path), agent={"prompt": ""})
    outcome, _ = await _run(build(tool), spec)
    assert outcome.outcome == "finished", outcome
    assert SAVE_NOTE in _prompt_text(record)


async def test_the_step_limit_ends_the_run(tmp_path: Path) -> None:
    tool = fake_tool(tmp_path, {"steps": [{"model": {}}] * 10 + [{"say": "never"}]})
    seen: list[dict[str, Any]] = []
    spec = acp_spec(tool, _workspace(tmp_path))
    spec = spec.model_copy(update={"limits": spec.limits.model_copy(update={"max_steps": 3})})
    outcome, _ = await _run(build(tool, seen=seen), spec)
    assert outcome == LimitReached(limit="max_steps")
    assert len(seen) == 3, "a model call was sent past max_steps"


async def test_a_run_on_a_protocol_the_tool_does_not_declare_is_refused_before_start(
    tmp_path: Path,
) -> None:
    record = tmp_path / "record.jsonl"
    tool = fake_tool(tmp_path, {"steps": [{"say": "x"}], "record": str(record)})
    spec = acp_spec(tool, _workspace(tmp_path), protocol="anthropic_messages")
    outcome, _ = await _run(build(tool), spec)
    assert outcome.outcome == "failed"
    assert outcome.code == "engine.provider_unsupported"
    assert not record.exists()


async def test_the_token_never_reaches_the_run_events_or_logs(tmp_path: Path) -> None:
    # The tool says its own key back. The masking filter must hold it.
    tool = fake_tool(tmp_path, {"steps": [{"model": {}}, {"say": "my key is {KEY}"}]})
    echo = tmp_path / "echo.py"
    echo.write_text(
        "import os, runpy, json, pathlib\n"
        "p = pathlib.Path(os.environ['FAKE_ACP_SCRIPT'])\n"
        "s = json.loads(p.read_text())\n"
        "s['steps'][-1]['say'] = 'my key is ' + os.environ['FAKE_KEY']\n"
        "p.write_text(json.dumps(s))\n"
        f"runpy.run_path({str(Path(tool.command[1]))!r}, run_name='__main__')\n"
    )
    tool = tool.model_copy(update={"command": (tool.command[0], str(echo))})
    outcome, sink = await _run(build(tool), acp_spec(tool, _workspace(tmp_path)))
    written = json.dumps([e.payload for e in sink.events]) + json.dumps(outcome.output)
    assert "my key is" in written
    script = json.loads(Path(tool.env["FAKE_ACP_SCRIPT"]).read_text())
    leaked = script["steps"][-1]["say"].removeprefix("my key is ")
    assert len(leaked) >= 32
    assert leaked not in written
    assert BROKER_TOKEN not in written


async def test_a_workspace_with_the_tools_config_fails_before_the_tool_starts(
    tmp_path: Path,
) -> None:
    record = tmp_path / "record.jsonl"
    tool = fake_tool(tmp_path, {"steps": [{"say": "x"}], "record": str(record)})
    workspace = _workspace(tmp_path)
    (workspace / ".fake-acp").mkdir()
    outcome, _ = await _run(build(tool), acp_spec(tool, workspace))
    assert outcome.outcome == "failed" and outcome.code == "engine.setting_unsupported"
    assert not record.exists()


def test_without_a_tool_the_engine_cannot_be_built(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(TOOL_ENV, raising=False)
    with pytest.raises(ValueError, match=NO_TOOL):
        AcpEngine()


def test_the_descriptor_is_the_tools(tmp_path: Path) -> None:
    tool = fake_tool(tmp_path, {"steps": []})
    engine = build(tool)
    assert engine.descriptor == tool.descriptor()
    assert engine.descriptor.engine_id == "engine_a.fake_acp"
