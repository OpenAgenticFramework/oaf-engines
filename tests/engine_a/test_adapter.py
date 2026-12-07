# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``EngineA`` itself: the broker route and the broker token and nothing else, never a login, the
refusals before the CLI starts, the step budget across boxes, and how a CLI run ends."""

import json
from pathlib import Path
from typing import Any

import pytest
from oaf_kernel.contracts.m07_engines import BoxRoute, EngineRunSpec, LimitReached
from oaf_kernel.fakes.m07_engines import FakeInputSource
from oaf_kernel.testing.m07_engines import PlanCallTool, PlanFinish

from oaf_engines.engine_a.cli import (
    BUILTIN_TOOLS,
    ENV_PASSED,
    LOGIN_SETTINGS,
    CliInvocation,
    CliProcess,
    login_state,
)
from oaf_engines.harness.record import RunRecord, read_markers
from tests.engine_a.conftest import RecordingPlatform, build_engine, engine_a_spec
from tests.engine_a.fake_cli import FakeCli, Finish, Model, Say
from tests.fixtures import BROKER_BASE_URL, BROKER_TOKEN, PROVIDER, RUN_TOKEN, frozen_agent
from tests.minimal.conftest import RecordingSink

#: A provider key, a login token and cloud credentials, planted in the box's own environment.
PLANTED_KEY = "sk-ant-PLANTED-0d9e8f7a6b5c4d3e2f1a"
PLANTED_LOGIN = "oauth-PLANTED-77aa88bb99cc"


async def _run(engine: Any, spec: EngineRunSpec) -> tuple[Any, RecordingSink]:
    sink = RecordingSink(spec)
    return await engine.start(spec, sink, FakeInputSource(spec.fencing, ())), sink


class Scanning(FakeCli):
    """A fake CLI that, when started, reads every file the engine prepared for it."""

    def __init__(self, *args: Any, **kw: Any) -> None:
        super().__init__(*args, **kw)
        self.files: dict[str, bytes] = {}
        self.home_entries: list[str] = []

    async def __call__(self, invocation: CliInvocation) -> CliProcess:
        home = Path(invocation.env["HOME"])
        self.home_entries = sorted(str(p.relative_to(home)) for p in home.rglob("*"))
        for path in home.parent.rglob("*"):
            if path.is_file():
                self.files[str(path)] = path.read_bytes()
        return await super().__call__(invocation)


async def test_cli_configured_with_broker_route_and_broker_token_only(tmp_path: Path) -> None:
    box_env = {name: PLANTED_KEY for name in LOGIN_SETTINGS}
    box_env.update({"PATH": "/usr/bin:/bin", "CLAUDE_CODE_OAUTH_TOKEN": PLANTED_LOGIN})
    seen: list[dict[str, Any]] = []
    cli = Scanning([Model(), Say("done it"), Model(), Finish("ok")])
    engine = build_engine(cli, seen=seen, box_env=box_env)
    outcome, _ = await _run(engine, engine_a_spec(tmp_path))
    assert outcome.outcome == "finished"

    [invocation] = cli.invocations
    env = invocation.env
    # The CLI's key is its own per-box token, never the broker token, which only the gate holds.
    assert len(env["ANTHROPIC_API_KEY"]) >= 32 and env["ANTHROPIC_API_KEY"] != BROKER_TOKEN
    assert env["ANTHROPIC_BASE_URL"].startswith("http://127.0.0.1:")
    for value in env.values():
        assert PLANTED_KEY not in value and PLANTED_LOGIN not in value
        assert BROKER_TOKEN not in value, "the broker token reached the CLI's environment"
        assert RUN_TOKEN not in value, "the run token reached the CLI's environment"
    from oaf_engines.engine_a.cli import _MODEL_SETTINGS, _QUIET

    built = {"HOME", "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "CLAUDE_CODE_MAX_OUTPUT_TOKENS"}
    allowed = set(ENV_PASSED) | built | set(_MODEL_SETTINGS) | set(_QUIET)
    assert set(env) <= allowed, sorted(set(env) - allowed)
    for path, data in cli.files.items():
        for secret in (PLANTED_KEY, PLANTED_LOGIN, BROKER_TOKEN, RUN_TOKEN):
            assert secret.encode() not in data, (path, secret)
    # What reached the broker: the route's own address, with the broker token (swapped in by the
    # gate) as the key, and never the CLI's token.
    assert seen and all(s["url"].startswith(f"{BROKER_BASE_URL}/v1/messages") for s in seen)
    assert {s["headers"]["x-api-key"] for s in seen} == {BROKER_TOKEN}
    assert env["ANTHROPIC_API_KEY"] not in json.dumps([s["headers"] for s in seen])


async def test_a_new_cli_token_per_box_and_it_never_reaches_an_event(tmp_path: Path) -> None:
    first, second = FakeCli([Model(), Finish("a")]), FakeCli([Model(), Finish("b")])
    await _run(build_engine(first), engine_a_spec(tmp_path))
    token = first.invocations[0].env["ANTHROPIC_API_KEY"]
    await _run(build_engine(second), engine_a_spec(tmp_path))
    assert second.invocations[0].env["ANTHROPIC_API_KEY"] != token

    class Echoing(FakeCli):
        async def __call__(self, invocation: CliInvocation) -> CliProcess:
            self.script = (
                Model(),
                Say(f"my key is {invocation.env['ANTHROPIC_API_KEY']}"),
                Model(),
                Finish("ok"),
            )
            return await super().__call__(invocation)

    echo = Echoing([])
    _, sink = await _run(build_engine(echo), engine_a_spec(tmp_path))
    leaked = echo.invocations[0].env["ANTHROPIC_API_KEY"]
    written = json.dumps([e.payload for e in sink.events])
    assert "my key is" in written and leaked not in written


async def test_engine_a_refuses_subscription_login_settings(tmp_path: Path) -> None:
    """No login reaches the CLI: it runs ``--bare`` (API-key setting only, no login or keychain
    read) with user settings only, from a ``HOME`` that is empty when it starts; and a CLI that
    says its key came from anywhere else is stopped and the run refused."""
    cli = Scanning([Model(), Finish("ok")])
    await _run(
        build_engine(cli, box_env={"CLAUDE_CODE_OAUTH_TOKEN": PLANTED_LOGIN}),
        engine_a_spec(tmp_path),
    )
    argv = cli.invocations[0].argv
    assert "--bare" in argv
    assert argv[argv.index("--setting-sources") + 1] == "user"
    assert cli.home_entries == [], "the CLI's HOME was not empty"
    assert "CLAUDE_CODE_OAUTH_TOKEN" not in cli.invocations[0].env

    class LoggedIn(FakeCli):
        async def __call__(self, invocation: CliInvocation) -> CliProcess:
            process = await super().__call__(invocation)
            original = process._emit  # type: ignore[attr-defined]

            def emit(line: dict[str, Any]) -> None:
                if line.get("subtype") == "init":
                    line = {**line, "apiKeySource": "/login managed key"}
                original(line)

            process._emit = emit  # type: ignore[attr-defined]
            return process

    logged_in = LoggedIn([Model(), Model(), Finish("should not count")])
    outcome, sink = await _run(build_engine(logged_in), engine_a_spec(tmp_path))
    assert outcome.outcome == "failed" and outcome.code == "engine.setting_unsupported"
    assert "credential other than the one this box gave it" in outcome.message


def test_the_image_check_finds_login_state_and_a_clean_home_has_none(tmp_path: Path) -> None:
    clean, dirty = tmp_path / "clean", tmp_path / "dirty"
    clean.mkdir()
    (dirty / ".claude").mkdir(parents=True)
    (dirty / ".claude" / ".credentials.json").write_text("{}")
    (dirty / ".claude.json").write_text("{}")
    assert login_state((clean,)) == []
    assert login_state((clean, dirty)) == [str(dirty / ".claude"), str(dirty / ".claude.json")]


def test_the_cli_gets_its_file_and_shell_tools_and_the_toolset_and_nothing_that_asks() -> None:
    from oaf_engines.engine_a.cli import build_argv

    argv = build_argv(
        model="m",
        tool_servers=Path("/t.json"),
        system_prompt_file=None,
        session_id="s",
        resume=False,
    )
    assert argv[argv.index("--permission-mode") + 1] == "dontAsk"
    assert argv[argv.index("--tools") + 1] == ",".join(BUILTIN_TOOLS)
    assert argv[argv.index("--allowedTools") + 1].endswith(",mcp__oaf")
    assert "--strict-mcp-config" in argv and "--session-id" in argv
    resumed = build_argv(
        model="m",
        tool_servers=Path("/t.json"),
        system_prompt_file=None,
        session_id="s",
        resume=True,
    )
    assert resumed[resumed.index("--resume") + 1] == "s" and "--session-id" not in resumed


@pytest.mark.parametrize(
    "route",
    [
        BoxRoute(route="r", base_url=BROKER_BASE_URL, provider_id=PROVIDER, protocol="openai_chat"),
        BoxRoute(
            route="r", base_url=BROKER_BASE_URL, provider_id=PROVIDER, protocol="bedrock_converse"
        ),
        BoxRoute(route="r", base_url=BROKER_BASE_URL, provider_id=PROVIDER),
        BoxRoute(route="r", base_url=BROKER_BASE_URL, provider_id="prv_other"),
    ],
)
async def test_a_provider_engine_a_cannot_use_is_refused_before_the_cli_starts(
    tmp_path: Path, route: BoxRoute
) -> None:
    cli = FakeCli([Model(), Finish("x")])
    spec = engine_a_spec(tmp_path).model_copy(update={"routes": (route,)})
    outcome, sink = await _run(build_engine(cli), spec)
    assert outcome.outcome == "failed" and outcome.code == "engine.provider_unsupported"
    assert cli.invocations == []
    assert "run.llm_call.started" not in sink.types


async def test_a_run_with_no_workspace_is_refused_before_the_cli_starts(tmp_path: Path) -> None:
    cli = FakeCli([Model(), Finish("x")])
    spec = engine_a_spec(tmp_path).model_copy(update={"workspace_path": None})
    outcome, _ = await _run(build_engine(cli), spec)
    assert outcome.code == "engine.setting_unsupported" and cli.invocations == []


async def test_no_model_call_past_max_steps_even_across_a_box_restart(tmp_path: Path) -> None:
    """The first box spends both steps (the second call in flight when it died counts, because
    its marker was written before it was sent). The next box starts with the record and makes no
    model call at all; the control, a record one step short, makes exactly one."""
    spec = engine_a_spec(tmp_path)
    spec = spec.model_copy(update={"limits": spec.limits.model_copy(update={"max_steps": 2})})
    first = FakeCli([Model(), Model(), Model(), Finish("too late")])
    outcome, sink = await _run(build_engine(first), spec)
    assert outcome == LimitReached(limit="max_steps")
    assert first.processes[0].model_answers == [200, 200, 400]
    steps, _ = read_markers([e.model_dump(mode="json") for e in sink.events])
    assert steps == 2

    async def spent(spec: EngineRunSpec) -> RunRecord:
        return RunRecord(steps=steps)

    second = FakeCli([Model(), Finish("x")])
    outcome, sink = await _run(build_engine(second, recover=spent), spec)
    assert outcome == LimitReached(limit="max_steps")
    assert second.invocations == [], "a box with no step left started the CLI"
    assert sink.types[-1] == "run.limit.reached"

    async def one_left(spec: EngineRunSpec) -> RunRecord:
        return RunRecord(steps=1)

    control = FakeCli([Model(), Model(), Finish("x")])
    outcome, _ = await _run(build_engine(control, recover=one_left), spec)
    assert outcome == LimitReached(limit="max_steps")
    assert control.processes[0].model_answers == [200, 400]


async def test_a_write_whose_outcome_is_unknown_is_not_sent_again_by_a_restarted_box() -> None:
    """A pinned write/act tool through M09's ledger (the minimal engine's path): its outcome stays
    unknown in the first box, and a box started again for the same run — ``start``, as the
    harness does after a lost box — reaches the same unsettled entry and does not send it."""
    from oaf_kernel.contracts.m05_tools import ReconcileOutcome

    from tests.conformance.test_engine_a_conformance import EngineAHarness

    harness = EngineAHarness()
    b = PlanCallTool("tool.write_b", outcome_unknown=True, has_reconcile=True)
    first = harness.engine([b, PlanFinish({"answer": "first box"})])
    first._runner.script_reconcile("tool.write_b", ReconcileOutcome(outcome="unknown"))
    spec = harness.spec(max_steps=20)
    await first.start(spec, harness.sink_for(spec), harness.inputs_for(spec))
    assert first.tool_executions == ["tool.write_b"]

    second = harness.engine([b, PlanFinish({"answer": "second box"})])
    second._runner.script_reconcile("tool.write_b", ReconcileOutcome(outcome="unknown"))
    outcome = await second.start(spec, harness.sink_for(spec), harness.inputs_for(spec))
    assert outcome.outcome == "finished"
    assert second.tool_executions == [], "the unknown write was sent again"
    assert {i.item_index for i in second.ledger_calls} == {0}


async def test_a_cli_that_exits_without_a_result_is_cli_exited(tmp_path: Path) -> None:
    from tests.engine_a.fake_cli import Crash

    outcome, sink = await _run(build_engine(FakeCli([Model(), Crash(3)])), engine_a_spec(tmp_path))
    assert outcome.code == "engine.cli_exited" and "exit 3" in outcome.message
    assert any("stderr" in e.payload.get("line", "") for e in sink.events)


async def test_a_provider_error_is_llm_error_and_another_model_is_refused(tmp_path: Path) -> None:
    outcome, _ = await _run(build_engine(FakeCli([Model(fails=True)])), engine_a_spec(tmp_path))
    assert outcome.code == "engine.llm_error" and "500" in outcome.message
    seen: list[dict[str, Any]] = []
    cli = FakeCli([Model(model="another-model"), Finish("x")])
    outcome, _ = await _run(build_engine(cli, seen=seen), engine_a_spec(tmp_path))
    assert outcome.code == "engine.llm_error" and seen == []


async def test_a_structured_answer_gets_one_repair_turn_in_the_same_session(tmp_path: Path) -> None:
    schema = {"type": "object", "required": ["n"], "properties": {"n": {"type": "integer"}}}
    definition = frozen_agent(engine_id="engine_a.claude_code", engine_version="0.1.0")
    definition = definition.model_copy(update={"output_schema": schema})
    cli = FakeCli([Model(), Finish("four")], repair=[Model(), Finish('{"n": 4}')])
    outcome, sink = await _run(build_engine(cli), engine_a_spec(tmp_path, definition=definition))
    assert outcome.outcome == "finished" and outcome.output == {"data": {"n": 4}}
    first, repair = cli.invocations
    session = first.argv[first.argv.index("--session-id") + 1]
    assert repair.argv[repair.argv.index("--resume") + 1] == session
    assert "not JSON" in repair.stdin


async def test_the_broker_token_never_reaches_an_event(tmp_path: Path) -> None:
    cli = FakeCli(
        [Model(), Say(f"the key is {BROKER_TOKEN}"), Model(), Finish(f"ok {BROKER_TOKEN}")]
    )
    outcome, sink = await _run(build_engine(cli, RecordingPlatform()), engine_a_spec(tmp_path))
    written = json.dumps([e.payload for e in sink.events]) + json.dumps(outcome.output)
    assert BROKER_TOKEN not in written
    assert "the key is" in written


async def test_a_stop_ends_the_cli_and_the_run_as_stopped(tmp_path: Path) -> None:
    import asyncio

    from tests.engine_a.fake_cli import Hang

    cli = FakeCli([Model(), Hang()])
    engine = build_engine(cli)
    spec = engine_a_spec(tmp_path)
    sink = RecordingSink(spec)
    running = asyncio.create_task(engine.start(spec, sink, FakeInputSource(spec.fencing, ())))
    for _ in range(2000):
        if cli.processes and cli.processes[0].model_answers:
            break
        await asyncio.sleep(0.001)
    await engine.stop("cancelled")
    outcome = await asyncio.wait_for(running, 5)
    assert outcome.outcome == "stopped" and outcome.reason == "cancelled"
    assert cli.processes[0]._task.done()
    assert not {"run.engine.finished", "run.engine.failed"} & set(sink.types)


@pytest.mark.parametrize("task_input", [{}, {"message": ""}, {"message": "  \n"}])
async def test_engine_a_renders_an_empty_input_as_the_platform_user_turn(
    tmp_path: Path, task_input: dict[str, str]
) -> None:
    """OpenAgenticFramework#593 point 4, for engine A as for the minimal engine: an agent that
    needs no input runs, and the CLI's turn is the platform's fixed text and nothing else."""
    from oaf_engines.minimal.prompt import EMPTY_INPUT_TURN

    cli = FakeCli([Model(), Finish("ok")])
    outcome, _ = await _run(build_engine(cli), engine_a_spec(tmp_path, task_input=task_input))
    assert outcome.outcome == "finished"
    [invocation] = cli.invocations
    assert EMPTY_INPUT_TURN in invocation.stdin + " ".join(invocation.argv)
    assert "What is 2+2?" not in invocation.stdin + " ".join(invocation.argv)
