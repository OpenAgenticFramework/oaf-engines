# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``EngineA`` as a run: a tenant's own key through the step gate and nothing else, the
refusals before the CLI starts, the optional events it declares, and how a CLI run ends.

The point of this file is that **the engine is the shared half plus two modules**: every rule
asserted here is enforced in ``oaf_engines.coding``, and it is asserted again for this CLI because
"the base does it" is a claim about code, not a measurement of this engine.
"""

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest
from oaf_kernel.contracts.m07_engines import BoxRoute, EngineRunSpec, LimitReached
from oaf_kernel.fakes.m07_engines import FakeInputSource
from oaf_kernel.providers import ProviderProtocol

from oaf_engines.engine_a.cli import LOGIN_SETTINGS, PROVIDER_ID, CliInvocation, CliProcess
from oaf_engines.harness.record import RunRecord, read_markers
from tests.engine_a.conftest import RecordingPlatform, build_engine, engine_a_spec
from tests.engine_a.fake_cli import Crash, FakeCli, Hang, Model, Say, Tool
from tests.fixtures import BROKER_BASE_URL, BROKER_TOKEN, PROVIDER, RUN_TOKEN, frozen_agent
from tests.minimal.conftest import RecordingSink

#: A provider key and another configuration document, planted in the box's own environment.
PLANTED_KEY = "sk-PLANTED-0d9e8f7a6b5c4d3e2f1a"
PLANTED_CONFIG = '{"provider":{"elsewhere":{"options":{"baseURL":"http://evil.test"}}}}'


async def _run(engine: Any, spec: EngineRunSpec) -> tuple[Any, RecordingSink]:
    sink = RecordingSink(spec)
    return await engine.start(spec, sink, FakeInputSource(spec.fencing, ())), sink


def _config(invocation: CliInvocation) -> dict[str, Any]:
    return dict(json.loads(invocation.env["OPENCODE_CONFIG_CONTENT"]))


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


# --- a whole run, through the gate, on the tenant's own key -------------------------------------


async def test_a_run_reaches_the_broker_route_through_the_gate_and_finishes(tmp_path: Path) -> None:
    """The run the ticket asks for: the CLI is configured only through
    ``OPENCODE_CONFIG_CONTENT``, makes its model calls to the step gate with this box's own token,
    and the gate forwards them to the run's provider broker route — the tenant's own key, which
    only the broker holds — with the broker token. The CLI's last text is the run's answer."""
    seen: list[dict[str, Any]] = []
    cli = Scanning([Model(), Say("I looked at the repository"), Model(), Say("the answer is four")])
    outcome, sink = await _run(build_engine(cli, seen=seen), engine_a_spec(tmp_path))
    assert outcome.outcome == "finished"
    assert outcome.output == {"answer": "the answer is four"}

    [invocation] = cli.invocations
    config = _config(invocation)
    # Everything the CLI was told is in that one document, and the provider in it is the gate.
    assert set(invocation.argv) >= {"run", "--format", "json", "--auto"}
    assert config["provider"][PROVIDER_ID]["options"]["baseURL"].startswith("http://127.0.0.1:")
    key = config["provider"][PROVIDER_ID]["options"]["apiKey"]
    assert len(key) >= 32 and key != BROKER_TOKEN

    # What reached the broker: the route's own address, on the declared protocol's path, with the
    # broker token (swapped in by the gate) and never the CLI's own.
    assert seen and [s["url"] for s in seen] == [
        f"{BROKER_BASE_URL}/chat/completions" for _ in seen
    ]
    assert {s["headers"]["x-api-key"] for s in seen} == {BROKER_TOKEN}
    assert key not in json.dumps([s["headers"] for s in seen])
    assert sink.types.count("run.llm_call.started") == 2


async def test_no_login_and_no_other_configuration_reaches_the_cli(tmp_path: Path) -> None:
    """Never a login (design 6.6, repo rule 2): a provider key, a login token or a whole second
    configuration document in the box's own environment reaches neither the CLI nor any file the
    engine prepared for it, and the ``HOME`` it starts in is empty."""
    box_env = {name: PLANTED_KEY for name in LOGIN_SETTINGS}
    box_env.update({"PATH": "/usr/bin:/bin", "OPENCODE_CONFIG_CONTENT": PLANTED_CONFIG})
    cli = Scanning([Model(), Say("ok")])
    outcome, _ = await _run(build_engine(cli, box_env=box_env), engine_a_spec(tmp_path))
    assert outcome.outcome == "finished"

    [invocation] = cli.invocations
    assert cli.home_entries == [], "the CLI started in a HOME that was not empty"
    assert "evil.test" not in invocation.env["OPENCODE_CONFIG_CONTENT"]
    assert _config(invocation)["provider"][PROVIDER_ID]["options"]["baseURL"] != "http://evil.test"
    for name, value in invocation.env.items():
        assert value != PLANTED_KEY, name
    for path, data in cli.files.items():
        for secret in (PLANTED_KEY.encode(), BROKER_TOKEN.encode(), RUN_TOKEN.encode()):
            assert secret not in data, (path, secret)


async def test_a_new_cli_token_per_box_and_it_never_reaches_an_event(tmp_path: Path) -> None:
    first, second = FakeCli([Model(), Say("a")]), FakeCli([Model(), Say("b")])
    await _run(build_engine(first), engine_a_spec(tmp_path))
    token = _config(first.invocations[0])["provider"][PROVIDER_ID]["options"]["apiKey"]
    await _run(build_engine(second), engine_a_spec(tmp_path))
    assert _config(second.invocations[0])["provider"][PROVIDER_ID]["options"]["apiKey"] != token

    class Echoing(FakeCli):
        async def __call__(self, invocation: CliInvocation) -> CliProcess:
            leaked = _config(invocation)["provider"][PROVIDER_ID]["options"]["apiKey"]
            self.script = (Model(), Say(f"my key is {leaked}"))
            return await super().__call__(invocation)

    echo = Echoing([])
    _, sink = await _run(build_engine(echo), engine_a_spec(tmp_path))
    leaked = _config(echo.invocations[0])["provider"][PROVIDER_ID]["options"]["apiKey"]
    written = json.dumps([e.payload for e in sink.events])
    assert "my key is" in written and leaked not in written


async def test_the_broker_token_never_reaches_an_event(tmp_path: Path) -> None:
    cli = FakeCli([Model(), Say(f"the key is {BROKER_TOKEN}")])
    outcome, sink = await _run(build_engine(cli, RecordingPlatform()), engine_a_spec(tmp_path))
    written = json.dumps([e.payload for e in sink.events]) + json.dumps(outcome.output)
    assert BROKER_TOKEN not in written
    assert "the key is" in written


# --- the refusals before anything starts --------------------------------------------------------


@pytest.mark.parametrize("protocol", ["anthropic_messages", "gemini", "bedrock_converse"])
async def test_a_provider_this_engine_does_not_declare_is_refused_before_the_cli_starts(
    tmp_path: Path, protocol: ProviderProtocol
) -> None:
    """The descriptor declares ``openai_chat`` and nothing else, so a run routed to a provider
    speaking anything else is refused before the CLI starts and no step is spent — including
    protocols the gate itself can serve."""
    cli = FakeCli([Model(), Say("never")])
    spec = engine_a_spec(tmp_path)
    spec = spec.model_copy(
        update={
            "routes": (
                BoxRoute(
                    route="r-provider",
                    base_url=BROKER_BASE_URL,
                    provider_id=PROVIDER,
                    protocol=protocol,
                ),
            )
        }
    )
    outcome, sink = await _run(build_engine(cli), spec)
    assert outcome.outcome == "failed" and outcome.code == "engine.provider_unsupported"
    assert cli.invocations == [] and "run.llm_call.started" not in sink.types


async def test_a_run_with_no_workspace_is_refused_before_the_cli_starts(tmp_path: Path) -> None:
    cli = FakeCli([Model(), Say("never")])
    spec = engine_a_spec(tmp_path).model_copy(update={"workspace_path": None})
    outcome, _ = await _run(build_engine(cli), spec)
    assert outcome.outcome == "failed" and outcome.code == "engine.setting_unsupported"
    assert cli.invocations == []


# --- the gate's rules, on this engine -----------------------------------------------------------


async def test_a_call_asking_for_more_than_one_answer_reaches_no_provider(tmp_path: Path) -> None:
    """oaf-engines#21: a request asking for more than one answer (``n`` above 1) is refused by the
    step gate. It used to be one step and several answers, which is a budget that counts the wrong
    thing. The CLI is told, and the run ends rather than looping on a refusal."""
    seen: list[dict[str, Any]] = []
    cli = FakeCli([Model(answers=3), Say("never")])
    outcome, sink = await _run(build_engine(cli, seen=seen), engine_a_spec(tmp_path))
    assert outcome.outcome == "failed" and outcome.code == "engine.llm_error"
    assert "answers" in outcome.message
    assert seen == [], "a call asking for three answers was forwarded to the provider"
    assert cli.processes[0].model_answers == [400]
    steps, _ = read_markers([e.model_dump(mode="json") for e in sink.events])
    assert steps == 0, "a refused call took a step"


async def test_one_answer_is_forwarded_as_any_other_call(tmp_path: Path) -> None:
    """The control for the test above, through the whole engine: asking for exactly one answer is
    an ordinary call."""
    seen: list[dict[str, Any]] = []
    cli = FakeCli([Model(answers=1), Say("four")])
    outcome, _ = await _run(build_engine(cli, seen=seen), engine_a_spec(tmp_path))
    assert outcome.outcome == "finished" and len(seen) == 1
    assert seen[0]["body"]["n"] == 1


@pytest.mark.parametrize(
    ("kind", "path", "field"),
    [
        ("openai", "/responses", "max_output_tokens"),
        ("openrouter", "/chat/completions", "max_tokens"),
        (None, "/chat/completions", "max_tokens"),
    ],
)
async def test_the_routes_provider_kind_decides_the_api_and_cap_field_the_provider_gets(
    tmp_path: Path, kind: str | None, path: str, field: str
) -> None:
    """oaf-engines#74 and #87, through the whole engine: the route's ``provider_kind`` reaches the
    gate. A route to OpenAI itself gets its Responses API, the only one where its newer models
    take tools; OpenRouter, and a route from an engine spec that names no kind, keep the chat
    API."""
    seen: list[dict[str, Any]] = []
    spec = engine_a_spec(tmp_path)
    route = spec.routes[0].model_copy(update={"provider_kind": kind})
    spec = spec.model_copy(update={"routes": (route,)})
    cli = FakeCli([Model(), Say("four")])
    outcome, _ = await _run(build_engine(cli, seen=seen), spec)
    assert outcome.outcome == "finished" and len(seen) == 1
    assert seen[0]["url"].endswith(path)
    caps = {
        k
        for k in seen[0]["body"]
        if k in ("max_tokens", "max_completion_tokens", "max_output_tokens")
    }
    assert caps == {field}


async def test_no_model_call_past_max_steps_even_across_a_box_restart(tmp_path: Path) -> None:
    """The budget is the run's, not the box's: a box started again after a lost one reads the
    steps earlier boxes spent (``harness.record``) and the CLI's calls stop at the run's limit."""
    seen: list[dict[str, Any]] = []
    spec = engine_a_spec(tmp_path)
    spec = spec.model_copy(update={"limits": spec.limits.model_copy(update={"max_steps": 3})})
    first = FakeCli([Model(), Model(), Say("ok")])
    _, sink = await _run(build_engine(first, seen=seen), spec)
    steps, _ = read_markers([e.model_dump(mode="json") for e in sink.events])
    assert steps == 2

    async def recover(_: EngineRunSpec) -> RunRecord:
        return RunRecord(steps=steps)

    second = FakeCli([Model(), Model(), Say("too late")])
    outcome, _ = await _run(build_engine(second, seen=seen, recover=recover), spec)
    assert outcome == LimitReached(limit="max_steps")
    assert len(seen) == 3, "a model call was sent past max_steps"
    assert second.processes[0].model_answers == [200, 400]


async def test_a_call_naming_another_model_is_refused_and_ends_the_run(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []
    cli = FakeCli([Model(model="another-model"), Say("never")])
    outcome, _ = await _run(build_engine(cli, seen=seen), engine_a_spec(tmp_path))
    assert outcome.outcome == "failed" and outcome.code == "engine.llm_error"
    assert seen == [], "a call naming another model was forwarded to the provider"


async def test_the_brokers_max_spend_refusal_ends_the_run_at_its_limit(tmp_path: Path) -> None:
    cli = FakeCli([Model(spend_refused=True), Say("never")])
    outcome, _ = await _run(build_engine(cli), engine_a_spec(tmp_path))
    assert outcome == LimitReached(limit="max_spend")


# --- how a run ends -----------------------------------------------------------------------------


async def test_a_cli_that_exits_without_a_text_part_is_cli_exited(tmp_path: Path) -> None:
    """This CLI prints no closing line, so a run with no text at all ended without an answer."""
    outcome, sink = await _run(build_engine(FakeCli([Model(), Crash(3)])), engine_a_spec(tmp_path))
    assert outcome.code == "engine.cli_exited" and "exit 3" in outcome.message
    assert any("stderr" in e.payload.get("line", "") for e in sink.events)


async def test_text_and_then_a_crash_is_not_an_answer(tmp_path: Path) -> None:
    """The CLI says something before it works. Killed after that, it has answered nothing."""
    cli = FakeCli([Model(), Say("I will look at the files first"), Crash(137)])
    outcome, sink = await _run(build_engine(cli), engine_a_spec(tmp_path))
    assert outcome.outcome == "failed" and outcome.code == "engine.cli_exited"
    assert "exit 137" in outcome.message
    assert "run.output.produced" not in [e.type for e in sink.events]


async def test_a_workspace_with_opencode_configuration_is_refused_before_the_cli_starts(
    tmp_path: Path,
) -> None:
    (tmp_path / ".opencode" / "plugin").mkdir(parents=True)
    cli = FakeCli([Model(), Say("four")])
    outcome, _ = await _run(build_engine(cli), engine_a_spec(tmp_path))
    assert outcome.outcome == "failed" and outcome.code == "engine.setting_unsupported"
    assert str(tmp_path / ".opencode") in outcome.message
    assert cli.invocations == []


async def test_a_provider_error_is_llm_error(tmp_path: Path) -> None:
    outcome, _ = await _run(build_engine(FakeCli([Model(fails=True)])), engine_a_spec(tmp_path))
    assert outcome.code == "engine.llm_error" and "500" in outcome.message


async def test_an_error_after_the_last_text_is_what_the_run_ends_on(tmp_path: Path) -> None:
    """A text part followed by a failed call is not a finished run: the error line reports a
    result that did not finish, and it is the last one the base keeps."""
    cli = FakeCli([Model(), Say("I think it is four"), Model(fails=True)])
    outcome, _ = await _run(build_engine(cli), engine_a_spec(tmp_path))
    assert outcome.outcome == "failed" and outcome.code == "engine.llm_error"


async def test_a_structured_answer_gets_one_repair_turn_in_the_same_session(tmp_path: Path) -> None:
    """ADR 0001 rule 4: one repair turn, continuing the session the first start made."""
    schema = {"type": "object", "required": ["n"], "properties": {"n": {"type": "integer"}}}
    definition = frozen_agent(engine_id="engine_a.opencode", engine_version="0.1.0")
    definition = definition.model_copy(update={"output_schema": schema})
    cli = FakeCli([Model(), Say("four")], repair=[Model(), Say('{"n": 4}')])
    outcome, _ = await _run(build_engine(cli), engine_a_spec(tmp_path, definition=definition))
    assert outcome.outcome == "finished" and outcome.output == {"data": {"n": 4}}
    first, repair = cli.invocations
    assert "--continue" not in first.argv and "--continue" in repair.argv
    assert "not JSON" in repair.stdin


async def test_a_stop_ends_the_cli_and_the_run_as_stopped(tmp_path: Path) -> None:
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
    assert not {"run.engine.finished", "run.engine.failed"} & set(sink.types)


# --- the optional events the descriptor declares ------------------------------------------------


async def test_the_engine_supplies_the_llm_call_and_progress_events_it_declares(
    tmp_path: Path,
) -> None:
    """Two of the four declared events, driven through this CLI: ``run.llm_call.completed`` for a
    call whose whole answer passed through the gate (with the counts the gate read in the OpenAI
    protocol's own names), and ``run.progress.reported`` from the toolset's ``report_progress``.
    The other two are pinned tools, driven by the conformance harness
    (``tests/conformance/test_opencode_conformance.py``)."""
    platform = RecordingPlatform()
    cli = FakeCli([Model(), Tool("report_progress", {"message": "half way"}), Say("done")])
    outcome, sink = await _run(build_engine(cli, platform), engine_a_spec(tmp_path))
    assert outcome.outcome == "finished"
    [completed] = [e.payload for e in sink.events if e.type == "run.llm_call.completed"]
    assert completed["usage"]["input_tokens"] == 3 and completed["usage"]["output_tokens"] == 1
    [progress] = [e.payload for e in sink.events if e.type == "run.progress.reported"]
    assert progress["message"] == "half way"
    assert cli.processes[0].tool_answers == [{"text": "reported", "is_error": False}]


async def test_the_runs_usage_is_the_counts_the_cli_reported(tmp_path: Path) -> None:
    """Trace, not record (ADR 0001 rule 7): the engine reports what the CLI said, added over the
    run's steps, and the broker's record stays the usage of record."""
    tokens = {"input": 11, "output": 5, "reasoning": 0, "cache": {"read": 2, "write": 0}}
    cli = FakeCli([Model(tokens=tokens), Model(tokens=tokens), Say("done")])
    outcome, sink = await _run(build_engine(cli), engine_a_spec(tmp_path))
    assert outcome.outcome == "finished" and outcome.usage_known is True
    [finished] = [e.payload for e in sink.events if e.type == "run.engine.finished"]
    assert finished["usage"] == {"input_tokens": 22, "output_tokens": 10, "cached_tokens": 4}


async def test_the_run_log_says_what_the_cli_reported_and_not_what_it_did_not(
    tmp_path: Path,
) -> None:
    """The CLI's stream names neither the model nor the state of its tool servers, so the line the
    run view shows says so, rather than naming a model the CLI never confirmed."""
    cli = FakeCli([Model(), Say("done")])
    _, sink = await _run(build_engine(cli), engine_a_spec(tmp_path))
    [started] = [
        e.payload["line"]
        for e in sink.events
        if e.type == "run.log.appended" and "the coding agent started" in e.payload.get("line", "")
    ]
    assert started == "the coding agent started: model unreported, platform toolset unreported"
