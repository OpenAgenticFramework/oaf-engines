# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The minimal engine's tool loop (S17; M07 *The minimal engine in slice 2*), against fakes.

The model is ADR 0001's scripted ``FakeLLMProvider``; the tools are M05's ``FakeToolRunner`` over
the in-box library's own four descriptors (``oaf_box.tools.BUILTIN_TOOLS``), so the schemas the
engine offers are the shipped ones. The checkout is not made here (``checkout`` is a no-op): the
real clone through the broker is ``tests/minimal/test_repository_run.py``.

Every token and id here is planted.
"""

import json
from typing import Any

from oaf_kernel.contracts.m05_tools import ToolCall, ToolDescriptor, ToolResult
from oaf_kernel.contracts.m06_agents import AgentLimits
from oaf_kernel.contracts.m07_engines import TERMINAL_EVENTS, Checkout, EngineRunSpec
from oaf_kernel.fakes.m05_tools import RAISING_TOOL, FakeToolRunner
from oaf_kernel.providers import ChatResponse, Message, ToolCallPart
from oaf_kernel.providers.fake import FakeLLMProvider

from oaf_engines.minimal import MinimalEngine
from oaf_engines.minimal.engine import DEFAULT_MAX_STEPS
from oaf_engines.minimal.tools import BUILTIN_TOOLS, wire_name
from tests.fixtures import BROKER_TOKEN, RUN_TOKEN, SLICE_TOOL_IDS, frozen_agent, pinned, run_spec
from tests.minimal.conftest import (
    NoInputs,
    ProceedingLedger,
    ProviderFactory,
    RecordingSink,
    answer,
)

RAISING = ToolDescriptor(
    tool_id=RAISING_TOOL,
    name="Raises inside",
    schema_version=1,
    input_schema={"type": "object"},
    output_schema={"type": "object"},
    effect="read",
    source="builtin",
)
BRANCH = "oaf/run-0000001b"
HEAD = "c0ffee" + "0" * 34


def calls(*pairs: tuple[str, dict[str, Any]], model: str = "fixture-engine-chat") -> ChatResponse:
    """One model turn asking for these tool calls, by wire name."""
    return ChatResponse(
        answered_model=model,
        message=Message(
            role="assistant",
            parts=[
                ToolCallPart(id=f"call_{i}_{name}", name=name, arguments=args)
                for i, (name, args) in enumerate(pairs)
            ],
        ),
        stop_reason="tool_call",
        input_tokens=10,
        output_tokens=2,
    )


def spec_with(*tool_ids: str, max_steps: int | None = 12, checkout: bool = True) -> EngineRunSpec:
    return run_spec(
        definition=frozen_agent(
            engine_version="0.2.0",
            tools=pinned(*tool_ids),
            limits=AgentLimits(max_steps=max_steps, max_run_time_s=600),
        ),
        workspace_path="/w" if checkout else None,
        checkout=(
            Checkout(
                path="/w/repo",
                remote="http://broker.test/c/x.github_git/acme/demo.git",
                ref="main",
                branch=BRANCH,
            )
            if checkout
            else None
        ),
    )


class Engine:
    """A ``MinimalEngine`` wired to a scripted model and a ``FakeToolRunner``."""

    def __init__(
        self,
        *script: Any,
        runner: Any = None,
        descriptors: tuple[ToolDescriptor, ...] = BUILTIN_TOOLS,
    ) -> None:
        self.provider = FakeLLMProvider(script)
        self.runner = runner if runner is not None else FakeToolRunner(BUILTIN_TOOLS)
        self.checkouts: list[EngineRunSpec] = []
        self.runners_built = 0
        self.ledger = ProceedingLedger()

        async def checkout(spec: EngineRunSpec) -> None:
            self.checkouts.append(spec)

        async def head(spec: EngineRunSpec) -> str | None:
            return HEAD

        def build(spec: EngineRunSpec) -> Any:
            self.runners_built += 1
            return self.runner

        self.engine = MinimalEngine(
            descriptor=MinimalEngine.default_descriptor(),
            provider_factory=ProviderFactory(providers=[self.provider]),  # type: ignore[list-item]
            protocol_for=lambda spec: "openai_chat",
            tool_runner_factory=build,
            tool_descriptors=descriptors,
            checkout=checkout,
            head_sha_of=head,
            ledger_factory=lambda spec: self.ledger,
        )

    async def run(self, spec: EngineRunSpec) -> tuple[Any, RecordingSink]:
        sink = RecordingSink(spec)
        outcome = await self.engine.start(spec, sink, NoInputs(spec))
        return outcome, sink

    def requests(self) -> list[Any]:
        return [r.chat for r in self.provider.requests]


def _tool_results(request: Any) -> list[Any]:
    return [p for m in request.messages if m.role == "tool" for p in m.parts]


# --- the loop ---------------------------------------------------------------------------------


async def test_tool_loop_calls_tools_feeds_results_back_and_finishes() -> None:
    """LLM -> tool calls -> results back as tool parts -> LLM, until a text answer."""
    e = Engine(
        calls(("files_list", {})),
        calls(("files_read", {"path": "README.md"})),
        answer("README says demo."),
    )
    e.runner.script_result("files.list", {"paths": ["README.md"], "truncated": False})
    e.runner.script_result("files.read", {"content": "# demo\n"})
    outcome, sink = await e.run(spec_with(*SLICE_TOOL_IDS))

    assert outcome.outcome == "finished"
    assert outcome.output == {"answer": "README says demo."}
    assert [(c.tool_id, c.input) for c in e.runner.calls] == [
        ("files.list", {}),
        ("files.read", {"path": "README.md"}),
    ]
    first, second, third = e.requests()
    # Every turn offers the pinned tools, under their wire names and the library's own schemas.
    for request in (first, second, third):
        assert [t.name for t in request.tools] == [wire_name(t) for t in SLICE_TOOL_IDS]
        by_name = {d.tool_id: d for d in BUILTIN_TOOLS}
        for spec in request.tools:
            tool_id = spec.name.replace("_", ".", 1)
            assert spec.parameters == by_name[tool_id].input_schema
    assert _tool_results(first) == []
    # The second turn carries the first call's result, the third both, in order.
    assert [json.loads(p.content) for p in _tool_results(second)] == [
        {"paths": ["README.md"], "truncated": False}
    ]
    results = _tool_results(third)
    assert [p.tool_call_id for p in results] == ["call_0_files_list", "call_0_files_read"]
    assert json.loads(results[1].content) == {"content": "# demo\n"}
    assert not any(p.is_error for p in results)
    assert sink.types[0] == "run.engine.started"
    assert sink.types[-2:] == ["run.output.produced", "run.engine.finished"]
    assert sink.types.count("run.tool_call.completed") == 2
    assert e.engine.ledger_calls == []  # S10-5: write/act calls do not reach the ledger


async def test_each_tool_call_is_reported_as_tool_call_completed() -> None:
    e = Engine(
        calls(("files_write", {"path": "HELLO.md", "content": "hello\n"}), ("files_read", {})),
        answer("done"),
    )
    e.runner.script_result("files.write", {"path": "HELLO.md", "bytes": 6})
    _, sink = await e.run(spec_with(*SLICE_TOOL_IDS))
    completed = [ev.payload for ev in sink.events if ev.type == "run.tool_call.completed"]
    assert completed == [
        {
            "tool_id": "files.write",
            "schema_version": 1,
            "input": {"path": "HELLO.md", "content": "hello\n"},
            "untrusted": False,
            "output": {"path": "HELLO.md", "bytes": 6},
        },
        {
            # ``files.read`` without its required ``path``: the runner refuses it, and the refusal
            # is reported and goes back to the agent like any other result.
            "tool_id": "files.read",
            "schema_version": 1,
            "input": {},
            "untrusted": True,
            "error": {"code": "tool.input_invalid", "message": ""},
        },
    ]


async def test_tool_call_events_are_sent_only_when_the_descriptor_declares_them() -> None:
    e = Engine(calls(("files_list", {})), answer("done"))
    e.runner.script_result("files.list", {"paths": [], "truncated": False})
    e.engine.descriptor = MinimalEngine.default_descriptor(optional_events=frozenset())
    _, sink = await e.run(spec_with(*SLICE_TOOL_IDS))
    assert "run.tool_call.completed" not in sink.types
    # Required events do not depend on the descriptor: the untrusted marking still goes out.
    assert sink.types.count("run.input.marked_untrusted") == 1


async def test_failed_tool_call_returns_to_agent_and_run_continues() -> None:
    """Rule 3: a tool that raises inside, a runner that raises out of ``execute`` and a call
    naming no offered tool all come back to the agent as error results, and the run goes on to
    finish. The raised text never reaches the model or an event."""

    class Exploding:
        def __init__(self) -> None:
            self.calls: list[ToolCall] = []

        async def execute(self, call: ToolCall) -> ToolResult:
            self.calls.append(call)
            raise RuntimeError("exploded with /w/home/secret-path")

    # 1. A tool that raises inside the runner.
    e = Engine(
        calls((wire_name(RAISING_TOOL), {})),
        answer("the tool failed, so I stopped there"),
        descriptors=(*BUILTIN_TOOLS, RAISING),
    )
    spec = spec_with(*SLICE_TOOL_IDS)
    spec = spec.model_copy(
        update={
            "definition": spec.definition.model_copy(
                update={"tools": pinned(*SLICE_TOOL_IDS, RAISING_TOOL)}
            )
        }
    )
    outcome, sink = await e.run(spec)
    assert outcome.outcome == "finished"
    (result,) = _tool_results(e.requests()[1])
    assert result.is_error
    assert json.loads(result.content)["error"]["code"] == "platform.internal"
    assert (
        FakeToolRunner.raised_text
        not in json.dumps([ev.model_dump(mode="json") for ev in sink.events]) + result.content
    )

    # 2. A runner whose ``execute`` itself raises: the engine turns it into an error result.
    exploding = Exploding()
    e = Engine(calls(("files_read", {"path": "a"})), answer("could not read it"), runner=exploding)
    outcome, sink = await e.run(spec_with(*SLICE_TOOL_IDS))
    assert outcome.outcome == "finished"
    (result,) = _tool_results(e.requests()[1])
    assert result.is_error
    assert json.loads(result.content)["error"]["code"] == "platform.internal"
    assert "secret-path" not in result.content
    completed = sink.payload_of("run.tool_call.completed")
    assert completed["error"]["code"] == "platform.internal"
    # A read tool's results are untrusted even when the call failed (S10-2).
    assert completed["untrusted"] is True

    # 3. A name the run did not offer.
    e = Engine(calls(("shell_run", {"cmd": "id"})), answer("no such tool"))
    outcome, sink = await e.run(spec_with(*SLICE_TOOL_IDS))
    assert outcome.outcome == "finished"
    (result,) = _tool_results(e.requests()[1])
    assert result.is_error and json.loads(result.content)["error"]["code"] == "tool.not_found"
    assert e.runner.calls == []
    # Still a row of the run's history: every call the model made is reported.
    assert sink.payload_of("run.tool_call.completed") == {
        "tool_id": "shell_run",
        "schema_version": None,
        "input": {"cmd": "id"},
        "untrusted": False,
        "error": {"code": "tool.not_found", "message": "no tool named shell_run is offered"},
    }


async def test_max_steps_ends_run_with_limit_reached() -> None:
    """``max_steps`` model calls and not one more: the run ends ``limit_reached(max_steps)`` with
    ``run.limit.reached`` and no terminal engine event (M09 owns that transition)."""
    e = Engine(*[calls(("files_list", {})) for _ in range(5)])
    e.runner.script_result("files.list", {"paths": [], "truncated": False})
    outcome, sink = await e.run(spec_with(*SLICE_TOOL_IDS, max_steps=3))
    assert outcome.outcome == "limit_reached"
    assert outcome.limit == "max_steps"  # type: ignore[union-attr]
    assert len(e.requests()) == 3
    assert sink.types[-1] == "run.limit.reached"
    assert sink.payload_of("run.limit.reached") == {"limit": "max_steps"}
    assert not set(sink.types) & TERMINAL_EVENTS
    assert sink.types.count("run.llm_call.completed") == 3


async def test_max_steps_defaults_to_twenty_when_unset() -> None:
    assert DEFAULT_MAX_STEPS == 20
    e = Engine(*[calls(("files_list", {})) for _ in range(DEFAULT_MAX_STEPS)])
    e.runner.script_result("files.list", {"paths": [], "truncated": False})
    outcome, _ = await e.run(spec_with(*SLICE_TOOL_IDS, max_steps=None))
    assert outcome.outcome == "limit_reached"
    assert len(e.requests()) == DEFAULT_MAX_STEPS  # a 21st call would exhaust the script


async def test_a_run_that_answers_within_the_limit_is_not_limited() -> None:
    e = Engine(calls(("files_list", {})), answer("done"))
    e.runner.script_result("files.list", {"paths": [], "truncated": False})
    outcome, sink = await e.run(spec_with(*SLICE_TOOL_IDS, max_steps=2))
    assert outcome.outcome == "finished"
    assert "run.limit.reached" not in sink.types


async def test_untrusted_marked_once_on_first_repository_read() -> None:
    """Rule 7: the first ``files.list`` or ``files.read`` result emits
    ``run.input.marked_untrusted`` exactly once; a run that only calls ``files.write`` emits
    none."""
    e = Engine(
        calls(("files_write", {"path": "a.txt", "content": "x"})),
        calls(("files_list", {})),
        calls(("files_read", {"path": "README.md"}), ("files_list", {})),
        answer("done"),
    )
    e.runner.script_result("files.write", {"path": "a.txt", "bytes": 1})
    e.runner.script_result("files.list", {"paths": ["README.md"], "truncated": False})
    e.runner.script_result("files.read", {"content": "# demo\n"})
    _, sink = await e.run(spec_with(*SLICE_TOOL_IDS))
    assert sink.types.count("run.input.marked_untrusted") == 1
    marked = sink.types.index("run.input.marked_untrusted")
    completed = [i for i, t in enumerate(sink.types) if t == "run.tool_call.completed"]
    # After the files.list result (the second call), not after the write.
    assert completed[0] < completed[1] < marked < completed[2]
    payload = sink.payload_of("run.input.marked_untrusted")
    assert payload["source"] == "tool_result"
    assert payload["ref"].startswith("files.list:")

    writes_only = Engine(
        calls(("files_write", {"path": "a.txt", "content": "x"})),
        calls(("files_write", {"path": "b.txt", "content": "y"})),
        answer("done"),
    )
    writes_only.runner.script_result("files.write", {"path": "a.txt", "bytes": 1})
    _, sink = await writes_only.run(spec_with(*SLICE_TOOL_IDS))
    assert sink.types.count("run.tool_call.completed") == 2
    assert "run.input.marked_untrusted" not in sink.types


async def test_the_pull_request_lands_in_the_output() -> None:
    e = Engine(
        calls(("git_open_pull_request", {"title": "Add HELLO.md"})),
        answer("Opened https://github.test/acme/demo/pull/7"),
    )
    e.runner.script_result(
        "git.open_pull_request",
        {"number": 7, "url": "https://github.test/acme/demo/pull/7", "created": True},
    )
    outcome, sink = await e.run(spec_with(*SLICE_TOOL_IDS))
    pull = {
        "number": 7,
        "url": "https://github.test/acme/demo/pull/7",
        "branch": BRANCH,
        "head_sha": HEAD,
    }
    produced = sink.payload_of("run.output.produced")
    assert produced["data"] == {"pull_request": pull}
    assert produced["answer"] == "Opened https://github.test/acme/demo/pull/7"
    assert outcome.output["data"] == {"pull_request": pull}  # type: ignore[union-attr]
    # git.open_pull_request's results come from the GitHub routes: untrusted (S10-2).
    assert sink.payload_of("run.tool_call.completed")["untrusted"] is True


async def test_a_failed_pull_request_puts_nothing_in_the_output() -> None:
    e = Engine(
        calls(("git_open_pull_request", {"title": "Add HELLO.md"})),
        answer("could not open it"),
    )
    e.runner.script_result("git.open_pull_request", error="git.nothing_to_commit")
    _, sink = await e.run(spec_with(*SLICE_TOOL_IDS))
    assert "data" not in sink.payload_of("run.output.produced")


# --- refusals before the first model call ------------------------------------------------------


async def test_a_pinned_tool_this_image_lacks_is_refused_before_any_model_call() -> None:
    e = Engine(answer("never asked"))
    outcome, sink = await e.run(spec_with("files.list", "shell.run"))
    assert outcome.outcome == "failed"
    assert outcome.code == "engine.setting_unsupported"  # type: ignore[union-attr]
    assert "shell.run" in outcome.message  # type: ignore[union-attr]
    assert e.requests() == []
    assert e.checkouts == []


async def test_a_checkout_failure_is_git_checkout_failed_and_no_turn_is_taken() -> None:
    from oaf_engines.harness.checkout import CheckoutFailed

    e = Engine(answer("never asked"))

    async def failing(spec: EngineRunSpec) -> None:
        raise CheckoutFailed("the clone failed: the broker answered HTTP 401")

    e.engine._checkout = failing
    outcome, sink = await e.run(spec_with(*SLICE_TOOL_IDS))
    assert outcome.outcome == "failed"
    assert outcome.code == "git.checkout_failed"  # type: ignore[union-attr]
    assert sink.types == ["run.engine.started", "run.engine.failed"]
    assert e.requests() == []
    assert e.runners_built == 0


async def test_a_run_without_tools_offers_none_and_takes_no_checkout_step() -> None:
    e = Engine(answer("4"))
    outcome, _ = await e.run(spec_with(checkout=False))
    assert outcome.outcome == "finished"
    assert e.requests()[0].tools == []
    assert e.checkouts == [] and e.runners_built == 0


async def test_tools_pinned_without_a_checkout_are_refused_by_the_box_runner() -> None:
    """The default runner (oaf-box's) needs the checkout: S10-6 refuses this at publish, and a box
    that was handed it anyway says so rather than pointing the tools at a missing directory."""
    engine = MinimalEngine(
        descriptor=MinimalEngine.default_descriptor(),
        provider_factory=ProviderFactory(providers=[FakeLLMProvider([answer("x")])]),  # type: ignore[list-item]
        protocol_for=lambda spec: "openai_chat",
    )
    spec = spec_with(*SLICE_TOOL_IDS, checkout=False)
    sink = RecordingSink(spec)
    outcome = await engine.start(spec, sink, NoInputs(spec))
    assert outcome.outcome == "failed"
    assert outcome.code == "engine.setting_unsupported"  # type: ignore[union-attr]


# --- secrets --------------------------------------------------------------------------------


async def test_no_secret_value_in_events_or_logs() -> None:
    """A tool result echoing both tokens is masked in its event, in the result fed back to the
    model, and in the answer and the outcome."""
    e = Engine(
        calls(("files_read", {"path": "leak.txt"})),
        answer(f"the file said {BROKER_TOKEN}"),
    )
    e.runner.script_result("files.read", {"content": f"token={BROKER_TOKEN} run={RUN_TOKEN}"})
    spec = spec_with(*SLICE_TOOL_IDS)
    outcome, sink = await e.run(spec)
    sent_to_model = json.dumps([r.model_dump(mode="json") for r in e.requests()])
    written = "\n".join(
        [
            json.dumps([ev.model_dump(mode="json") for ev in sink.events], default=str),
            json.dumps(outcome.model_dump(mode="json"), default=str),
            *e.engine.logged,
            sent_to_model,
        ]
    )
    for secret in (BROKER_TOKEN, RUN_TOKEN):
        assert secret not in written
    # The control: the text around the tokens came through, so masking ran on a real stimulus.
    assert "token=" in sink.payload_of("run.tool_call.completed")["output"]["content"]
    assert "token=" in sent_to_model


async def test_no_secret_in_a_tool_error_message_or_the_unknown_tool_path() -> None:
    """The other two ways a tool result reaches events and the model: a failed call's error
    message, and the arguments of a call naming no offered tool. Both carry both tokens here.

    The provider key and the GitHub token are not planted in this file: the box never holds them,
    so no engine-side filter could know them. ``test_no_provider_key_or_github_token_in_events_or_
    logs`` plants both end to end, with upstreams that echo them back through the broker."""
    from oaf_kernel.contracts.m05_tools import ToolError

    class Failing:
        async def execute(self, call: ToolCall) -> ToolResult:
            return ToolResult(
                error=ToolError(
                    code="github.forbidden", message=f"401 for {BROKER_TOKEN} as {RUN_TOKEN}"
                ),
                untrusted=True,
            )

    e = Engine(
        calls(("git_open_pull_request", {"title": "t"})),
        calls(("shell_run", {"cmd": f"echo {BROKER_TOKEN}"})),
        answer("done"),
        runner=Failing(),
    )
    outcome, sink = await e.run(spec_with(*SLICE_TOOL_IDS))
    written = "\n".join(
        [
            json.dumps([ev.model_dump(mode="json") for ev in sink.events], default=str),
            json.dumps(outcome.model_dump(mode="json"), default=str),
            # Everything the engine itself put into a request. The model's own assistant turns are
            # replayed to it verbatim (ADR 0001 rule 2) and are left out: what a model says can
            # only hold what it was sent, which is what this checks.
            *(
                m.model_dump_json()
                for r in e.requests()
                for m in r.messages
                if m.role != "assistant"
            ),
        ]
    )
    for secret in (BROKER_TOKEN, RUN_TOKEN):
        assert secret not in written
    errors = [ev.payload for ev in sink.events if ev.type == "run.tool_call.completed"]
    assert errors[0]["error"]["message"].startswith("401 for ")  # the control: it came through
    assert errors[1]["input"]["cmd"].startswith("echo ")


def test_wire_names_are_one_to_one_for_the_slice_tools() -> None:
    names = [wire_name(t) for t in SLICE_TOOL_IDS]
    assert names == ["files_list", "files_read", "files_write", "git_open_pull_request"]
    assert len(set(names)) == len(names)


async def test_script_exhaustion_is_not_how_the_limit_test_passes() -> None:
    """Negative control for the limit test: with the limit removed (a large ``max_steps``), the
    same script runs out — so the limit test's three calls are the engine's bound, not the end of
    the script."""
    e = Engine(*[calls(("files_list", {})) for _ in range(5)])
    e.runner.script_result("files.list", {"paths": [], "truncated": False})
    outcome, _ = await e.run(spec_with(*SLICE_TOOL_IDS, max_steps=50))
    # The sixth call found the script empty; the engine reports a provider failure for it.
    assert outcome.outcome == "failed"
    assert len(e.requests()) == 6
