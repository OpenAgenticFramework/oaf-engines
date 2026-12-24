# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The meta assistant's workflow tools on the minimal engine (phase 4 Task 8b, oaf-engines#5).

Ruling (oaf-engines#5, option A): the tools live in oaf-box's signed ``oaf/assistant`` package; this
repository wires them into the minimal engine and holds the three sample descriptions and the exit
test. Everything here runs the production path: the package is signed with a throwaway root and
mounted, oaf-box's own ``assistant_tool_runner`` verifies it and checks the installed code against
the signed wheel, and the tools call the public API under the run's token through the box's real
``BoxClient``. Behind that API is the kernel's ``FakeWorkflows`` with the real expression library
(``tests/assistant_tools/platform.py``).

**The assistant's workflow exit test** (``test_the_assistant_builds_each_sample_workflow``): for
each description in ``descriptions/``, the engine runs the assistant against the recorded model in
``recordings/`` and builds the workflow through the tools; then every expression in the built graph
was checked by the assistant through ``workflows.check_expression`` and M08 found no problem, the
graph has no problem, and the tests written in the description pass on it
(``tests/assistant_tools/interpreter.py``). The recordings are model turns as a fixture; the run
against a live model before the tester session is not part of CI.
"""

import json
import re
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from oaf_box.assistant_tools.executor import PACKAGE_NAME, assistant_tool_runner
from oaf_box.builtin import build
from oaf_box.library.prepare import TRUST_FILE
from oaf_kernel.contracts.m06_agents import AgentLimits, PinnedAgentTool
from oaf_kernel.contracts.m07_engines import EngineRunSpec, Finished, MemoryBinding
from oaf_kernel.contracts.m09_orchestrator import ToolPin
from oaf_kernel.contracts.m15_assistant import PHASE_4_TOOLS
from oaf_kernel.packages import parse_manifest
from oaf_kernel.providers import ChatRequest, ChatResponse, Message, TextPart, ToolCallPart
from oaf_kernel.testformat import RunOutput, TestCase, evaluate
from oaf_kernel.workflows.graph import validate
from oaf_kernel.workflows.node_kinds import CATALOGUE_V1, expression_settings
from oaf_kernel.workflows.recipes import search_recipes

from oaf_engines.harness.services import BoxServices
from oaf_engines.minimal import MinimalEngine
from oaf_engines.minimal.tools import wire_name
from tests.assistant_tools.interpreter import run_graph
from tests.assistant_tools.platform import CONVERSATION, AssistantPlatform
from tests.fixtures import RUN_TOKEN, frozen_agent, pinned, run_spec
from tests.minimal.conftest import NoInputs, ProceedingLedger, ProviderFactory, RecordingSink

HERE = Path(__file__).resolve().parent
SAMPLES = ("webhook_triage", "daily_digest", "form_intake")
IDENTITY = "sha256:" + "a" * 64
_TESTS = re.compile(r"## Tests\s+```json\n(.*?)\n```", re.DOTALL)


def _manifest_tools() -> list[str]:
    return [
        t.name
        for t in parse_manifest(json.dumps(build.manifest(spec=build.ASSISTANT)).encode()).tools
    ]


#: The version the box ships ``oaf/assistant`` at, and each tool's schema version in it. Both
#: move when the package's content or a tool's descriptor changes (oaf-box#106,
#: OpenAgenticFramework#607), and the verifier refuses a pin naming any other, so they are read
#: from the manifest.
PACKAGE_VERSION = build.manifest(spec=build.ASSISTANT)["version"]
SCHEMA = {
    t.name: t.schema_version
    for t in parse_manifest(json.dumps(build.manifest(spec=build.ASSISTANT)).encode()).tools
}


def assistant_pins(*tool_ids: str, identity: str = IDENTITY) -> tuple[PinnedAgentTool, ...]:
    """The assistant definition's tools as M9 hands them over: pins of the ``oaf/assistant``
    package, approval off (M15: the configuration tools are its purpose)."""
    return tuple(
        PinnedAgentTool(
            pin=ToolPin(
                package=PACKAGE_NAME,
                package_version=PACKAGE_VERSION,
                tool_id=tool_id,
                schema_version=SCHEMA.get(tool_id, 1),
                identity_digest=identity,
            ),
            approval_off=True,
        )
        for tool_id in (tool_ids or _manifest_tools())
    )


def assistant_spec(
    *, tools: tuple[PinnedAgentTool, ...] | None = None, message: str, identity: str = IDENTITY
) -> EngineRunSpec:
    definition = frozen_agent(
        engine_version="0.3.0",
        prompt="You build workflows for people through your tools.",
        tools=assistant_pins(identity=identity) if tools is None else tools,
        limits=AgentLimits(max_steps=60, max_run_time_s=600),
    )
    spec = run_spec(definition=definition, task_input={"message": message})
    return spec.model_copy(
        update={
            "memory_binding": MemoryBinding(
                kind="assistant_conversation", conversation_id=CONVERSATION
            )
        }
    )


class RecordedModel:
    """Replays a recording's model turns. ``$WORKFLOW`` in a turn's arguments is the id the
    workflow got when the run created it, read from the tool results the request carries, as a
    model reads it. Each turn's tools must be among those the request offered."""

    def __init__(self, turns: list[dict[str, Any]]) -> None:
        self.turns = list(turns)
        self.requests: list[ChatRequest] = []

    async def chat(self, req: ChatRequest) -> ChatResponse:
        self.requests.append(req)
        if not self.turns:
            raise AssertionError("the recording has no turn left")
        turn = self.turns.pop(0)
        if "text" in turn:
            return ChatResponse(
                answered_model=req.model,
                message=Message(role="assistant", parts=[TextPart(text=turn["text"])]),
                stop_reason="end",
                input_tokens=10,
                output_tokens=5,
            )
        offered = {t.name for t in req.tools or ()}
        workflow = _created_workflow(req.messages)
        parts = []
        for i, wanted in enumerate(turn["tool_calls"]):
            assert wanted["name"] in offered, wanted["name"]
            arguments = json.loads(json.dumps(wanted["arguments"]).replace("$WORKFLOW", workflow))
            parts.append(
                ToolCallPart(
                    id=f"c{len(self.requests)}_{i}", name=wanted["name"], arguments=arguments
                )
            )
        return ChatResponse(
            answered_model=req.model,
            message=Message(role="assistant", parts=parts),
            stop_reason="tool_call",
            input_tokens=10,
            output_tokens=5,
        )


def _created_workflow(messages: list[Message]) -> str:
    for message in messages:
        for part in message.parts:
            content = getattr(part, "content", None)
            if not isinstance(content, str):
                continue
            body = json.loads(content)
            workflow = body.get("workflow") if isinstance(body, dict) else None
            if isinstance(workflow, dict) and isinstance(workflow.get("id"), str):
                return str(workflow["id"])
    return "$WORKFLOW"


class Assistant:
    """One assistant run's box: the platform, a signed mount, the engine and what it reported."""

    def __init__(self, tmp_path: Path, model: Any) -> None:
        self.platform = AssistantPlatform()
        self.model = model
        root = Ed25519PrivateKey.generate()
        # As the runner lays out an assistant run's box: the pinned copy's mount under the
        # packages directory, and the installation's trust root under the trust directory.
        self.packages = tmp_path / "packages"
        self.identity, _ = build.write_mount(self.packages, root, spec=build.ASSISTANT)
        raw = root.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        self.trust = tmp_path / "trust"
        self.trust.mkdir()
        self.trust_root(build.root_fingerprint(raw))
        self.ledger = ProceedingLedger()
        self.engine = MinimalEngine(
            descriptor=MinimalEngine.default_descriptor(),
            provider_factory=ProviderFactory(providers=[model]),
            protocol_for=lambda spec: "openai_chat",
            tool_runner_factory=self._no_builtins,
            ledger_factory=lambda spec: self.ledger,
            services_factory=lambda spec: BoxServices(self.platform.client()),
            assistant_runner_factory=self._runner,
        )

    def trust_root(self, fingerprint: str) -> None:
        trust = build.platform_trust(fingerprint)
        (self.trust / TRUST_FILE).write_text(trust.model_dump_json(), encoding="utf-8")

    def spec(self, **kw: Any) -> EngineRunSpec:
        """``assistant_spec`` pinned to this box's mounted copy."""
        if "tools" in kw and kw["tools"] is None:
            del kw["tools"]
        return assistant_spec(identity=self.identity, **kw)

    def pins(self, *tool_ids: str) -> tuple[PinnedAgentTool, ...]:
        return assistant_pins(*tool_ids, identity=self.identity)

    @staticmethod
    def _no_builtins(spec: EngineRunSpec) -> Any:
        raise AssertionError("an assistant run builds no built-in runner")

    def _runner(self, spec: EngineRunSpec, emit: Any) -> tuple[Any, Any]:
        assert spec.memory_binding.conversation_id == CONVERSATION
        runner = assistant_tool_runner(
            self.platform.client(),
            conversation_id=CONVERSATION,
            mode="build_workflow",
            pins=[t.pin for t in spec.definition.tools],
            env={},
            emit=emit,
            packages_dir=self.packages,
            trust_dir=self.trust,
        )
        return runner, runner.descriptors

    async def run(self, spec: EngineRunSpec) -> tuple[Any, RecordingSink]:
        sink = RecordingSink(spec)
        outcome = await self.engine.start(spec, sink, NoInputs(spec))
        return outcome, sink


def _recording(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((HERE / "recordings" / f"{name}.json").read_text())
    return data


def _description(name: str) -> tuple[str, list[TestCase]]:
    text = (HERE / "descriptions" / f"{name}.md").read_text()
    found = _TESTS.search(text)
    assert found, f"{name}.md has no tests"
    cases = [TestCase.model_validate(c) for c in json.loads(found.group(1))]
    return text[: found.start()].strip(), cases


#: The recipe each recording's first search finds first (OpenAgenticFramework#743).
FIRST_RECIPE = {
    "daily_digest": "run-on-a-schedule",
    "form_intake": "answer-a-webhook",
    "webhook_triage": "answer-a-webhook",
}

# ---------------------------------------------------------------- the exit test


@pytest.mark.parametrize("name", SAMPLES)
async def test_the_assistant_builds_each_sample_workflow(tmp_path: Path, name: str) -> None:
    recording = _recording(name)
    description, cases = _description(name)
    assert cases, name
    box = Assistant(tmp_path, RecordedModel(recording["turns"]))
    outcome, sink = await box.run(box.spec(message=description))
    assert isinstance(outcome, Finished), sink.types
    assert box.model.turns == []  # the whole recording was used

    # It searched the recipes first (OpenAgenticFramework#743), and the answer reached the model:
    # the second request carries the kernel's best recipe for the recorded words.
    assert box.platform.operations[0] == "listRecipes"
    [first] = recording["turns"][0]["tool_calls"]
    best = search_recipes(first["arguments"]["q"]).items[0].slug
    assert best == FIRST_RECIPE[name]
    assert best in json.dumps([m.model_dump(mode="json") for m in box.model.requests[1].messages])

    # It built exactly one workflow, through the tools, and every change was recorded.
    [workflow_id] = box.platform.workflow_ids()
    graph = box.platform.graph(workflow_id)
    assert graph.nodes and graph.edges
    updates = box.platform.operations.count("updateWorkflowDraft")
    assert len(box.platform.changes) == updates + 1  # every edit, and the create
    assert box.ledger.intents  # the writes went through M09's ledger

    # Every expression in the graph checks: the assistant checked each through M08, which found
    # no problem, and the graph as M08 validates it has none.
    expressions = {
        text
        for node in graph.nodes
        for _, text in expression_settings(CATALOGUE_V1.get(node.kind.slug, 1), node)
    }
    assert expressions, name
    clean = {
        body["expression"] for body, answer in box.platform.checked if answer["problems"] == []
    }
    assert expressions <= clean, expressions - clean
    m08 = box.platform.workflows
    assert validate(graph, m08.catalogue, library=m08.library) == []

    # Each test written for it passes on what it built.
    for case in cases:
        output = run_graph(graph, case.input, box.platform.library)
        result = await evaluate(case, RunOutput(data=output))
        assert result.passed, (name, case.input, output, result.details)

    # The live log: one line per public call, from the executor, never a second pair from the
    # engine, and the memory went to the conversation.
    completed = [e.payload for e in sink.events if e.type == "run.tool_call.completed"]
    assert len(completed) == len(box.platform.operations) - len(box.platform.changes)
    assert {p["tool_id"] for p in completed} <= set(build.ASSISTANT.entry_points) | {
        "workflows.get",
        "workflows.check_expression.check",
    }
    assert box.platform.turns and box.platform.turns[0]["message"]["role"] == "user"
    assert RUN_TOKEN not in json.dumps([e.payload for e in sink.events])


@pytest.mark.parametrize("name", SAMPLES)
async def test_checking_against_the_models_own_shape_leaves_the_run_trusted(
    tmp_path: Path, name: str
) -> None:
    """OpenAgenticFramework#508: each recording checks its expressions against a ``scope_shape``
    the model wrote and reads no run or sample, so the run is never marked untrusted and the
    workflow draft tools stay exempt. Before oaf-box#63 every one of these checks marked it."""
    recording = _recording(name)
    description, _ = _description(name)
    box = Assistant(tmp_path, RecordedModel(recording["turns"]))
    outcome, sink = await box.run(box.spec(message=description))
    assert isinstance(outcome, Finished), sink.types
    checks = [
        e.payload
        for e in sink.events
        if e.type == "run.tool_call.started"
        and e.payload["tool_id"] == "workflows.check_expression.check"
    ]
    assert checks, name
    assert all(set(p["input"]["body"]) <= {"expression", "scope_shape"} for p in checks), (
        "a recording names a source; this test is about the shape-only case"
    )
    assert [e for e in sink.events if e.type == "run.input.marked_untrusted"] == []
    assert all(p["untrusted"] is False for p in checks)


async def test_a_preview_hint_beside_the_shape_still_leaves_the_run_trusted(tmp_path: Path) -> None:
    """What the live model did on exit line 3: ``scope`` (a preview-only hint) beside its own
    ``scope_shape``. No source is named, nothing is previewed, so the run stays trusted
    (oaf-box#64). Before it, this call marked the run at its first check."""
    recording = _recording("daily_digest")
    turns = json.loads(
        json.dumps(recording["turns"]).replace(
            '"scope_shape": ', '"scope": "item", "scope_shape": '
        )
    )
    assert json.dumps(turns).count('"scope": "item"'), "the recording has no shape-only check"
    description, _ = _description("daily_digest")
    box = Assistant(tmp_path, RecordedModel(turns))
    outcome, sink = await box.run(box.spec(message=description))
    assert isinstance(outcome, Finished), sink.types
    assert [e for e in sink.events if e.type == "run.input.marked_untrusted"] == []
    assert "previewExpression" not in box.platform.operations


async def test_a_wrong_expression_is_caught_by_the_check_and_fails_the_exit_test(
    tmp_path: Path,
) -> None:
    """Negative control: a recording whose expression names a field the item does not have is
    reported by M08's check, so the exit test's "every expression checks" cannot pass for it."""
    recording = _recording("daily_digest")
    turns = json.loads(
        json.dumps(recording["turns"]).replace("item.score >= 5", "item.rating >= 5")
    )
    box = Assistant(tmp_path, RecordedModel(turns))
    description, _ = _description("daily_digest")
    outcome, _ = await box.run(box.spec(message=description))
    assert isinstance(outcome, Finished)
    problems = [
        a["problems"] for b, a in box.platform.checked if b["expression"] == "item.rating >= 5"
    ]
    assert problems and problems[0][0]["code"] == "expression.field_missing"


# ---------------------------------------------------------------- the engine wiring


def test_every_phase_4_tool_is_offered_by_its_wire_name() -> None:
    names = set(_manifest_tools())
    assert PHASE_4_TOOLS <= names
    wires = {wire_name(t) for t in names}
    assert len(wires) == len(names)  # one-to-one


async def test_an_assistant_run_offers_only_the_pinned_assistant_tools(tmp_path: Path) -> None:
    model = RecordedModel([{"text": "Nothing to build."}])
    box = Assistant(tmp_path, model)
    spec = box.spec(
        tools=box.pins("workflows.create", "workflows.get", "node_kinds.list"),
        message="Hello",
    )
    outcome, _ = await box.run(spec)
    assert isinstance(outcome, Finished)
    offered = {t.name for t in model.requests[0].tools or ()}
    assert offered == {"workflows_create", "workflows_get", "node_kinds_list"}


@pytest.mark.parametrize(
    "foreign",
    [
        pinned("files.read"),
        # Same tool id and version as an assistant tool, but not the assistant's package: never
        # run by the assistant's executor under the run token.
        pinned("workflows.get"),
    ],
    ids=["builtin", "same-id-other-package"],
)
async def test_an_assistant_run_refuses_a_tool_outside_its_package(
    tmp_path: Path, foreign: tuple[PinnedAgentTool, ...]
) -> None:
    model = RecordedModel([])
    box = Assistant(tmp_path, model)
    spec = box.spec(tools=(*box.pins("workflows.create"), *foreign), message="x")
    outcome, sink = await box.run(spec)
    assert sink.payload_of("run.engine.failed")["code"] == "engine.setting_unsupported"
    assert model.requests == [] and box.platform.operations == []


async def test_an_assistant_run_with_an_unverified_package_never_starts(tmp_path: Path) -> None:
    model = RecordedModel([])
    box = Assistant(tmp_path, model)
    box.trust_root(
        build.root_fingerprint(
            Ed25519PrivateKey.generate().public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        )
    )
    outcome, sink = await box.run(box.spec(message="x"))
    failed = sink.payload_of("run.engine.failed")
    assert failed["code"] == "engine.setting_unsupported"
    assert "refused at box start" in failed["message"]
    assert model.requests == [] and box.platform.operations == []


@pytest.mark.parametrize("pinned", ["none", "another_copy"])
async def test_an_assistant_run_without_its_pinned_copy_never_starts(
    tmp_path: Path, pinned: str
) -> None:
    """M15 section 3 (oaf-orchestrator#6): a spec with no ``oaf/assistant`` pin is refused before
    any model call, and so is one pinning a copy that is not the one mounted. No pin, no tools
    from anywhere."""
    model = RecordedModel([])
    box = Assistant(tmp_path, model)
    tools = () if pinned == "none" else assistant_pins(identity="sha256:" + "b" * 64)
    outcome, sink = await box.run(assistant_spec(tools=tools, message="x"))
    failed = sink.payload_of("run.engine.failed")
    assert failed["code"] == "engine.setting_unsupported"
    if pinned == "none":
        # Refused by the engine itself, before any runner is built: the library's own refusal
        # of an empty pin list is a second wall, not the one this run relies on.
        assert failed["message"] == "an assistant run's spec pins no oaf/assistant package"
    else:
        assert "refused at box start" in failed["message"]
    assert model.requests == [] and box.platform.operations == []


async def test_each_api_call_is_one_line_and_the_engine_adds_none(tmp_path: Path) -> None:
    """``workflows.add_node`` makes two public calls (the re-read and the write), so it is two
    line pairs, both named for their steps; the engine reports no pair of its own for the call."""
    turns = [
        {"tool_calls": [{"name": "workflows_create", "arguments": {"name": "One"}}]},
        {
            "tool_calls": [
                {
                    "name": "workflows_add_node",
                    "arguments": {
                        "workflow_id": "$WORKFLOW",
                        "node_id": "start",
                        "kind": {"slug": "trigger.manual", "version": 1},
                        "mode": "all_items",
                        "settings": {},
                    },
                }
            ]
        },
        {"text": "Done."},
    ]
    box = Assistant(tmp_path, RecordedModel(turns))
    outcome, sink = await box.run(box.spec(message="Build one"))
    assert isinstance(outcome, Finished)
    started = [e.payload["tool_id"] for e in sink.events if e.type == "run.tool_call.started"]
    completed = [e.payload["tool_id"] for e in sink.events if e.type == "run.tool_call.completed"]
    assert completed == ["workflows.create", "workflows.get", "workflows.add_node"]
    assert started == completed
    assert box.platform.operations == [
        "createWorkflow",
        "recordAssistantChange",
        "getWorkflow",
        "updateWorkflowDraft",
        "recordAssistantChange",
    ]
