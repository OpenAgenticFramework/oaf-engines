# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A publish request the platform saved and then answered 503 is never made twice
(OpenAgenticFramework#629).

**The defect.** The assistant's executor returned the unknown outcome as an ordinary error result,
the engine recorded it ``failed`` and the call settled. The same request proposed again got a fresh
item, a fresh key and M9's ``proceed``: a second pending action. The one thing against it was the
error's message asking the model to check first, which nothing enforces.

Every layer but the platform is the real one: ``MinimalEngine``, oaf-box's ``BoxToolRunner`` and
``AssistantToolExecutor`` with the manifest's own descriptor, the box's ``BoxClient``. The relay is
a fake that **saves** ``createPendingAction`` and then answers 503; M9 is the kernel's
``FakeOrchestrator``. The effects are counted where they land: the pending actions the relay saved.
"""

import asyncio
import json
from typing import Any

import httpx
import pytest
from oaf_box.agent.client import BoxClient, new_http_client
from oaf_box.agent.tokens import BoxTokens
from oaf_box.assistant_tools.executor import INSTALLED, AssistantToolExecutor, manifest_descriptors
from oaf_box.library import BoxToolRunner
from oaf_kernel.contracts.m05_tools import ToolDescriptor, ToolRunner
from oaf_kernel.contracts.m06_agents import PinnedAgentTool
from oaf_kernel.contracts.m07_engines import EngineRunSpec, SnapshotRef
from oaf_kernel.contracts.m09_orchestrator import PendingAction, ToolPin
from oaf_kernel.fakes.m07_engines import FakeBox
from oaf_kernel.fakes.m09_orchestrator import ToolUseSetting
from oaf_kernel.ids import new_id
from oaf_kernel.packages.manifest import MANIFEST_FILE
from oaf_kernel.providers import LLMProvider
from oaf_kernel.providers.fake import FakeLLMProvider
from pydantic import SecretStr

from oaf_engines.minimal import MinimalEngine
from tests.conformance.test_minimal_conformance import MinimalEngineHarness
from tests.fixtures import API_BASE_URL, RUN_TOKEN
from tests.minimal.conftest import ProviderFactory, answer
from tests.minimal.planted import calls

TOOL = "agents.request_publish"
AGENT = "agt_0190c0de00007000800000000000009a"
CONVERSATION = "asc_0190c0de0000700080000000000000aa"
IDENTITY = "sha256:" + "0" * 64


def _descriptor() -> ToolDescriptor:
    manifest = (INSTALLED / MANIFEST_FILE).read_bytes()
    [found] = [d for d in manifest_descriptors(manifest, IDENTITY) if d.tool_id == TOOL]
    return found


class Relay:
    """The platform: it saves every ``createPendingAction`` and answers the first one 503."""

    def __init__(self, refuse: bool = False) -> None:
        self.saved: list[dict[str, Any]] = []
        self.creates = 0
        #: Control: answer 422 and save nothing, a write known not to have happened.
        self.refuse = refuse

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == f"/v1/agents/{AGENT}":
            return httpx.Response(200, json={"id": AGENT, "name": "Helper", "revision": 1})
        if request.method == "GET" and request.url.path == "/v1/runs":
            # oaf/assistant 0.9.0 reads the draft's latest test run before a publish card
            # (OpenAgenticFramework#750). This agent has none, which a workflow conversation allows.
            assert request.url.params.get("agent_id") == AGENT
            return httpx.Response(200, json={"items": [], "next_cursor": None})
        assert (request.method, request.url.path) == ("POST", "/v1/pending-actions"), request.url
        self.creates += 1
        if self.refuse and self.creates == 1:
            return self._error(422, "request.validation")
        action = {**json.loads(request.content), "id": new_id("pact"), "status": "open"}
        self.saved.append(action)
        if len(self.saved) == 1 and not self.refuse:
            return self._error(503, "platform.unavailable")
        return httpx.Response(201, json=action)

    @staticmethod
    def _error(status: int, code: str) -> httpx.Response:
        return httpx.Response(status, json={"error": {"code": code, "message": "no"}})

    def client(self, spec: EngineRunSpec) -> BoxClient:
        tokens = BoxTokens(
            run_id=spec.run_id,
            fencing=spec.fencing,
            run_token=SecretStr(RUN_TOKEN),
            api_url=API_BASE_URL,
            broker_url=None,
            broker_token=None,
            provider_base_url=None,
        )
        return BoxClient(tokens, new_http_client(httpx.MockTransport(self.handle)))


class Lab:
    """One run of the assistant's publish tool, over any number of boxes."""

    def __init__(self, relay: Relay) -> None:
        self.relay = relay
        self.harness = MinimalEngineHarness()
        self.descriptor = _descriptor()
        self.pin = ToolPin(
            package=self.descriptor.package,
            package_version=self.descriptor.package_version,
            tool_id=TOOL,
            schema_version=self.descriptor.schema_version,
            identity_digest=self.descriptor.identity_digest,
        )
        # As the assistant's pin has it: no approval to call it, and no reconcile operation.
        assert self.descriptor.reconcile_operation is None
        self.harness.orchestrator.add_tool(self.pin, ToolUseSetting(approval_off=True))
        built = self.harness.spec(max_steps=10)
        definition = built.definition.model_copy(
            update={"tools": (PinnedAgentTool(pin=self.pin, approval_off=True),)}
        )
        self.spec = built.model_copy(update={"definition": definition})

    def engine(self, model: LLMProvider) -> MinimalEngine:
        async def prepare(runner: ToolRunner, pins: Any) -> list[ToolDescriptor]:
            return [self.descriptor]

        def runner(spec: EngineRunSpec) -> Any:
            executor = AssistantToolExecutor(
                self.relay.client(spec),
                conversation_id=CONVERSATION,
                # The one conversation that may publish an agent with no test run yet.
                mode="build_workflow",
                descriptors=[self.descriptor],
            )
            return BoxToolRunner(assistant=executor)

        return MinimalEngine(
            provider_factory=ProviderFactory(providers=[model]),
            protocol_for=lambda spec: "openai_chat",
            tool_runner_factory=runner,
            tool_descriptors=(),
            prepare_packages=prepare,
            ledger_factory=lambda spec: self.harness.boxes[spec.run_id],
            recover_run=self.harness._recover,
        )

    def next_box(self) -> None:
        """A new claim of the same run: another box, its own credential and fencing."""
        ctx = self.harness.orchestrator.reclaim(self.spec.run_id)
        self.harness.boxes[self.spec.run_id] = FakeBox(self.harness.orchestrator, ctx)
        fencing = self.harness.orchestrator.current_fencing(self.spec.run_id)
        self.spec = self.spec.model_copy(update={"fencing": fencing})

    async def asked(self, running: "asyncio.Task[Any]") -> PendingAction:
        for _ in range(5000):
            for action in await self.harness.pending_actions(self.spec):
                if action.kind == "unknown_outcome" and action.status == "open":
                    return action
            assert not running.done(), f"the engine never put the outcome to a person: {running}"
            await asyncio.sleep(0.001)
        raise AssertionError("M09 never held an open unknown_outcome")


def _publish(n: int) -> Any:
    return calls(TOOL, {"agent_id": AGENT}, n)


async def test_a_publish_saved_then_answered_503_ends_with_exactly_one_pending_action() -> None:
    """The ticket's test. The model proposes the same publish in the next turn, and again in a
    later box of the run; a person declined to send it again. One pending action was saved, one
    ledger entry holds it as ``outcome_unknown``, and no ``failed`` row was ever written."""
    relay = Relay()
    lab = Lab(relay)
    model = FakeLLMProvider([_publish(1), _publish(2), answer("I could not tell; please check.")])
    engine = lab.engine(model)
    sink = lab.harness.sink_for(lab.spec)
    running = asyncio.create_task(
        engine.start(lab.spec, sink, lab.harness.inputs_for(lab.spec))  # type: ignore[arg-type]
    )
    try:
        action = await lab.asked(running)
        assert len(relay.saved) == 1 and relay.creates == 1
        await lab.harness.answer(lab.spec, action.id, "reject")
        outcome = await asyncio.wait_for(running, 10)
    finally:
        running.cancel()

    assert outcome.outcome == "finished"
    assert len(engine.returned_to_agent) == 2, "the second proposal never reached the ledger"
    assert [r.error.code for r in engine.returned_to_agent if r.error is not None] == [
        "pending_action.not_approved"
    ] * 2
    assert len(relay.saved) == 1, "the same publish was requested twice"
    [entry] = await lab.harness.operations(lab.spec)
    assert entry.state == "outcome_unknown"
    assert [c.outcome.state for c in engine.completions] == ["outcome_unknown"]
    assert {(i.step_id, i.item_index) for i in engine.ledger_calls} == {
        (entry.step_id, entry.item_index)
    }

    # A later box, its model proposing the same publish: the same entry, still declined.
    lab.next_box()
    later = lab.engine(FakeLLMProvider([_publish(3), answer("Still not sent again.")]))
    outcome = await later.resume(
        lab.spec,
        SnapshotRef(snapshot_id=new_id("snap")),
        lab.harness.sink_for(lab.spec),  # type: ignore[arg-type]
        lab.harness.inputs_for(lab.spec),
    )
    assert outcome.outcome == "finished"
    assert later.ledger_calls, "the later box never asked M9"
    assert {(i.step_id, i.item_index) for i in later.ledger_calls} == {
        (entry.step_id, entry.item_index)
    }
    assert len(relay.saved) == 1
    [held] = await lab.harness.operations(lab.spec)
    assert (held.key, held.state) == (entry.key, "outcome_unknown")


async def test_a_publish_a_person_approves_is_sent_again_once_by_the_next_box() -> None:
    """The way out: a person answers "send it again", and the next claim makes the one call that
    allows, under the same key. It is a person who saw the question that makes the second request,
    never the model."""
    relay = Relay()
    lab = Lab(relay)
    engine = lab.engine(FakeLLMProvider([_publish(1), answer("not reached")]))
    running = asyncio.create_task(
        engine.start(
            lab.spec,
            lab.harness.sink_for(lab.spec),  # type: ignore[arg-type]
            lab.harness.inputs_for(lab.spec),
        )
    )
    action = await lab.asked(running)
    # The wait stops the box, as it does for an engine that can resume.
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    await lab.harness.answer(lab.spec, action.id, "approve")

    lab.next_box()
    later = lab.engine(FakeLLMProvider([_publish(2), answer("Waiting for the publish card.")]))
    outcome = await later.resume(
        lab.spec,
        SnapshotRef(snapshot_id=new_id("snap")),
        lab.harness.sink_for(lab.spec),  # type: ignore[arg-type]
        lab.harness.inputs_for(lab.spec),
    )
    assert outcome.outcome == "finished"
    assert relay.creates == 2
    [entry] = await lab.harness.operations(lab.spec)
    assert entry.state == "succeeded"
    assert [c.outcome.state for c in later.completions] == ["succeeded"]


async def test_a_publish_refused_outright_is_failed_and_may_be_asked_again() -> None:
    """The control: a 4xx is a known outcome. It settles ``failed`` and frees its content, so the
    same request made again is a new operation that goes out."""
    relay = Relay(refuse=True)
    lab = Lab(relay)
    engine = lab.engine(FakeLLMProvider([_publish(1), _publish(2), answer("Asked.")]))
    outcome = await engine.start(
        lab.spec,
        lab.harness.sink_for(lab.spec),  # type: ignore[arg-type]
        lab.harness.inputs_for(lab.spec),
    )
    assert outcome.outcome == "finished"
    entries = await lab.harness.operations(lab.spec)
    assert [e.state for e in entries] == ["failed", "succeeded"]
    assert len({e.key for e in entries}) == 2
    assert (relay.creates, len(relay.saved)) == (2, 1)
