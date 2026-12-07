# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Planted package tools and an engine built around them, for the loop, limit and ledger tests.

The tools are extension tools of one planted package, run by M05's ``FakeToolRunner``; their
"preparation" answers their descriptors without a signed archive (the library's own verification is
oaf-box's to test, and ``test_box_runner.py`` drives the engine's side of it). Every id, digest and
token is planted.
"""

from collections.abc import Sequence
from typing import Any, Literal

from oaf_kernel.contracts.m05_tools import ToolDescriptor, ToolRunner
from oaf_kernel.contracts.m06_agents import AgentLimits, PinnedAgentTool
from oaf_kernel.contracts.m07_engines import EngineRunSpec
from oaf_kernel.contracts.m09_orchestrator import ToolPin
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.providers import ChatResponse, LLMProvider, Message, ToolCallPart

from oaf_engines.minimal import MinimalEngine
from oaf_engines.minimal.tools import wire_name
from tests.fixtures import frozen_agent, run_spec
from tests.minimal.conftest import ProceedingLedger, ProviderFactory

PACKAGE = "oaf.planted"
PACKAGE_VERSION = "1.0.0"
IDENTITY = "sha256:" + "b2" * 32


def descriptor(
    tool_id: str,
    effect: Literal["read", "write_act"] = "read",
    *,
    hosts: tuple[str, ...] = (),
    accepts_idempotency_key: bool = False,
) -> ToolDescriptor:
    return ToolDescriptor(
        tool_id=tool_id,
        name=tool_id,
        schema_version=1,
        input_schema={"type": "object"},
        output_schema={"type": "object"},
        effect=effect,
        hosts=hosts,
        accepts_idempotency_key=accepts_idempotency_key,
        source="extension",
        package=PACKAGE,
        package_version=PACKAGE_VERSION,
        identity_digest=IDENTITY,
    )


def pin(tool_id: str) -> ToolPin:
    return ToolPin(
        package=PACKAGE,
        package_version=PACKAGE_VERSION,
        tool_id=tool_id,
        schema_version=1,
        identity_digest=IDENTITY,
    )


def spec_for(
    descriptors: Sequence[ToolDescriptor],
    *,
    max_steps: int | None = 12,
    **agent: Any,
) -> EngineRunSpec:
    """A run whose agent pins every planted tool given."""
    definition = frozen_agent(
        tools=tuple(PinnedAgentTool(pin=pin(d.tool_id)) for d in descriptors),
        limits=AgentLimits(max_steps=max_steps, max_run_time_s=600),
        **agent,
    )
    return run_spec(definition=definition)


def calls(tool_id: str, arguments: dict[str, Any] | None = None, n: int = 1) -> ChatResponse:
    """The model asking for one tool call."""
    return ChatResponse(
        answered_model="fixture-engine-chat",
        message=Message(
            role="assistant",
            parts=[
                ToolCallPart(id=f"call_{n}", name=wire_name(tool_id), arguments=arguments or {})
            ],
        ),
        stop_reason="tool_call",
        input_tokens=9,
        output_tokens=3,
    )


def engine(
    providers: Sequence[LLMProvider],
    runner: FakeToolRunner,
    descriptors: Sequence[ToolDescriptor],
    *,
    protocols: Sequence[str] = ("openai_chat",),
    ledger: ProceedingLedger | None = None,
    optional_events: frozenset[str] | None = None,
    output_files: Any = None,
) -> tuple[MinimalEngine, ProviderFactory, ProceedingLedger]:
    """A ``MinimalEngine`` over the planted tools: one provider and one protocol per ``start``."""
    factory = ProviderFactory(providers=list(providers))
    ledger = ledger or ProceedingLedger()
    chosen = list(protocols)

    async def prepare(runner: ToolRunner, pins: Sequence[ToolPin]) -> Sequence[ToolDescriptor]:
        return tuple(descriptors)

    def protocol_for(spec: EngineRunSpec) -> Any:
        return chosen.pop(0) if len(chosen) > 1 else chosen[0]

    built = MinimalEngine(
        descriptor=MinimalEngine.default_descriptor(optional_events=optional_events),
        provider_factory=factory,
        protocol_for=protocol_for,
        tool_runner_factory=lambda spec: runner,
        tool_descriptors=(),
        prepare_packages=prepare,
        ledger_factory=lambda spec: ledger,
        **({} if output_files is None else {"output_files": lambda spec: output_files}),
    )
    return built, factory, ledger
