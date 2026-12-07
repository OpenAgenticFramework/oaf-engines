# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""What every test here builds a run from: a planted frozen definition, spec and descriptor.

Every token, id and digest in this file is planted. None is a credential, none names an image that
exists, and the two tokens are long and distinctive so the masking filter has something to find
that is not ordinary prose.
"""

import json
from pathlib import Path
from typing import Any

from oaf_kernel.contracts.m06_agents import (
    AgentConfiguration,
    AgentEngineSettings,
    AgentLimits,
    ConversationTurn,
    FrozenAgent,
    ModelChoice,
    ModelSettings,
    PinnedAgentTool,
)
from oaf_kernel.contracts.m07_engines import BoxRoute, Checkout, EngineRunSpec, MemoryBinding
from oaf_kernel.contracts.m09_orchestrator import ToolPin
from oaf_kernel.providers import ModelCapabilities, ModelInfo
from pydantic import SecretStr

PROVIDER = "prv_0190c0de00007000800000000000000a"
OTHER_PROVIDER = "prv_0190c0de00007000800000000000000b"
RUN_ID = "run_0190c0de00007000800000000000001b"
BROKER_TOKEN = "brk-PLANTED-7a1c0d4e9b55"
RUN_TOKEN = "run-PLANTED-3f28c6e5aa71"
API_BASE_URL = "http://relay.test:8081"
BROKER_BASE_URL = "http://broker.test:8080/c/r-provider"
MODEL_NAME = "fixture-engine-chat"

MODEL = ModelInfo(
    provider_id=PROVIDER,
    model_name=MODEL_NAME,
    capabilities=ModelCapabilities(tools=True),
    context_window=128_000,
)


#: The slice's four built-in tools (S10-2), all at schema version 1.
SLICE_TOOL_IDS = ("files.list", "files.read", "files.write", "git.open_pull_request")


def pinned(*tool_ids: str, schema_version: int = 1) -> tuple[PinnedAgentTool, ...]:
    """Built-in pins as publish writes them: ``package=None`` (S10-2); the write/act tool with
    ``approval_off`` (S10-5)."""
    return tuple(
        PinnedAgentTool(
            pin=ToolPin(
                package=None,
                package_version=None,
                tool_id=tool_id,
                schema_version=schema_version,
                identity_digest=None,
            ),
            approval_off=tool_id == "git.open_pull_request",
        )
        for tool_id in tool_ids
    )


def frozen_agent(
    *,
    provider_id: str = PROVIDER,
    model_name: str = MODEL_NAME,
    engine_id: str = "minimal",
    engine_version: str = "0.1.0",
    prompt: str = "Answer the question in one sentence.",
    guidelines: str | None = "Be brief. Never guess.",
    engine_settings: AgentEngineSettings | None = None,
    limits: AgentLimits | None = None,
    tools: tuple[PinnedAgentTool, ...] = (),
) -> FrozenAgent:
    return FrozenAgent(
        configuration=AgentConfiguration(
            name="Helper",
            prompt=prompt,
            guidelines=guidelines,
        ),
        model=ModelSettings(
            model=ModelChoice(provider_id=provider_id, model_name=model_name),
            provider_ids=frozenset({provider_id}),
        ),
        engine_id=engine_id,
        engine_version=engine_version,
        engine_settings=engine_settings or AgentEngineSettings(),
        limits=limits or AgentLimits(max_steps=12, max_run_time_s=600),
        tools=tools,
    )


def run_spec(
    *,
    fencing: int = 1,
    definition: FrozenAgent | None = None,
    task_input: dict[str, Any] | None = None,
    routes: tuple[BoxRoute, ...] | None = None,
    broker_token: str = BROKER_TOKEN,
    run_token: str = RUN_TOKEN,
    run_id: str = RUN_ID,
    workspace_path: str | None = None,
    checkout: Checkout | None = None,
    conversation: tuple[ConversationTurn, ...] = (),
) -> EngineRunSpec:
    agent = definition or frozen_agent()
    return EngineRunSpec(
        definition=agent,
        run_id=run_id,
        fencing=fencing,
        task_input={"message": "What is 2+2?"} if task_input is None else task_input,
        memory_binding=MemoryBinding(),
        routes=(
            routes
            if routes is not None
            else (
                BoxRoute(
                    route="r-provider",
                    base_url=BROKER_BASE_URL,
                    provider_id=agent.model.model.provider_id,
                ),
            )
        ),
        broker_token=SecretStr(broker_token),
        api_base_url=API_BASE_URL,
        run_token=SecretStr(run_token),
        limits=agent.limits,
        workspace_path=workspace_path,
        checkout=checkout,
        conversation=conversation,
    )


def engine_spec_file(spec: EngineRunSpec) -> dict[str, Any]:
    """What M09 puts in ``BoxSpec.engine_spec``: every field but the three secrets (S0-1).

    Built by dumping the spec and dropping those three, so a field added to ``EngineRunSpec``
    appears here without this helper being edited — and the assertion that the result holds no
    token is made on the dump rather than on a list of keys somebody kept up to date.
    """
    dumped: dict[str, Any] = json.loads(spec.model_dump_json())
    for secret_field in ("run_token", "broker_token", "fencing"):
        dumped.pop(secret_field, None)
    return dumped


def write_box_files(run_dir: Path, spec: EngineRunSpec) -> None:
    """The three tmpfs files M10 writes into ``/run/oaf`` (S0-1, P2-G4)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "spec.json").write_text(json.dumps(engine_spec_file(spec)), "utf-8")
    (run_dir / "run_token").write_text(spec.run_token.get_secret_value(), "utf-8")
    (run_dir / "fencing").write_text(f"{spec.fencing}\n", "utf-8")
