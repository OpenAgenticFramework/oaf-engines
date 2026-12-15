# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""What engine A's unit tests build a run from: a spec on an ``openai_chat`` route with a
workspace, a recording platform for the toolset, and the fake CLI.

The provider route behind the gate is ``tests.coding.provider``, not this module: it is about the
CLI-agnostic half rather than about this CLI, so it sits beside the half it belongs to
(oaf-engines#21).

``test_live.py`` and ``test_real_cli.py`` are collected only when what they need is there (a test
key, the CLI on ``PATH``), so the default run neither skips nor fails them.
"""

import asyncio
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from oaf_box.agent.errors import Unreachable
from oaf_kernel.contracts.m07_engines import BoxRoute, EngineRunSpec
from oaf_kernel.contracts.m09_orchestrator import PendingActionCreate

from oaf_engines.engine_a import ENGINE_ID, ENGINE_VERSION, EngineA
from oaf_engines.engine_a.cli import CLI_COMMAND
from oaf_engines.harness.record import RunRecord
from tests.coding.provider import mock_provider
from tests.engine_a.fake_cli import FakeCli
from tests.fixtures import BROKER_BASE_URL, PROVIDER, frozen_agent, run_spec

collect_ignore: list[str] = []
if not os.environ.get("OAF_LIVE_KEY"):
    collect_ignore.append("test_live.py")
if shutil.which(CLI_COMMAND) is None or not os.environ.get("OAF_REAL_CLI"):
    collect_ignore.append("test_real_cli.py")

__all__ = [
    "RecordingPlatform",
    "build_engine",
    "engine_a_spec",
    "no_record",
    "unknown_outcome",
]


class RecordingPlatform:
    """The toolset's platform: pending actions a test answers, and files kept in memory."""

    def __init__(self) -> None:
        self.asked: list[PendingActionCreate] = []
        self.saved: list[tuple[str, str, bytes]] = []
        self.answers: dict[str, asyncio.Future[dict[str, Any]]] = {}
        self.waits: list[str] = []
        self.fail_save: Exception | None = None
        self.fail_upload: Exception | None = None
        self.fail_ask: Exception | None = None
        #: Every ``createFile``, by name; ``saved`` holds the uploads that arrived.
        self.created: list[str] = []
        self._pending: dict[str, tuple[str, str]] = {}

    async def create_pending_action(self, req: PendingActionCreate) -> dict[str, Any]:
        if self.fail_ask is not None:
            raise self.fail_ask
        self.asked.append(req)
        action_id = f"pac_planted_{len(self.asked)}"
        self.answers[action_id] = asyncio.get_running_loop().create_future()
        return {"id": action_id, "status": "open"}

    async def wait_for_answer(self, action_id: str) -> dict[str, Any]:
        self.waits.append(action_id)
        if action_id not in self.answers:
            self.answers[action_id] = asyncio.get_running_loop().create_future()
        return await asyncio.wait_for(asyncio.shield(self.answers[action_id]), 5)

    def answer(self, action_id: str, values: dict[str, Any], status: str = "approved") -> None:
        self.answers[action_id].set_result({"status": status, "form_values": values})

    async def create_file(self, name: str, content_type: str, size: int) -> str:
        if self.fail_save is not None:
            raise self.fail_save
        self.created.append(name)
        file_id = f"fil_planted_{len(self.created)}"
        self._pending[file_id] = (name, content_type)
        return file_id

    async def upload_file(self, file_id: str, content_type: str, data: bytes) -> None:
        if self.fail_upload is not None:
            raise self.fail_upload
        name, created_type = self._pending.pop(file_id)
        self.saved.append((name, created_type, data))


def unknown_outcome() -> Unreachable:
    return Unreachable(0, "ReadTimeout", maybe_delivered=True)


def engine_a_spec(workspace: Path, **kw: Any) -> EngineRunSpec:
    """A run of this engine: a workspace, and a provider route on the one protocol it declares."""
    definition = kw.pop(
        "definition",
        frozen_agent(engine_id=ENGINE_ID, engine_version=ENGINE_VERSION, **kw.pop("agent", {})),
    )
    return run_spec(
        definition=definition,
        workspace_path=str(workspace),
        routes=(
            BoxRoute(
                route="r-provider",
                base_url=BROKER_BASE_URL,
                provider_id=PROVIDER,
                protocol="openai_chat",
            ),
        ),
        **kw,
    )


async def no_record(spec: EngineRunSpec) -> RunRecord:
    return RunRecord()


def build_engine(
    cli: FakeCli,
    platform: RecordingPlatform | None = None,
    *,
    seen: list[dict[str, Any]] | None = None,
    recover: Callable[[EngineRunSpec], Any] = no_record,
    **kw: Any,
) -> EngineA:
    return EngineA(
        launcher=cli,
        platform_factory=lambda spec: platform or RecordingPlatform(),
        gate_transport=mock_provider(seen),
        recover_run=recover,
        box_env=kw.pop("box_env", {"PATH": "/usr/bin:/bin"}),
        **kw,
    )
