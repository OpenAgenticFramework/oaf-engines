# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""What the opencode engine's unit tests build a run from: a spec on an ``openai_chat`` route with
a workspace, the recording platform the first engine's tests already use for the toolset, and the
fake CLI.

The platform and the mock provider route are **shared with ``tests/engine_a``** on purpose: they
are about the CLI-agnostic half, which both engines run, so a second copy of either would be a
second thing to keep in step with the base.

``test_real_cli.py`` is collected only when what it needs is there (the CLI on ``PATH``), so the
default run neither skips nor fails it.
"""

import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from oaf_kernel.contracts.m07_engines import BoxRoute, EngineRunSpec

from oaf_engines.harness.record import RunRecord
from oaf_engines.opencode import ENGINE_ID, ENGINE_VERSION, EngineOpencode
from oaf_engines.opencode.cli import CLI_COMMAND
from tests.engine_a.conftest import RecordingPlatform
from tests.engine_a.fake_cli import mock_provider
from tests.fixtures import BROKER_BASE_URL, PROVIDER, frozen_agent, run_spec
from tests.opencode.fake_cli import FakeCli

collect_ignore: list[str] = []
if shutil.which(CLI_COMMAND) is None or not os.environ.get("OAF_REAL_CLI"):
    collect_ignore.append("test_real_cli.py")

__all__ = ["RecordingPlatform", "build_engine", "no_record", "opencode_spec"]


def opencode_spec(workspace: Path, **kw: Any) -> EngineRunSpec:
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
) -> EngineOpencode:
    return EngineOpencode(
        launcher=cli,
        platform_factory=lambda spec: platform or RecordingPlatform(),
        gate_transport=mock_provider(seen),
        recover_run=recover,
        box_env=kw.pop("box_env", {"PATH": "/usr/bin:/bin"}),
        **kw,
    )
