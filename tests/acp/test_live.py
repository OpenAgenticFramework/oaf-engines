# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The ACP engine with the real tool its image carries and a real provider, on demand.

Collected only when ``OAF_LIVE_KEY`` and ``OAF_CODING_TOOL`` are set (``conftest.py``); never in
ordinary CI. ``scripts/coding_tool_live.sh <tool>`` runs it inside a locally built tool image. The
ACP twin of ``tests/engine_a/test_live.py``'s file-edit test: the key lives only in the broker
process, and mid-run (when the agent saves its artifact) the box's other processes, their
environments and readable memory, the run's scratch directory and the workspace are scanned for it.
"""

import asyncio
import hashlib
import os
from pathlib import Path
from typing import Any

from oaf_kernel.contracts.m07_engines import BoxRoute
from oaf_kernel.fakes.m07_engines import FakeInputSource

from oaf_engines.acp.engine import AcpEngine
from oaf_engines.acp.settings import installed_tool
from oaf_engines.harness.record import RunRecord
from tests.engine_a.conftest import RecordingPlatform
from tests.engine_a.test_live import _descendants, _scan_bytes, _scan_process, broker
from tests.fixtures import PROVIDER, frozen_agent, run_spec
from tests.minimal.conftest import RecordingSink

__all__ = ["broker"]

MODEL = os.environ.get("OAF_LIVE_MODEL", "")


class ScanningPlatform(RecordingPlatform):
    def __init__(self, workspace: Path, broker_pid: int, scratch: str) -> None:
        super().__init__()
        self.workspace = workspace
        self.broker_pid = broker_pid
        self.scratch = scratch
        self.scan: dict[str, int] = {}

    async def create_file(self, name: str, content_type: str, size: int) -> str:
        self._scan()
        return await super().create_file(name, content_type, size)

    def _scan(self) -> None:
        processes = [pid for pid in _descendants(os.getpid()) if pid != self.broker_pid]
        env_and_memory = [_scan_process(pid) for pid in processes]
        file_hits = 0
        for root in [self.workspace, *Path("/tmp").glob(f"{self.scratch}*")]:
            for path in root.rglob("*"):
                if path.is_file():
                    try:
                        file_hits += _scan_bytes(path.read_bytes())
                    except OSError:
                        pass
        self.scan = {
            "processes": len(processes),
            "process_hits": sum(h for h, _ in env_and_memory),
            "memory_bytes": sum(s for _, s in env_and_memory),
            "file_hits": file_hits,
        }


async def test_acp_tool_edits_file_and_saves_artifact(
    broker: tuple[str, int], tmp_path: Path
) -> None:
    assert MODEL, "set OAF_LIVE_MODEL to the provider's model name"
    tool = installed_tool()
    assert tool is not None
    workspace = tmp_path / "w"
    workspace.mkdir()
    (workspace / "README.md").write_text("hello\n")
    platform = ScanningPlatform(workspace, broker[1], f"oaf-{tool.name}-")

    async def no_record(spec: Any) -> RunRecord:
        return RunRecord()

    engine = AcpEngine(platform_factory=lambda spec: platform, recover_run=no_record)
    spec = run_spec(
        definition=frozen_agent(
            engine_id=tool.engine_id,
            engine_version=tool.version,
            model_name=MODEL,
            prompt="You are a careful coding agent.",
            guidelines=None,
        ),
        task_input={
            "message": "replace hello with hola in README.md, then save README.md as an "
            "artifact with the save_artifact tool"
        },
        workspace_path=str(workspace),
        routes=(
            BoxRoute(
                route="live", base_url=broker[0], provider_id=PROVIDER, protocol=tool.protocol
            ),
        ),
    )
    sink = RecordingSink(spec)
    outcome = await asyncio.wait_for(
        engine.start(spec, sink, FakeInputSource(spec.fencing, ())), 600
    )
    lines = [e.payload.get("line", "") for e in sink.events]
    for line in lines:
        print("log:", line)
    assert outcome.outcome == "finished", (outcome, lines[-15:])
    [(name, _ctype, data)] = platform.saved
    assert name == "README.md" and b"hola" in data and b"hello" not in data
    assert platform.scan, "the mid-run scan never ran"
    assert platform.scan["processes"] >= 2 and platform.scan["memory_bytes"] > 0
    assert platform.scan["process_hits"] == 0 and platform.scan["file_hits"] == 0, platform.scan
    print("tool", tool.name, tool.version, "artifact sha256", hashlib.sha256(data).hexdigest())
    print("scan", platform.scan)
