# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Engine A with the real CLI and a real provider, on demand with a tenant test key (P3-6 step 4).

Collected only when ``OAF_LIVE_KEY`` is set (``conftest.py``); never in ordinary CI. Also needs the
CLI on ``PATH`` and ``OAF_LIVE_MODEL`` (the provider's model name to pin). Run on the runner host:

    OAF_LIVE_KEY=… OAF_LIVE_MODEL=… PATH=<dir with the image's CLI>:$PATH \\
        uv run pytest tests/engine_a/test_live.py -v -s

The key lives only in ``live_broker.py``, a separate process standing in for the platform's broker:
the engine gets the broker route and a broker token, and the CLI a per-box token only the
engine's gate accepts, as in a box. Mid-run (when the agent
saves its artifact) the test scans the CLI's and the tool server's environments, every file under
the CLI's HOME, its tool-server file and the workspace, and the CLI process's readable memory, for
the key in raw and base64 form; none may hold it. The run id and the artifact's SHA-256 are printed
for the pull request.

What this does not cover, and where it is covered: the full compose stack (orchestrator, runner,
the real broker and M18 download links) is P3-15's stack; this test runs the engine in-process.
"""

import asyncio
import base64
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from oaf_kernel.contracts.m07_engines import BoxRoute
from oaf_kernel.fakes.m07_engines import FakeInputSource

from oaf_engines.engine_a import ENGINE_ID, ENGINE_VERSION, EngineA
from oaf_engines.harness.record import RunRecord
from tests.engine_a.conftest import RecordingPlatform
from tests.fixtures import BROKER_TOKEN, PROVIDER, frozen_agent, run_spec
from tests.minimal.conftest import RecordingSink

KEY = os.environ.get("OAF_LIVE_KEY", "")
MODEL = os.environ.get("OAF_LIVE_MODEL", "")


def _patterns() -> list[bytes]:
    """The key raw, and base64-encoded at each of the three byte alignments (the edge characters,
    which depend on the bytes around it, left off)."""
    raw = KEY.encode()
    found = [raw]
    for shift in range(3):
        encoded = base64.b64encode(b"\0" * shift + raw)
        found.append(encoded[4 if shift else 0 : -4])
    return [p for p in found if len(p) >= 16]


def _scan_bytes(data: bytes) -> int:
    return sum(data.count(p) for p in _patterns())


def _scan_process(pid: int) -> tuple[int, int]:
    """Hits in a process's environment and readable memory, and the bytes of memory read."""
    hits = 0
    try:
        hits += _scan_bytes(Path(f"/proc/{pid}/environ").read_bytes())
    except OSError:
        pass
    scanned = 0
    try:
        maps = Path(f"/proc/{pid}/maps").read_text().splitlines()
        with open(f"/proc/{pid}/mem", "rb", 0) as mem:
            for line in maps:
                span, perms = line.split()[:2]
                if "r" not in perms or "[vvar]" in line or "[vsyscall]" in line:
                    continue
                start, end = (int(x, 16) for x in span.split("-"))
                try:
                    mem.seek(start)
                    chunk = mem.read(end - start)
                except (OSError, ValueError, OverflowError):
                    continue
                scanned += len(chunk)
                hits += _scan_bytes(chunk)
    except OSError:
        pass
    return hits, scanned


def _descendants(root: int) -> list[int]:
    out = subprocess.run(["ps", "-e", "-o", "pid=,ppid="], capture_output=True, text=True).stdout
    children: dict[int, list[int]] = {}
    for line in out.splitlines():
        pid, ppid = (int(x) for x in line.split())
        children.setdefault(ppid, []).append(pid)
    found, todo = [], [root]
    while todo:
        for child in children.get(todo.pop(), []):
            found.append(child)
            todo.append(child)
    return found


@pytest.fixture
def broker() -> Any:
    script = Path(__file__).with_name("live_broker.py")
    process = subprocess.Popen(
        [sys.executable, "-I", str(script), BROKER_TOKEN],
        stdout=subprocess.PIPE,
        text=True,
        env={
            **{k: v for k, v in os.environ.items() if k in ("PATH", "OAF_LIVE_UPSTREAM")},
            "OAF_LIVE_KEY": KEY,
        },
    )
    assert process.stdout is not None
    port = int(process.stdout.readline())
    yield f"http://127.0.0.1:{port}/c/live", process.pid
    process.terminate()
    process.wait(10)


class ScanningPlatform(RecordingPlatform):
    """Scans the box's processes when the agent saves: the CLI, the tool server and the shells
    they started. The broker process is left out: it stands for the broker's own container."""

    def __init__(self, workspace: Path, broker_pid: int) -> None:
        super().__init__()
        self.workspace = workspace
        self.broker_pid = broker_pid
        self.scan: dict[str, int] = {}

    async def create_file(self, name: str, content_type: str, size: int) -> str:
        """The scan runs when the agent saves its artifact, before the file is created."""
        self._scan()
        return await super().create_file(name, content_type, size)

    def _scan(self) -> None:
        me = os.getpid()
        processes = [pid for pid in _descendants(me) if pid != self.broker_pid]
        env_and_memory = [_scan_process(pid) for pid in processes]
        file_hits = 0
        for root in [self.workspace, *Path("/tmp").glob("oaf-engine-a-*")]:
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


async def _run(
    broker: tuple[str, int], tmp_path: Path, task: str
) -> tuple[Any, RecordingSink, ScanningPlatform]:
    assert MODEL, "set OAF_LIVE_MODEL to the provider's model name"
    workspace = tmp_path / "w"
    workspace.mkdir()
    (workspace / "README.md").write_text("hello\n")
    platform = ScanningPlatform(workspace, broker[1])

    async def no_record(spec: Any) -> RunRecord:
        return RunRecord()

    engine = EngineA(platform_factory=lambda spec: platform, recover_run=no_record)
    spec = run_spec(
        definition=frozen_agent(
            engine_id=ENGINE_ID,
            engine_version=ENGINE_VERSION,
            model_name=MODEL,
            prompt="You are a careful coding agent.",
            guidelines=None,
        ),
        task_input={"message": task},
        workspace_path=str(workspace),
        routes=(
            BoxRoute(
                route="live",
                base_url=broker[0],
                provider_id=PROVIDER,
                protocol="anthropic_messages",
            ),
        ),
    )
    sink = RecordingSink(spec)
    outcome = await asyncio.wait_for(
        engine.start(spec, sink, FakeInputSource(spec.fencing, ())), 600
    )
    return outcome, sink, platform


async def test_engine_a_runs_through_broker_route(broker: tuple[str, int], tmp_path: Path) -> None:
    outcome, sink, _ = await _run(broker, tmp_path, "Reply with the single word: ready")
    lines = [e.payload.get("line", "") for e in sink.events]
    assert outcome.outcome == "finished", (outcome, lines[-10:])
    # A step is one run.llm_call.started (harness/record.py); the oaf.step log line is no longer
    # written, so the old check could only fail on a run that worked.
    assert "run.llm_call.started" in sink.types, sink.types
    assert "ready" in outcome.output["answer"].lower()


async def test_engine_a_edits_file_and_saves_artifact(
    broker: tuple[str, int], tmp_path: Path
) -> None:
    """Exit line 4: the run succeeds with one artifact ``README.md`` holding "hola" and not
    "hello", and the key is in no file, environment or readable memory of the box's processes."""
    task = "replace hello with hola in README.md and save it as an artifact"
    outcome, sink, platform = await _run(broker, tmp_path, task)
    lines = [e.payload.get("line", "") for e in sink.events]
    assert outcome.outcome == "finished", (outcome, lines[-10:])
    [(name, _ctype, data)] = platform.saved
    assert name == "README.md" and b"hola" in data and b"hello" not in data
    assert outcome.files == ("fil_planted_1",)
    assert platform.scan, "the mid-run scan never ran"
    assert platform.scan["processes"] >= 2 and platform.scan["memory_bytes"] > 0
    assert platform.scan["process_hits"] == 0 and platform.scan["file_hits"] == 0, platform.scan
    print(
        "run",
        sink.events and "run_0190c0de00007000800000000000001b",
        "artifact sha256",
        hashlib.sha256(data).hexdigest(),
        "scan",
        platform.scan,
    )
