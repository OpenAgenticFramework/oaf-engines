# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""P3-6a, M07 open question 1, part two: which optional events can engine A supply?

**A dated record, kept as it was run.** This measured engine A on 2026-11-18, when engine A ran the
vendor CLI; its results are ``measurements/results/2026-11-18.txt``. Engine A ships **opencode**
since 14 Dec 2026 (oaf-engines#21), so the CLI, the arguments and the ``stream-json`` output this
file describes are the retired one's and running it now would measure a different CLI under this
heading. The answers it established still hold -- they are properties of a coding-CLI run rather
than of either CLI, which is what
``tests/conformance/test_engine_a_conformance.py`` re-measures through the shared half.

Run with the pinned CLI on ``PATH`` and no key. The whole engine runs (``EngineA``):
the real CLI with its real arguments, the real step gate, the real stdio tool server and toolset,
against a stub provider route that plays an agent which reports progress through the toolset,
edits a file with the CLI's shell tool, and answers. The CLI's ``stream-json`` lines are kept as
they came, so the measurement reads both what the CLI's structured output carries and what the
engine made of it.

Clauses (each prints PASS or FAIL):

* S1  every answered model call shows in the stream as one assistant message naming the model and
      carrying input and output token counts (so ``run.llm_call.completed`` can be supplied).
* S2  the counts the stream shows for a call are the provider's **final** ones (the output count of
      ``message_delta``), or not; the gate reads the final ones from the answer itself.
* S3  every tool call in the stream has its result, with the same id, the CLI's own tools included.
* S4  the CLI's own tool calls carry a name only: no platform tool id or schema version, which
      ``run.tool_call.*`` must carry, so those events can come only from calls through the toolset.
* S5  the stream has no progress line of its own; progress comes only from ``report_progress``.
* E1  with every optional event declared, the engine sends ``run.llm_call.started`` before every
      model call, one ``run.llm_call.completed`` after each answered call with the final counts,
      and ``run.progress.reported`` for the agent's report.
* E2  with no optional event declared, it sends none of them, and still sends
      ``run.llm_call.started`` (always allowed, and required of a resumable engine).

Usage: ``uv run python measurements/engine_a_events.py``. Exit status 0 only when every clause
passes.
"""

import asyncio
import json
import os
import shutil
import sys
import tempfile
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oaf_kernel.contracts.m07_engines import OPTIONAL_EVENTS  # noqa: E402
from oaf_kernel.fakes.m07_engines import FakeInputSource  # noqa: E402
from stub_provider import Clauses, StubProvider, text, tool_results, tool_use  # noqa: E402

from oaf_engines.engine_a import EngineA  # noqa: E402
from oaf_engines.engine_a.cli import (  # noqa: E402
    CLI_COMMAND,
    CLI_VERSION,
    CliInvocation,
    CliProcess,
    launch,
)
from oaf_engines.harness.record import RunRecord  # noqa: E402
from tests.engine_a.conftest import RecordingPlatform, engine_a_spec  # noqa: E402
from tests.fixtures import BROKER_TOKEN, MODEL_NAME, PROVIDER  # noqa: E402
from tests.minimal.conftest import RecordingSink  # noqa: E402

PROGRESS = "halfway there"


def agent(body: dict[str, Any]) -> dict[str, Any]:
    """Report progress through the toolset, edit the file with the shell, then answer."""
    tools = {t.get("name") for t in body.get("tools") or []}
    done = len(tool_results(body))
    if done == 0 and "mcp__oaf__report_progress" in tools:
        return tool_use("toolu_progress", "mcp__oaf__report_progress", {"message": PROGRESS})
    if done == 1 and "Bash" in tools:
        command = "sed -i 's/hello/hola/' README.md"
        return tool_use("toolu_shell", "Bash", {"command": command, "description": "edit"})
    return text("Done.")


class Teed:
    """A ``CliProcess`` that keeps every stdout line it hands the engine."""

    def __init__(self, process: CliProcess, kept: list[str]) -> None:
        self._process = process
        self._kept = kept

    async def lines(self) -> AsyncIterator[str]:
        async for line in self._process.lines():
            self._kept.append(line)
            yield line

    async def wait(self) -> int:
        return await self._process.wait()

    async def kill(self) -> None:
        await self._process.kill()

    @property
    def stderr_tail(self) -> str:
        return self._process.stderr_tail


async def run_engine(
    root: Path, optional: frozenset[str]
) -> tuple[Any, RecordingSink, StubProvider, list[str], EngineA]:
    workspace = root / "w"
    workspace.mkdir(parents=True)
    (workspace / "README.md").write_text("hello\n")
    stub = StubProvider(agent)
    kept: list[str] = []

    async def teeing(invocation: CliInvocation) -> CliProcess:
        return Teed(await launch(invocation), kept)

    async def nothing(spec: Any) -> RunRecord:
        return RunRecord()

    engine = EngineA(
        descriptor=EngineA.default_descriptor(optional_events=optional),
        launcher=teeing,
        platform_factory=lambda spec: RecordingPlatform(),
        gate_transport=httpx.MockTransport(stub),
        recover_run=nothing,
        box_env={"PATH": os.environ["PATH"]},
    )
    spec = engine_a_spec(workspace, task_input={"message": "report progress, then fix README.md"})
    sink = RecordingSink(spec)
    outcome = await asyncio.wait_for(
        engine.start(spec, sink, FakeInputSource(spec.fencing, ())), 300
    )
    return outcome, sink, stub, kept, engine


def _json_lines(lines: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for line in lines:
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            out.append(value)
    return out


async def measure(root: Path) -> int:
    clauses = Clauses(f"engine A optional events, CLI {CLI_VERSION}")
    outcome, sink, stub, raw, engine = await run_engine(root / "all", OPTIONAL_EVENTS)
    stream = _json_lines(raw)
    answered = [c for c in engine.llm_calls if c.ok]
    print(
        f"      run: {outcome.outcome}; model calls {len(engine.llm_calls)}, answered "
        f"{len(answered)}; stream lines {len(stream)}; line types "
        f"{sorted({str(s.get('type')) + '/' + str(s.get('subtype', '')) for s in stream})}"
    )

    assistant: dict[str, dict[str, Any]] = {}
    for line in stream:
        if line.get("type") == "assistant" and isinstance(line.get("message"), dict):
            message = line["message"]
            assistant.setdefault(str(message.get("id")), message)
    with_counts = [
        m
        for m in assistant.values()
        if m.get("model") == MODEL_NAME
        and isinstance((m.get("usage") or {}).get("input_tokens"), int)
        and isinstance((m.get("usage") or {}).get("output_tokens"), int)
    ]
    clauses.check(
        "S1 every answered model call is one assistant message with the model and token counts",
        outcome.outcome == "finished"
        and len(assistant) == len(answered) == len(stub.calls)
        and len(with_counts) == len(assistant),
        f"assistant messages {len(assistant)}, answered calls {len(answered)}, "
        f"with model and counts {len(with_counts)}",
    )
    # The stub sends output_tokens 1 in message_start and 10+n in message_delta (n = call number).
    final = [
        (m.get("usage") or {}).get("output_tokens") == 10 + int(str(m.get("id")).rsplit("_", 1)[-1])
        for m in assistant.values()
    ]
    clauses.check(
        "S2 the stream's counts for a call are the provider's final ones",
        bool(final) and all(final),
        f"final output count shown for {sum(final)} of {len(final)} calls "
        f"({[(m.get('usage') or {}).get('output_tokens') for m in assistant.values()]})",
    )
    uses: dict[str, str] = {}
    results: set[str] = set()
    for line in stream:
        content = (line.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "tool_use":
                uses[str(part.get("id"))] = str(part.get("name"))
            elif part.get("type") == "tool_result":
                results.add(str(part.get("tool_use_id")))
    clauses.check(
        "S3 every tool call in the stream has its result with the same id, own tools included",
        bool(uses) and set(uses) <= results and "Bash" in uses.values(),
        f"tool calls {uses}; results for {sorted(results)}",
    )
    own = [
        part
        for line in stream
        for part in ((line.get("message") or {}).get("content") or [])
        if isinstance(part, dict) and part.get("type") == "tool_use" and part.get("name") == "Bash"
    ]
    clauses.check(
        "S4 the CLI's own tool calls carry no platform tool id or schema version",
        bool(own) and all(not ({"tool_id", "schema_version"} & set(p)) for p in own),
        f"fields of a shell call: {sorted(own[0]) if own else 'none'}",
    )
    progress_lines = [s for s in stream if "progress" in str(s.get("type", ""))]
    clauses.check(
        "S5 the stream has no progress line of its own",
        not progress_lines,
        f"line types: {sorted({str(s.get('type')) for s in stream})}",
    )

    started = [e for e in sink.events if e.type == "run.llm_call.started"]
    completed = [e for e in sink.events if e.type == "run.llm_call.completed"]
    order_ok = all(
        sink.events.index(s) < sink.events.index(c)
        for s, c in zip(started, completed, strict=False)
    )
    counts_ok = all(
        isinstance(c.payload.get("usage"), dict)
        and c.payload["usage"].get("output_tokens") == 10 + n
        and c.payload.get("provider") == PROVIDER
        and c.payload.get("requested_model") == MODEL_NAME
        for n, c in enumerate(completed, start=1)
    )
    progress = [e.payload for e in sink.events if e.type == "run.progress.reported"]
    clauses.check(
        "E1 all declared: started before every call, completed after each answered call with "
        "the final counts, and the agent's progress report",
        len(started) == len(engine.llm_calls)
        and len(completed) == len(answered)
        and order_ok
        and counts_ok
        and progress == [{"message": PROGRESS}],
        f"started {len(started)}, completed {len(completed)}, in order {order_ok}, "
        f"final counts {counts_ok}, progress {progress}",
    )

    outcome, sink, stub, _, engine = await run_engine(root / "none", frozenset())
    sent = {e.type for e in sink.events}
    clauses.check(
        "E2 none declared: no optional event, and run.llm_call.started still before every call",
        outcome.outcome == "finished"
        and not (sent & OPTIONAL_EVENTS)
        and sum(e.type == "run.llm_call.started" for e in sink.events) == len(engine.llm_calls),
        f"event types {sorted(sent)}",
    )
    clauses.check(
        "every model call reached the route with the broker token only",
        set(stub.keys) == {BROKER_TOKEN},
        f"{len(stub.keys)} requests",
    )
    return clauses.summary()


def main() -> int:
    if shutil.which(CLI_COMMAND) is None:
        print(f"FAIL  the CLI ({CLI_COMMAND}) is not on PATH")
        return 2
    root = Path(tempfile.mkdtemp(prefix="oaf-probe-e4a-events-"))
    try:
        return asyncio.run(measure(root))
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
