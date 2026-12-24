# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A resumed box is given what the interrupted turn read and what its agents answered
(oaf-engines#24). Without it the page was read again, and an agent asked in other words was a
second child run, which may write."""

import asyncio
from collections.abc import Sequence
from typing import Any

import pytest
from oaf_kernel.contracts.m07_engines import EngineRunSpec, MemoryBinding, SnapshotRef
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.fakes.m07_engines import FakeInputSource
from oaf_kernel.providers import ChatResponse, Message, ToolCallPart, ToolResultPart

from oaf_engines.harness.bounded import EVENT_LIMIT_BYTES, event_bytes
from oaf_engines.harness.record import read_reads, recover_run
from tests.minimal.conftest import NoInputs, RecordingSink, answer
from tests.minimal.planted import calls, descriptor, engine, spec_for
from tests.minimal.services import THREAD, Services
from tests.minimal.test_children import CHILD, WIRE
from tests.minimal.test_request_card_resume import _received

READ = descriptor("web.fetch", hosts=("news.example",))
SEND = descriptor("tool.send", "write_act")
#: The platform's own tool. It is declared a read: it writes nothing outside the run.
SAVE = descriptor("files.save_artifact").model_copy(update={"package": "oaf/builtin"})
URL = {"url": "https://news.example/"}
PAGE = {"status": 200, "text": "Lamp, 12"}


class Script:
    """Answers in order; ``None`` is the box dying while it waits for the model."""

    def __init__(self, *turns: ChatResponse | None) -> None:
        self.turns = list(turns)
        self.requests: list[Any] = []

    async def chat(self, req: Any) -> ChatResponse:
        self.requests.append(req)
        turn = self.turns.pop(0)
        if turn is None:
            raise asyncio.CancelledError
        return turn

    def shown(self) -> list[tuple[str, Any]]:
        """The calls and results in the first request, in order."""
        parts = [p for m in self.requests[0].messages for p in m.parts]
        return [
            (p.name, dict(p.arguments)) if isinstance(p, ToolCallPart) else ("result", p.content)
            for p in parts
            if isinstance(p, ToolCallPart | ToolResultPart)
        ]


class Platform:
    """The run's own stream and, for a write's row, a ledger that says it was made."""

    def __init__(self) -> None:
        self.stream: list[dict[str, Any]] = []

    async def read_own_events(self) -> list[dict[str, Any]]:
        return list(self.stream)

    async def get_operation(self, key: str) -> dict[str, Any]:
        return {"key": key, "state": "succeeded", "result": {"sent": True}}


def _ask(message: str, n: int = 1) -> ChatResponse:
    part = ToolCallPart(id=f"call_{n}", name=WIRE, arguments={"message": message})
    return answer("x").model_copy(
        update={"message": Message(role="assistant", parts=[part]), "stop_reason": "tool_call"}
    )


def _spec(**changes: Any) -> EngineRunSpec:
    spec = spec_for([READ, SEND, SAVE])
    definition = spec.definition.model_copy(update={"child_agents": (CHILD,), **changes})
    return spec.model_copy(update={"definition": definition})


async def _box(
    platform: Platform,
    spec: EngineRunSpec,
    script: Script,
    page: dict[str, Any] | None = None,
    inputs: Sequence[dict[str, Any]] | None = None,
    save: dict[str, Any] | None = None,
    memory: dict[str, Any] | None = None,
) -> tuple[FakeToolRunner, Services, RecordingSink]:
    """One box of the run: the first starts it, a later one resumes it from the stream."""
    runner = FakeToolRunner([READ, SEND, SAVE])
    runner.script_result("web.fetch", output=page or PAGE)
    runner.script_result("tool.send", output={"sent": True})
    if save is not None:
        runner.script_result(SAVE.tool_id, output=save)
    built, _, ledger = engine([script], runner, [READ, SEND, SAVE])
    ledger.get_operation = platform.get_operation
    services = Services(memory=memory)
    built._build_services = lambda spec: services

    async def recorded(spec: EngineRunSpec) -> Any:
        return await recover_run(spec, platform)  # type: ignore[arg-type]

    built._recover = recorded
    sink = RecordingSink(spec)
    source = NoInputs(spec) if inputs is None else FakeInputSource(spec.fencing, list(inputs))
    resumed = bool(platform.stream)
    if not resumed:
        # M09 queues the inputs, in the transaction that starts the run.
        platform.stream += [_received(n + 1) for n in range(len(inputs or ()))]
    try:
        if resumed:
            await built.resume(spec, SnapshotRef(snapshot_id="snap_1"), sink, source)
        else:
            await built.start(spec, sink, source)
    except asyncio.CancelledError:
        pass
    platform.stream.extend(e.model_dump(mode="json") for e in sink.events)
    return runner, services, sink


def _fetched(runner: FakeToolRunner) -> list[str]:
    return [c.tool_id for c in runner.calls]


async def test_a_page_read_before_the_restart_is_not_read_again() -> None:
    platform, spec = Platform(), _spec()
    await _box(platform, spec, Script(calls("web.fetch", URL), None))
    script = Script(answer("done"))
    runner, _, sink = await _box(platform, spec, script)
    [call, (_, result)] = script.shown()
    assert call[1] == URL
    assert "Lamp, 12" in result
    assert _fetched(runner) == []
    assert "run.input.marked_untrusted" in sink.types


async def test_an_agent_asked_before_the_restart_is_not_started_again() -> None:
    platform, spec = Platform(), _spec()
    _, first, _ = await _box(platform, spec, Script(_ask("Send the report"), None))
    script = Script(answer("done"))
    _, second, _ = await _box(platform, spec, script)
    assert script.shown()[0] == (WIRE, {"message": "Send the report"})
    assert "from run_child_1" in script.shown()[1][1]
    # The same child: M09 answers its key with the run it already started.
    assert [c.idempotency_key for c in second.children] == [f"{spec.run_id}:child:0"]
    assert second.children[0].input == first.children[0].input


async def test_an_agent_still_working_at_the_restart_is_waited_for() -> None:
    """The box died while it waited: only the marker says the child was started."""
    platform, spec = Platform(), _spec()
    await _box(platform, spec, Script(_ask("Send the report"), None))
    marker = next(i for i, e in enumerate(platform.stream) if "oaf.child" in str(e["payload"]))
    del platform.stream[marker + 1 :]
    script = Script(answer("done"))
    _, second, _ = await _box(platform, spec, script)
    assert len(second.children) == 1
    assert "from run_child_1" in script.shown()[1][1]


async def test_reads_writes_and_agents_are_shown_in_the_order_they_were_made() -> None:
    platform, spec = Platform(), _spec()
    turns = [_ask("A"), calls("tool.send", {"to": "x"}, 2), calls("web.fetch", URL, 3), None]
    await _box(platform, spec, Script(*turns))
    script = Script(answer("done"))
    runner, _, _ = await _box(platform, spec, script)
    names = [name for name, _ in script.shown() if name != "result"]
    assert [n.replace("_", ".") for n in names] == [
        WIRE.replace("_", "."),
        "tool.send",
        "web.fetch",
    ]
    assert _fetched(runner) == []


async def test_a_page_too_large_for_its_record_is_read_again() -> None:
    """Part of a page is never shown as the page."""
    platform, spec = Platform(), _spec()
    big = {"status": 200, "text": "x" * (EVENT_LIMIT_BYTES + 1)}
    await _box(platform, spec, Script(calls("web.fetch", URL), None), big)
    script = Script(calls("web.fetch", URL), answer("done"))
    runner, _, _ = await _box(platform, spec, script, big)
    assert script.shown() == []
    assert _fetched(runner) == ["web.fetch"]


async def test_a_cut_page_counts_as_read_when_another_page_failed() -> None:
    """One page was read, too large for its record, and one was missing. The run has something to
    answer from, so the restart must not fail it for reading nothing."""
    platform, spec = Platform(), _spec()
    big = {"status": 200, "text": "x" * (EVENT_LIMIT_BYTES + 1)}
    turns = [calls("web.fetch", URL), calls("tool.send", {"to": "x"}, 2), None]
    await _box(platform, spec, Script(*turns), big)
    missing = {"url": "https://news.example/gone"}
    failed = _completed(input=missing, output={"status": 404, "text": ""})
    platform.stream.append(failed)
    _, _, sink = await _box(platform, spec, Script(answer("done")), big)
    assert "run.engine.failed" not in sink.types
    assert "run.output.produced" in sink.types


async def test_every_page_missing_before_the_restart_still_fails_the_run() -> None:
    platform, spec = Platform(), _spec()
    gone = {"status": 404, "text": ""}
    await _box(platform, spec, Script(calls("web.fetch", URL), None), gone)
    _, _, sink = await _box(platform, spec, Script(answer("made up")), gone)
    assert "run.engine.failed" in sink.types


@pytest.mark.parametrize("size", [10, EVENT_LIMIT_BYTES + 1])
async def test_a_file_saved_before_the_restart_is_still_the_runs_output(size: int) -> None:
    """Also one too large for its record: only the text it was saved from is shortened there."""
    platform, spec = Platform(), _spec()
    saved = {"file_id": "file_0190c0de0000700080000000000000f1"}
    given = {"name": "rows.csv", "text": "x" * size}
    await _box(platform, spec, Script(calls(SAVE.tool_id, given), None), save=saved)
    script = Script(answer("done"))
    runner, _, sink = await _box(platform, spec, script, save=saved)
    [output] = [e.payload for e in sink.events if e.type == "run.output.produced"]
    assert output["file_ids"] == [saved["file_id"]]
    assert _fetched(runner) == []
    assert len(script.shown()) == 2


def _remembering() -> EngineRunSpec:
    """A long-lived run with a memory thread and no input of its own."""
    return _spec(long_lived=True).model_copy(
        update={
            "memory_binding": MemoryBinding(kind="agent_thread", thread_id=THREAD),
            "task_input": {},
        }
    )


async def test_a_turn_that_reached_memory_is_not_shown_twice() -> None:
    """The box was stopped after it remembered the turn and before its answer was reported."""
    platform, spec = Platform(), _remembering()
    memory: dict[str, Any] = {}
    turns = [calls("web.fetch", URL), _ask("Send", 2), answer("sent")]
    await _box(platform, spec, Script(*turns), inputs=[{"message": "send it"}], memory=memory)
    ends = [i for i, e in enumerate(platform.stream) if e["type"] == "run.output.produced"]
    del platform.stream[ends[0] :]
    script = Script(answer("done"))
    await _box(platform, spec, script, inputs=[{"message": "send it"}], memory=memory)
    assert len([name for name, _ in script.shown() if name != "result"]) == 2


async def test_a_saved_file_is_kept_when_its_turn_already_reached_memory() -> None:
    platform, spec = Platform(), _remembering()
    memory: dict[str, Any] = {}
    saved = {"file_id": "file_0190c0de0000700080000000000000f1"}
    turns = [calls(SAVE.tool_id, {"name": "rows.csv", "text": "x"}), answer("saved")]
    inputs = [{"message": "save it"}]
    await _box(platform, spec, Script(*turns), inputs=inputs, memory=memory, save=saved)
    ends = [i for i, e in enumerate(platform.stream) if e["type"] == "run.output.produced"]
    del platform.stream[ends[0] :]
    script = Script(answer("done"))
    _, _, sink = await _box(platform, spec, script, inputs=inputs, memory=memory, save=saved)
    outputs = [e.payload["file_ids"] for e in sink.events if e.type == "run.output.produced"]
    assert outputs[0] == [saved["file_id"]]
    assert len([name for name, _ in script.shown() if name != "result"]) == 1


async def test_an_answered_messages_file_is_not_the_next_ones_output() -> None:
    platform, spec = Platform(), _spec(long_lived=True)
    saved = {"file_id": "file_0190c0de0000700080000000000000f1"}
    turns = [calls(SAVE.tool_id, {"name": "a.csv", "text": "x"}), answer("saved"), None]
    inputs = [{"message": "save it"}, {"message": "thanks"}]
    await _box(platform, spec, Script(*turns), inputs=inputs, save=saved)
    _, _, sink = await _box(platform, spec, Script(answer("ok")), inputs=inputs, save=saved)
    outputs = [e.payload["file_ids"] for e in sink.events if e.type == "run.output.produced"]
    assert outputs[0] == []


async def test_the_same_message_twice_does_not_hide_the_agent_the_second_one_asked() -> None:
    platform, spec = Platform(), _remembering()
    memory: dict[str, Any] = {}
    same = [{"message": "send it"}, {"message": "send it"}]
    first = Script(_ask("Send"), answer("sent"), _ask("Send", 2), None)
    await _box(platform, spec, first, inputs=same, memory=memory)
    script = Script(answer("done"))
    _, second, _ = await _box(platform, spec, script, inputs=same, memory=memory)
    assert [c.idempotency_key for c in second.children] == [f"{spec.run_id}:child:1"]
    # Message 1's question and answer from memory, then message 2's.
    assert len([name for name, _ in script.shown() if name != "result"]) == 2


async def test_a_large_question_to_an_agent_is_never_sent_shortened() -> None:
    platform, spec = Platform(), _spec()
    _, _, sink = await _box(platform, spec, Script(_ask("x" * (EVENT_LIMIT_BYTES + 1)), None))
    assert all(event_bytes(dict(e.payload)) <= EVENT_LIMIT_BYTES for e in sink.events)
    script = Script(answer("done"))
    _, second, _ = await _box(platform, spec, script)
    assert second.children == []
    assert "may or may not have been made" in script.shown()[1][1]


async def test_a_run_that_keeps_no_data_records_no_question() -> None:
    platform, spec = Platform(), _spec(summary_only=True)
    await _box(platform, spec, Script(_ask("a secret plan"), None))
    markers = [e for e in platform.stream if e["type"] == "run.log.appended"]
    assert "secret plan" not in str(markers)


async def test_a_read_in_a_fresh_checkout_is_made_again() -> None:
    from oaf_engines.harness.record import PriorRead, RunRecord

    built, _, _ = engine([Script()], FakeToolRunner([READ]), [READ])
    read = PriorRead("web.fetch", 1, URL, PAGE, None, True)
    spec = _spec()
    built._adopt_record(spec, RunRecord(reads=(read,)))
    assert built._prior_reads == (read,)
    built._adopt_record(spec.model_copy(update={"checkout": object()}), RunRecord(reads=(read,)))
    assert built._prior_reads == ()


async def test_only_the_interrupted_messages_calls_are_shown() -> None:
    """Message 1 was answered. Message 2 was interrupted after its own read."""
    platform, spec = Platform(), _spec(long_lived=True)
    other = {"url": "https://news.example/two"}
    first = Script(calls("web.fetch", URL), answer("one"), calls("web.fetch", other, 2), None)
    inputs = [{"message": "read one"}, {"message": "read two"}]
    await _box(platform, spec, first, inputs=inputs)
    script = Script(answer("two"))
    runner, _, _ = await _box(platform, spec, script, inputs=inputs)
    assert [args for name, args in script.shown() if name != "result"] == [other]
    assert _fetched(runner) == []


async def test_an_agent_asked_the_same_after_an_answered_message_is_asked_again() -> None:
    """The first box answered message 1 and was stopped. Message 2 is the next box's first."""
    platform, spec = Platform(), _spec(long_lived=True)
    one, two = {"message": "send it"}, {"message": "send it again"}
    await _box(platform, spec, Script(_ask("Send"), answer("sent")), inputs=[one])
    platform.stream.append(_received(2))
    _, second, _ = await _box(
        platform, spec, Script(_ask("Send"), answer("sent")), inputs=[one, two]
    )
    assert [c.idempotency_key for c in second.children] == [f"{spec.run_id}:child:1"]


async def test_an_agent_asked_the_same_in_a_new_message_is_asked_again() -> None:
    platform, spec = Platform(), _spec(long_lived=True)
    one, two = {"message": "send it"}, {"message": "send it again"}
    await _box(platform, spec, Script(_ask("Send"), answer("sent"), None), inputs=[one, one])
    _, second, _ = await _box(
        platform, spec, Script(answer("ok"), _ask("Send"), answer("sent")), inputs=[one, one, two]
    )
    assert [c.idempotency_key for c in second.children] == [f"{spec.run_id}:child:1"]


def _completed(**changes: Any) -> dict[str, Any]:
    payload = {
        "tool_id": "web.fetch",
        "schema_version": 1,
        "input": URL,
        "output": PAGE,
        "untrusted": True,
    }
    return {"type": "run.tool_call.completed", "payload": {**payload, **changes}}


@pytest.mark.parametrize(
    "changes",
    [
        {"ledger_key": "k"},
        {"input": None},
        {"output": None},
        {"schema_version": None},
    ],
)
def test_a_record_that_is_not_a_whole_read_is_left_out(changes: dict[str, Any]) -> None:
    assert len(read_reads([_completed()])) == 1
    assert read_reads([_completed(**changes)]) == []


@pytest.mark.parametrize(
    "output",
    [
        {"rows": ["a\n[truncated: 1 of 9 bytes shown in this record]"]},
        "record over the event limit: 99999 bytes, not stored",
    ],
)
def test_a_result_that_was_cut_is_marked(output: Any) -> None:
    assert [r.cut for r in read_reads([_completed(), _completed(output=output)])] == [False, True]


def test_a_read_whose_taint_is_not_known_is_outside_content() -> None:
    [read] = read_reads([_completed(untrusted=None)])
    assert read.untrusted
