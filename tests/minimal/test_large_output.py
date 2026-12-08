# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""An output over M09's event limit never ends the box (OpenAgenticFramework#759).

An agent asked to turn a large web page into a CSV answers with the CSV. Over 65,536 bytes of
``run.output.produced`` M09 refuses the event (``run.event_too_large``, 413), the sink raises, and
the run fails ``box_exited`` although the agent had answered. The sink here refuses exactly as M09
does, measured exactly as M09 measures (``json.dumps(payload)`` with its defaults, so every
non-ASCII character costs six bytes).

The answer goes to a file of the run, named in ``file_ids``; ``answer`` keeps its start and says
which file holds the rest. The same holds for a structured ``data``, and for a long-lived run's
answer to one input. What the model says between tool calls is a log line, and is cut. An asking
assistant call whose stored-call marker cannot fit is refused before it reaches M09.

Every id here is planted, and the CSV is generated.
"""

import json
from typing import Any

import pytest
from oaf_kernel.contracts.m05_tools import ToolCall, ToolResult
from oaf_kernel.contracts.m06_agents import AgentLimits, PinnedAgentTool
from oaf_kernel.contracts.m07_engines import EngineEvent, MemoryBinding
from oaf_kernel.errors import ApiError
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.fakes.m07_engines import FakeInputSource
from oaf_kernel.providers import Message, TextPart, ToolCallPart
from oaf_kernel.providers.fake import FakeLLMProvider
from oaf_kernel.providers.types import ChatResponse

from oaf_engines.harness import output_files
from oaf_engines.harness.record import MARKER_FIELD, STORED_CALL_MARKER
from oaf_engines.minimal import MinimalEngine
from oaf_engines.minimal import engine as minimal
from oaf_engines.minimal.engine import ASKING_TOOLS
from oaf_engines.minimal.tools import wire_name
from tests.fixtures import frozen_agent, run_spec
from tests.minimal.conftest import NoInputs, ProviderFactory, RecordingSink, answer
from tests.minimal.planted import descriptor, engine, spec_for
from tests.minimal.services import Services
from tests.minimal.test_loop import SCHEMA, _structured_answer
from tests.minimal.test_request_card_resume import M9, _descriptor, _pin

#: M09's own limit and measure (oaf-orchestrator ``append_events``).
M9_LIMIT = 65_536
FILE = "file_0190c0de000070008000000000000759"
DATA_FILE_ID = "file_0190c0de00007000800000000000075a"
TEST_RUN = "agents.request_test_run"
CONVERSATION = "asc_01JD00000000000000000000AB"
AGENT = "agt_01JD0000000000000000000099"


def m9_bytes(payload: Any) -> int:
    return len(json.dumps(payload).encode())


class M9Sink(RecordingSink):
    """M07's ``EventSink`` refusing what M09 refuses: a payload over 65,536 bytes."""

    async def emit(self, event: EngineEvent) -> None:
        if m9_bytes(event.payload) > M9_LIMIT:
            self.attempts += 1
            raise ApiError("run.event_too_large", status=413, details={"limit": M9_LIMIT})
        await super().emit(event)


class Files:
    """``OutputFiles`` in memory: each save answers the next planted id, or raises ``error``."""

    def __init__(self, ids: tuple[str, ...] = (FILE, DATA_FILE_ID), error: ApiError | None = None):
        self.ids = list(ids)
        self.error = error
        self.saved: list[tuple[str, str, bytes]] = []

    async def save(self, name: str, content_type: str, data: bytes) -> str:
        if self.error is not None:
            raise self.error
        self.saved.append((name, content_type, data))
        return self.ids.pop(0)


def big_csv() -> str:
    """About 130 KB of CSV, as an agent turning a large page into rows would answer."""
    rows = "\n".join(f"{n},Harvard University {n},Cambridge,MA,1636" for n in range(3_000))
    # No trailing newline: the engine sends the model's text stripped, as it always has.
    return "id,name,city,state,founded\n" + rows


def accented() -> str:
    """Mostly non-ASCII: 40,000 bytes of UTF-8, which M09 counts as 104,000."""
    return "Ñañú é" * 4_000


async def _run(text: str, files: Files) -> tuple[Any, M9Sink]:
    provider = FakeLLMProvider([answer(text)])
    built, _, _ = engine([provider], FakeToolRunner([]), [], output_files=files)
    spec = spec_for([])
    sink = M9Sink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))
    return outcome, sink


def _preview_of(answer_text: str, total: int, file_id: str = FILE) -> str:
    """The kept start of a stored answer, after checking the two lines that end it."""
    tail = f"\n[The full answer is the file answer.txt of this run ({file_id}).]"
    assert answer_text.endswith(tail), answer_text[-200:]
    cut = answer_text[: -len(tail)]
    kept, marker = cut.rsplit("\n[truncated: ", 1)
    assert marker == f"{len(kept.encode())} of {total} bytes shown in this record]"
    return kept


# --- the final answer -----------------------------------------------------------------------------


async def test_a_csv_answer_over_64_kib_finishes_and_the_whole_csv_is_a_file_of_the_run():
    csv = big_csv()
    assert m9_bytes({"answer": csv, "file_ids": []}) > 2 * M9_LIMIT  # the premise
    files = Files()
    outcome, sink = await _run(csv, files)

    assert outcome.outcome == "finished", outcome
    produced = sink.payload_of("run.output.produced")
    assert m9_bytes(produced) <= M9_LIMIT
    assert produced["file_ids"] == [FILE]
    # The whole answer, byte for byte, is the file.
    assert files.saved == [("answer.txt", "text/plain; charset=utf-8", csv.encode())]
    # And the event keeps the answer's start and says, with numbers, where the rest is.
    kept = _preview_of(produced["answer"], len(csv.encode()))
    assert csv.startswith(kept) and len(kept) > 50_000
    # The outcome is what was sent.
    assert outcome.output == {"answer": produced["answer"]}
    assert outcome.files == (FILE,)
    assert sink.types[-1] == "run.engine.finished"


async def test_a_mostly_non_ascii_answer_is_measured_the_way_m9_measures_it():
    """40,000 bytes of UTF-8 is under the limit by its length and 104,000 bytes to M09."""
    text = accented()
    assert len(text.encode()) < M9_LIMIT < m9_bytes({"answer": text})
    files = Files()
    outcome, sink = await _run(text, files)

    assert outcome.outcome == "finished", outcome
    produced = sink.payload_of("run.output.produced")
    assert m9_bytes(produced) <= M9_LIMIT
    assert files.saved == [("answer.txt", "text/plain; charset=utf-8", text.encode())]
    assert text.startswith(_preview_of(produced["answer"], len(text.encode())))


async def test_an_answer_that_fits_exactly_is_sent_whole_and_one_byte_more_is_stored():
    overhead = m9_bytes({"answer": "", "file_ids": []})
    fits = "a" * (M9_LIMIT - overhead)
    files = Files()
    outcome, sink = await _run(fits, files)
    assert m9_bytes(sink.payload_of("run.output.produced")) == M9_LIMIT
    assert sink.payload_of("run.output.produced") == {"answer": fits, "file_ids": []}
    assert outcome.files == ()
    assert files.saved == []

    over = fits + "a"
    outcome, sink = await _run(over, files)
    assert outcome.outcome == "finished", outcome
    assert sink.payload_of("run.output.produced")["file_ids"] == [FILE]
    assert files.saved == [("answer.txt", "text/plain; charset=utf-8", over.encode())]


async def test_without_storing_the_answer_the_same_run_fails_on_the_event():
    """The tests above pass because of the change: switched off, the run ends on M09's 413."""
    monkey = pytest.MonkeyPatch()
    monkey.setattr(minimal, "EVENT_LIMIT_BYTES", 10**9)
    try:
        with pytest.raises(ApiError) as refused:
            await _run(big_csv(), Files())
    finally:
        monkey.undo()
    assert (refused.value.code, refused.value.status) == ("run.event_too_large", 413)


async def test_a_file_that_cannot_be_stored_fails_the_run_and_sends_no_cut_answer():
    files = Files(error=ApiError("file.too_large", status=413))
    outcome, sink = await _run(big_csv(), files)

    assert outcome.outcome == "failed", outcome
    assert outcome.code == "engine.setting_unsupported"
    total = m9_bytes({"answer": big_csv(), "file_ids": []})
    assert outcome.message == (
        f"the output is {total} bytes, over the 65536-byte event limit, and could not be "
        "stored as a file of the run: file.too_large"
    )
    assert "run.output.produced" not in sink.types
    assert sink.types[-1] == "run.engine.failed"


async def test_a_secret_the_masking_filter_knows_never_reaches_the_file():
    """The file holds what the event would have carried: the masked text."""
    files = Files()
    provider = FakeLLMProvider([answer("")])
    built, _, _ = engine([provider], FakeToolRunner([]), [], output_files=files)
    spec = spec_for([])
    secret = "sk-planted-0190c0de0000700080000000"
    built._mask.remember(secret)
    text = big_csv() + secret
    sink = M9Sink(spec)
    sent, stored = await built._produce(sink, spec, {"answer": text})
    assert stored == (FILE,)
    saved = files.saved[0][2].decode()
    assert secret not in saved
    assert saved == built._mask.mask(text)


async def test_a_structured_output_over_the_limit_is_stored_as_json_and_said_so():
    rows = [{"id": n, "name": f"Universidad {n}", "city": "São Paulo"} for n in range(3_000)]
    files = Files(ids=(DATA_FILE_ID,))
    provider = FakeLLMProvider([answer("done"), _structured_answer({"city": "x", "rows": rows})])
    built, _, _ = engine([provider], FakeToolRunner([]), [], output_files=files)
    spec = spec_for([])
    schema = {**SCHEMA, "properties": {**SCHEMA["properties"], "rows": {"type": "array"}}}
    spec = spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"output_schema": schema})}
    )
    sink = M9Sink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))

    assert outcome.outcome == "finished", outcome
    produced = sink.payload_of("run.output.produced")
    assert m9_bytes(produced) <= M9_LIMIT
    assert produced == {
        "answer": f"[The full output data is the file output.json of this run ({DATA_FILE_ID}).]",
        "file_ids": [DATA_FILE_ID],
    }
    name, content_type, data = files.saved[0]
    assert (name, content_type) == ("output.json", "application/json")
    assert json.loads(data) == {"city": "x", "rows": rows}


async def test_a_long_lived_runs_answer_to_one_input_is_stored_the_same_way():
    csv = big_csv()
    files = Files()
    provider = FakeLLMProvider([answer(csv)])
    built, _, _ = engine([provider], FakeToolRunner([]), [], output_files=files)
    spec = spec_for([])
    spec = spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"long_lived": True})}
    )
    built._build_services = lambda spec: Services()
    sink = M9Sink(spec)
    outcome = await built.start(spec, sink, FakeInputSource(spec.fencing, [{"message": "CSV"}]))

    assert outcome.outcome == "finished", outcome
    produced = [e.payload for e in sink.events if e.type == "run.output.produced"]
    # The input's own answer, then the closing report: both carry the file, neither is over.
    assert [p["file_ids"] for p in produced] == [[FILE], [DATA_FILE_ID]]
    assert all(m9_bytes(p) <= M9_LIMIT for p in produced)
    assert [s[2] for s in files.saved] == [csv.encode(), csv.encode()]


# --- what the model says between tool calls -------------------------------------------------------


async def test_a_model_line_over_the_limit_is_cut_with_a_stated_marker_and_the_run_goes_on():
    said = "Ñ" * 20_000  # 120,000 bytes to M09
    tool = descriptor("web.fetch")
    runner = FakeToolRunner([])
    runner.add_tool(tool)
    runner.script_result("web.fetch", output={"status": 200})
    talking = ChatResponse(
        answered_model="fixture-engine-chat",
        message=Message(
            role="assistant",
            parts=[
                TextPart(text=said),
                ToolCallPart(id="call_1", name=wire_name("web.fetch"), arguments={}),
            ],
        ),
        stop_reason="tool_call",
        input_tokens=9,
        output_tokens=3,
    )
    provider = FakeLLMProvider([talking, answer("the CSV")])
    built, _, _ = engine([provider], runner, [tool], output_files=Files())
    spec = spec_for([tool])
    sink = M9Sink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))

    assert outcome.outcome == "finished", outcome
    lines = [e.payload["line"] for e in sink.events if e.type == "run.log.appended"]
    cut = [line for line in lines if line.startswith("ÑÑÑ")]
    assert len(cut) == 1
    kept, marker = cut[0].rsplit("\n[truncated: ", 1)
    assert marker == f"{len(kept.encode())} of {len(said.encode())} bytes shown in this record]"
    assert said.startswith(kept) and len(kept) > 5_000
    assert m9_bytes({"line": cut[0]}) <= M9_LIMIT


async def test_without_the_bound_the_model_line_ends_the_run():
    monkey = pytest.MonkeyPatch()
    monkey.setattr(minimal, "bound_event", lambda payload, budget=0: payload)
    try:
        with pytest.raises(ApiError) as refused:
            await test_a_model_line_over_the_limit_is_cut_with_a_stated_marker_and_the_run_goes_on()
    finally:
        monkey.undo()
    assert refused.value.code == "run.event_too_large"


# --- an asking call's stored-call marker ----------------------------------------------------------


class Asked:
    """The assistant's executor: a test-run request creates a card and waits for approval."""

    def __init__(self) -> None:
        self.calls: list[ToolCall] = []

    async def execute(self, call: ToolCall) -> ToolResult:
        self.calls.append(call)
        return ToolResult(
            output={"status": "waiting_for_approval", "action_id": "pact_planted"},
            untrusted=False,
        )


async def _ask_test_run(
    test_input: dict[str, Any], seen: dict[str, Any] | None = None
) -> tuple[Any, M9Sink, M9, Asked, Any]:
    assert TEST_RUN in ASKING_TOOLS  # the premise: this is a call that asks a person
    tools = (_descriptor(TEST_RUN),)
    definition = frozen_agent(
        tools=tuple(PinnedAgentTool(pin=_pin(TEST_RUN)) for _ in tools),
        limits=AgentLimits(max_steps=6, max_run_time_s=600),
    ).model_copy(update={"long_lived": True})
    spec = run_spec(definition=definition, fencing=2).model_copy(
        update={
            "memory_binding": MemoryBinding(
                kind="assistant_conversation", conversation_id=CONVERSATION
            )
        }
    )
    request = ChatResponse(
        answered_model="fixture-engine-chat",
        message=Message(
            role="assistant",
            parts=[
                ToolCallPart(
                    id="call_1",
                    name=wire_name(TEST_RUN),
                    arguments={"agent_id": AGENT, "input": test_input},
                )
            ],
        ),
        stop_reason="tool_call",
        input_tokens=9,
        output_tokens=3,
    )
    provider = FakeLLMProvider([request, answer("approve the card to run the test")])
    m9 = M9()
    executor = Asked()
    built = MinimalEngine(
        descriptor=MinimalEngine.default_descriptor(),
        provider_factory=ProviderFactory(providers=[provider]),
        protocol_for=lambda spec: "openai_chat",
        tool_runner_factory=lambda spec: executor,
        tool_descriptors=(),
        ledger_factory=lambda spec: m9,
        assistant_runner_factory=lambda spec, emit: (executor, tools),
        output_files=lambda spec: Files(),
    )
    built._build_services = lambda spec: Services()
    if seen is not None:
        seen["engine"] = built
    sink = M9Sink(spec)
    outcome = await built.start(spec, sink, FakeInputSource(spec.fencing, [{"message": "test"}]))
    return outcome, sink, m9, executor, provider


def _stored_call_markers(sink: M9Sink) -> list[dict[str, Any]]:
    return [
        e.payload
        for e in sink.events
        if e.type == "run.log.appended"
        and isinstance(e.payload.get(MARKER_FIELD), dict)
        and e.payload[MARKER_FIELD]["kind"] == STORED_CALL_MARKER
    ]


async def test_a_test_run_input_that_fits_only_without_the_repeated_line_is_marked_whole():
    """The marker's line repeats its whole body for a person. Cut, a 40 KB input fits; the marker
    itself, which a resumed box replays, is never cut."""
    test_input = {"csv": "x" * 40_000}
    outcome, sink, m9, executor, _ = await _ask_test_run(test_input)

    assert outcome.outcome == "finished", outcome
    assert len(executor.calls) == 1 and len(m9.rows) == 1
    (marker,) = _stored_call_markers(sink)
    assert marker[MARKER_FIELD]["input"] == {"agent_id": AGENT, "input": test_input}
    assert m9_bytes(marker) <= M9_LIMIT
    assert marker["line"].startswith(f"{STORED_CALL_MARKER} {{")
    assert "bytes shown in this record]" in marker["line"]


async def test_without_cutting_the_line_the_same_marker_ends_the_run():
    monkey = pytest.MonkeyPatch()
    monkey.setattr(minimal, "_MARKER_LINE_ROOM", 10**9)
    monkey.setattr(minimal.MinimalEngine, "_unstorable", lambda self, tool, given: None)
    try:
        with pytest.raises(ApiError) as refused:
            await _ask_test_run({"csv": "x" * 40_000})
    finally:
        monkey.undo()
    assert refused.value.code == "run.event_too_large"


async def test_a_test_run_input_too_large_to_store_is_refused_before_the_ledger():
    test_input = {"csv": "x" * 70_000}
    outcome, sink, m9, executor, provider = await _ask_test_run(test_input)

    assert outcome.outcome == "finished", outcome
    # Nothing was proposed: no ledger row, no card, no marker.
    assert m9.rows == {} and executor.calls == []
    assert _stored_call_markers(sink) == []
    # The model was told why, with the numbers.
    seen = provider.requests[-1].chat
    assert seen is not None
    results = [p for m in seen.messages for p in m.parts if hasattr(p, "tool_call_id")]
    assert len(results) == 1
    size = m9_bytes({"agent_id": AGENT, "input": test_input})
    assert size == 70_068
    error = json.loads(results[0].content)["error"]
    assert error["code"] == "run.event_too_large"
    assert error["message"].startswith(
        f"This request was not made: its input is {size} bytes, and a request that asks a "
        "person is stored whole so the run can resume, which allows about "
    )
    assert error["message"].endswith(" bytes. Ask again with a smaller input.")
    # And the run's own record of the call says it was refused.
    completed = sink.payload_of("run.tool_call.completed")
    assert completed["tool_id"] == TEST_RUN
    assert completed["error"]["code"] == "run.event_too_large"
    assert "output" not in completed
    assert m9_bytes(completed) <= M9_LIMIT


async def test_a_refused_test_run_request_is_not_counted_as_the_turns_test_run():
    """The turn guard counts test runs per turn (OpenAgenticFramework#637). A request refused for
    its size was never made, so it must not use the turn's test run."""
    seen: dict[str, Any] = {}
    await _ask_test_run({"csv": "x" * 70_000}, seen)
    guard = seen["engine"]._turn_guard
    assert guard is not None
    assert (guard._tests, guard._fixing) == (0, False)
    # The control: a request that is made does count. It does not start the edit limit: only a
    # failed test run read back does.
    seen = {}
    await _ask_test_run({"csv": "small"}, seen)
    assert (seen["engine"]._turn_guard._tests, seen["engine"]._turn_guard._fixing) == (1, False)


async def test_without_the_refusal_the_oversized_request_reaches_the_ledger_and_ends_the_run():
    monkey = pytest.MonkeyPatch()
    monkey.setattr(minimal.MinimalEngine, "_unstorable", lambda self, tool, given: None)
    try:
        with pytest.raises(ApiError) as refused:
            await _ask_test_run({"csv": "x" * 70_000})
    finally:
        monkey.undo()
    assert refused.value.code == "run.event_too_large"


async def test_an_answer_with_a_lone_surrogate_is_stored_losslessly_and_says_so():
    """``json.dumps`` measures an unpaired surrogate and M09 accepts it escaped, but UTF-8 cannot
    carry one. The file says so on its first line and escapes it, doubling backslashes so the
    escaping reverses exactly; nothing is replaced silently."""
    text = "a" * 70_000 + "\\ud800 is text" + "\ud800" + "b" * 10
    files = Files()
    built, _, _ = engine([FakeLLMProvider([])], FakeToolRunner([]), [], output_files=files)
    spec = spec_for([])
    sent, stored = await built._produce(M9Sink(spec), spec, {"answer": text})
    assert stored == (FILE,)
    saved = files.saved[0][2].decode("utf-8")  # valid UTF-8, or this raises
    assert saved == (
        "[This answer holds 1 unpaired surrogate code point(s), which UTF-8 cannot carry. "
        "Each is written as \\uXXXX and every backslash is doubled; undo both to read the "
        "answer exactly.]\n" + "a" * 70_000 + "\\\\ud800 is text" + "\\ud800" + "b" * 10
    )
    # It reverses exactly: the body is a JSON string's body once its first line is dropped.
    body = saved.split("\n", 1)[1]
    assert json.loads(f'"{body}"') == text
    assert m9_bytes({**sent, "file_ids": list(stored)}) <= M9_LIMIT


async def test_a_structured_output_with_a_lone_surrogate_round_trips_through_its_json_file():
    data = {"rows": ["x" * 70_000, "\ud800", "back\\slash"], "k\udc00": 1}
    files = Files(ids=(DATA_FILE_ID,))
    built, _, _ = engine([FakeLLMProvider([])], FakeToolRunner([]), [], output_files=files)
    spec = spec_for([])
    await built._produce(M9Sink(spec), spec, {"data": data})
    raw = files.saved[0][2]
    assert json.loads(raw.decode("utf-8")) == data
    assert b"\\ud800" in raw and b"\\udc00" in raw


async def test_an_output_that_cannot_fit_even_with_its_answer_stored_fails_before_storing():
    """Thousands of ``file_ids`` beside a large answer: storing the answer cannot bring the event
    under the limit, so the run fails naming the size, nothing is stored, and M09 never sees an
    event it would refuse."""
    ids = [f"file_{n:032x}" for n in range(3_000)]
    files = Files()
    built, _, _ = engine([FakeLLMProvider([])], FakeToolRunner([]), [], output_files=files)
    spec = spec_for([])
    sink = M9Sink(spec)
    failed = await built._produce(sink, spec, {"answer": big_csv(), "file_ids": ids})

    assert files.saved == []
    assert sink.attempts == 1  # the failure event only; nothing was refused
    assert "run.output.produced" not in sink.types
    stand_in = "file_" + "0" * 32
    note = f"[The full output data is the file output.json of this run ({stand_in}).]"
    size = m9_bytes({"file_ids": [*ids, stand_in], "answer": note})
    assert size == 123_168
    assert failed.code == "engine.gave_up"
    assert failed.message == (
        f"the output is {size} bytes with its answer and data stored as files of the run, "
        "over the 65536-byte event limit"
    )
    assert sink.payload_of("run.engine.failed") == {"code": failed.code, "message": failed.message}


async def test_an_output_still_over_once_stored_fails_naming_the_size_and_sends_nothing_over():
    """The check after storing, on the ids M18 answered: an id far longer than M18's."""
    files = Files(ids=("file_" + "x" * 70_000,))
    built, _, _ = engine([FakeLLMProvider([])], FakeToolRunner([]), [], output_files=files)
    spec = spec_for([])
    sink = M9Sink(spec)
    failed = await built._produce(sink, spec, {"answer": big_csv()})
    assert len(files.saved) == 1
    assert failed.code == "engine.gave_up"
    assert failed.message.startswith("the output is ")
    assert failed.message.endswith(
        " bytes with its answer and data stored as files of the run, over the 65536-byte "
        "event limit"
    )
    assert "run.output.produced" not in sink.types


class Client:
    """oaf-box's ``BoxClient.save_file``, answering or raising as a test says."""

    def __init__(self, raises: BaseException | None = None) -> None:
        self.raises = raises
        self.saved: list[tuple[str, str, bytes]] = []

    async def save_file(self, name: str, content_type: str, data: bytes) -> str:
        if self.raises is not None:
            raise self.raises
        self.saved.append((name, content_type, data))
        return FILE


async def test_the_box_side_saves_through_the_run_client_and_maps_its_errors():
    from oaf_box.agent.errors import Refused, Unreachable

    client = Client()
    box = output_files.BoxOutputFiles(client)  # type: ignore[arg-type]
    assert await box.save("answer.txt", "text/plain; charset=utf-8", b"rows") == FILE
    assert client.saved == [("answer.txt", "text/plain; charset=utf-8", b"rows")]

    refused = output_files.BoxOutputFiles(Client(Refused("file.too_large", status=413)))  # type: ignore[arg-type]
    with pytest.raises(ApiError) as error:
        await refused.save("answer.txt", "text/plain", b"x")
    assert (type(error.value), error.value.code, error.value.status) == (
        ApiError,
        "file.too_large",
        413,
    )
    gone = output_files.BoxOutputFiles(Client(Unreachable(503, "down")))  # type: ignore[arg-type]
    with pytest.raises(ApiError) as error:
        await gone.save("answer.txt", "text/plain", b"x")
    assert (error.value.code, error.value.status) == ("run.ledger_unreachable", 503)


def test_the_box_side_stores_through_the_run_client():
    """``box_output_files`` is the production factory: ``BoxClient.save_file`` under the run."""
    assert minimal.MinimalEngine.__init__.__kwdefaults__["output_files"] is (
        output_files.box_output_files
    )
