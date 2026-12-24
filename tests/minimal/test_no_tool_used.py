# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A run whose task needed a page read, and that read nothing, is not a success
(OpenAgenticFramework#69).

Measured: an agent with a page reader called no tool, answered rows of made-up data, and the run
ended ``succeeded``. Given nothing but web addresses it now fails and says why. Where that is not
certain it finishes and says so on the run.
"""

from collections.abc import Sequence
from typing import Any

import pytest
from oaf_kernel.contracts.m05_tools import ToolCall, ToolError, ToolResult
from oaf_kernel.contracts.m06_agents import SearchResult
from oaf_kernel.contracts.m07_engines import MemoryBinding
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.providers import Message

from oaf_engines.harness.record import PriorStoredCall
from tests.minimal.conftest import NoInputs, RecordingSink, answer
from tests.minimal.planted import calls, descriptor, engine, spec_for
from tests.minimal.services import KSET, Services, chunk

pytestmark = pytest.mark.anyio

URL = "https://shop.example/prices"
ROWS = '{"rows": [{"name": "Lamp", "price": 12}]}'
PAGE = ToolResult(output={"status": 200, "body": ROWS}, untrusted=True)
SCHEMA = {"type": "object", "properties": {"rows": {"type": "array"}}, "required": ["rows"]}


class Runner(FakeToolRunner):
    def __init__(self, result: ToolResult = PAGE) -> None:
        super().__init__([])
        self.result = result
        self.calls: list[ToolCall] = []

    async def execute(self, call: ToolCall) -> ToolResult:
        self.calls.append(call)
        return self.result


class Script:
    def __init__(self, *entries: Any) -> None:
        self.entries = list(entries)

    async def chat(self, req: Any) -> Any:
        return self.entries.pop(0)


async def _run(
    task_input: dict[str, Any],
    *entries: Any,
    tools: tuple[str, ...] = ("web.fetch",),
    output_schema: dict[str, Any] | None = None,
    binding: MemoryBinding | None = None,
    services: Services | None = None,
    prompt: str = "Answer in rows.",
    stored: Sequence[PriorStoredCall] = (),
    result: ToolResult = PAGE,
    **agent: Any,
) -> tuple[Any, RecordingSink]:
    offered = [descriptor(t) for t in tools]
    built, _, _ = engine([Script(*entries)], Runner(result), offered)
    spec = spec_for(offered)
    configuration = spec.definition.configuration.model_copy(update={"prompt": prompt})
    definition = spec.definition.model_copy(
        update={"output_schema": output_schema, "configuration": configuration, **agent}
    )
    update: dict[str, Any] = {"task_input": task_input, "definition": definition}
    if binding is not None:
        update["memory_binding"] = binding
    built._build_services = lambda spec: services or Services()  # type: ignore[assignment]
    spec = spec.model_copy(update=update)
    sink = RecordingSink(spec)
    if stored:
        adopt = built._adopt_record

        def with_calls(*args: Any) -> Any:
            adopted = adopt(*args)
            built._stored_calls = list(stored)
            return adopted

        built._adopt_record = with_calls  # type: ignore[method-assign]
    return await built.start(spec, sink, NoInputs(spec)), sink


def _ended(stop: Any, text: str) -> Any:
    """The model's turn, ended by ``stop`` with ``text`` or with nothing."""
    update: dict[str, Any] = {"stop_reason": stop}
    if not text:
        update["message"] = Message(role="assistant", parts=[])
    return answer(text or "x").model_copy(update=update)


def _why(sink: RecordingSink) -> str:
    return str(next(e for e in sink.events if e.type == "run.engine.failed").payload["message"])


def _notes(sink: RecordingSink) -> list[str]:
    said = [e.payload["message"] for e in sink.events if e.type == "run.progress.reported"]
    return [m for m in said if "no tool gave" in m]


@pytest.mark.parametrize(
    "task_input",
    [
        {"message": URL},
        {"message": f"  {URL}\n"},
        {"url": URL, "note": "  ", "since": None},
        {"message": f"- {URL}\n- http://other.example/"},
        {"pages": [URL, "http://other.example/"]},
        {"message": f"{URL}, http://other.example/"},
        {"message": f"<{URL}>"},
    ],
)
async def test_an_address_never_read_fails_the_run_and_says_why(task_input: Any) -> None:
    outcome, sink = await _run(task_input, answer(ROWS))
    assert (outcome.outcome, outcome.code) == ("failed", "engine.page_not_read")
    assert "run.output.produced" not in sink.types
    assert "given only a web address and no tool gave it anything" in _why(sink)


@pytest.mark.parametrize("task_input", [{}, {"message": "  ", "rows": [], "since": None}])
async def test_no_input_and_no_tool_call_is_said_on_the_run(task_input: Any) -> None:
    """Not a failure: a daily quote needs no page, and a site its instructions name may only be
    the signature."""
    prompt = "Write a quote for the day. Sign it https://acme.example"
    outcome, sink = await _run(task_input, answer("Be kind."), prompt=prompt)
    assert outcome.outcome == "finished"
    [note] = _notes(sink)
    assert "no input" in note


@pytest.mark.parametrize("task_input", [{"rows": [{"price": 1, "qty": 2}]}, {"dry_run": True}])
async def test_numbers_and_switches_are_input(task_input: Any) -> None:
    outcome, sink = await _run(task_input, answer(ROWS))
    assert outcome.outcome == "finished"
    assert _notes(sink) == []


async def test_numbers_beside_an_address_may_be_all_the_task_needs() -> None:
    outcome, sink = await _run({"item_url": URL, "price": 12, "qty": 3}, answer("36"))
    assert outcome.outcome == "finished"
    assert len(_notes(sink)) == 1


async def test_a_call_an_earlier_box_made_leaves_the_run_unjudged() -> None:
    """Box 1 read the page and proposed a write a person declined: box 2 is shown the refusal, not
    the page, so whether it was read is not known here."""
    earlier = PriorStoredCall(key="run:step:0", tool_id="mail.send", schema_version=1, input={})
    outcome, sink = await _run({"message": URL}, answer(ROWS), stored=[earlier])
    assert outcome.outcome == "finished"
    assert _notes(sink) == []


@pytest.mark.parametrize(("task_input", "notes"), [({"message": URL}, 1), ({}, 0)])
async def test_passages_the_knowledge_search_found_are_something_to_answer_from(
    task_input: Any, notes: int
) -> None:
    found = Services(searches=[SearchResult(chunks=(chunk(),), text_only=False)])
    outcome, sink = await _run(task_input, answer(ROWS), services=found, knowledge_set_id=KSET)
    assert outcome.outcome == "finished"
    assert len(_notes(sink)) == notes


@pytest.mark.parametrize(
    ("stop", "text", "why"),
    [
        ("content_filter", "", "content_filter and no text"),
        ("max_tokens", ROWS[:9], "the answer was cut off"),
    ],
)
async def test_an_answer_that_did_not_end_keeps_its_own_reason(
    stop: Any, text: str, why: str
) -> None:
    outcome, sink = await _run({"message": URL}, _ended(stop, text))
    assert outcome.outcome == "failed"
    assert why in _why(sink)
    assert "no tool gave" not in _why(sink)


async def test_a_call_to_a_tool_that_does_not_exist_is_not_a_read() -> None:
    outcome, sink = await _run({"message": URL}, calls("page.open", {"url": URL}), answer(ROWS))
    assert (outcome.outcome, outcome.code) == ("failed", "engine.page_not_read")
    assert "no tool gave it anything" in _why(sink)


async def test_a_page_the_agent_tried_to_read_another_way_is_not_said_to_be_skipped() -> None:
    """The site refused a tool that is not one of the web reads. Telling the agent to read the
    address would not help, and M9 names the refused site only under ``engine.gave_up``."""
    refused = ToolResult(
        error=ToolError(code="tool.host_not_allowed", message="not allowed"), untrusted=False
    )
    outcome, sink = await _run(
        {"message": URL},
        calls("page.open", {"url": URL}),
        answer(ROWS),
        tools=("web.fetch", "page.open"),
        result=refused,
    )
    assert "run.tool_call.completed" in sink.types
    assert (outcome.outcome, outcome.code) == ("failed", "engine.gave_up")
    assert "no tool gave it anything" in _why(sink)


@pytest.mark.parametrize(
    ("said", "stop"),
    [(ROWS, "end"), ("", "end"), (ROWS[:9], "max_tokens"), ("", "content_filter")],
)
async def test_a_structured_answer_is_not_a_tool_call(said: str, stop: Any) -> None:
    """The forced call that shapes the answer must not count as having read the page, however the
    model's own turn before it ended: it makes rows up from an empty or cut-off one too."""
    outcome, sink = await _run(
        {"message": URL}, _ended(stop, said), answer(ROWS), output_schema=SCHEMA
    )
    assert (outcome.outcome, outcome.code) == ("failed", "engine.page_not_read")
    assert "no tool gave it anything" in _why(sink)


async def test_a_filtered_answer_with_some_text_is_judged_too() -> None:
    outcome, sink = await _run({"message": URL}, _ended("content_filter", ROWS))
    assert "no tool gave it anything" in _why(sink)


@pytest.mark.parametrize("task_input", [{"message": URL}, {}])
async def test_the_same_answer_after_a_read_finishes(task_input: Any) -> None:
    read = calls("web.fetch", {"url": URL})
    outcome, sink = await _run(task_input, read, answer(ROWS))
    assert outcome.outcome == "finished"
    assert _notes(sink) == []


async def test_a_link_pasted_in_a_chat_is_said_and_never_fails_the_turn() -> None:
    thread = MemoryBinding(kind="agent_thread", thread_id="thr_1")
    ask = answer("What should I do with this page?")
    outcome, sink = await _run({"message": URL}, ask, binding=thread)
    assert outcome.outcome == "finished"
    assert len(_notes(sink)) == 1


async def test_saving_a_file_is_not_reading_the_page() -> None:
    """An agent that turns a page into a file, and never opened the page: the file is made up."""
    save = calls("files.save_artifact", {"name": "rows.csv", "text": "Lamp,12"})
    tools = ("web.fetch", "files.save_artifact")
    outcome, sink = await _run({"message": URL}, save, answer("Saved."), tools=tools)
    assert (outcome.outcome, outcome.code) == ("failed", "engine.page_not_read")
    read = calls("web.fetch", {"url": URL}, 2)
    outcome, _ = await _run({"message": URL}, read, save, answer("Saved."), tools=tools)
    assert outcome.outcome == "finished"


@pytest.mark.parametrize("first", ["web.fetch", "files.save_artifact"])
async def test_a_read_that_shares_its_call_id_with_a_save_still_counts(first: str) -> None:
    """Some servers send no call ids, or start them again each turn."""
    steps = [calls("web.fetch", {"url": URL}), calls("files.save_artifact", {"name": "a.csv"})]
    if first != "web.fetch":
        steps.reverse()
    tools = ("web.fetch", "files.save_artifact")
    outcome, _ = await _run({"message": URL}, *steps, answer("Saved."), tools=tools)
    assert outcome.outcome == "finished"


async def test_a_row_that_starts_with_an_address_is_not_only_an_address() -> None:
    outcome, sink = await _run({"message": f"{URL},Lamp,12"}, answer(ROWS))
    assert outcome.outcome == "finished"
    assert len(_notes(sink)) == 1


async def test_an_address_among_other_words_is_said_on_the_run() -> None:
    outcome, sink = await _run({"message": f"List the prices on {URL}"}, answer(ROWS))
    assert outcome.outcome == "finished"
    [note] = _notes(sink)
    assert "that page was not read" in note


async def test_rows_given_in_the_task_are_not_judged() -> None:
    """The same agent and the same answer, with the rows supplied: nothing had to be read."""
    outcome, sink = await _run({"message": "Format these rows: Lamp, 12"}, answer(ROWS))
    assert outcome.outcome == "finished"
    assert _notes(sink) == []


@pytest.mark.parametrize("task_input", [{"message": URL}, {}])
async def test_an_agent_that_cannot_read_the_web_is_not_judged(task_input: Any) -> None:
    outcome, _ = await _run(task_input, answer(ROWS), tools=("files.read_text",))
    assert outcome.outcome == "finished"
