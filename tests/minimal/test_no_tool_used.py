# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A run whose task needed a page read, and that read nothing, is not a success
(OpenAgenticFramework#69).

Measured: an agent with a page reader called no tool, answered rows of made-up data, and the run
ended ``succeeded``. Given nothing, or nothing but an address, it now fails and says why. Given an
address among other words it finishes and says on the run that the page was not read.
"""

from typing import Any

import pytest
from oaf_kernel.contracts.m05_tools import ToolCall, ToolResult
from oaf_kernel.contracts.m07_engines import MemoryBinding
from oaf_kernel.fakes.m05_tools import FakeToolRunner

from tests.minimal.conftest import NoInputs, RecordingSink, answer
from tests.minimal.planted import calls, descriptor, engine, spec_for
from tests.minimal.services import Services

pytestmark = pytest.mark.anyio

URL = "https://shop.example/prices"
ROWS = '{"rows": [{"name": "Lamp", "price": 12}]}'
PAGE = ToolResult(output={"status": 200, "body": ROWS}, untrusted=True)
SCHEMA = {"type": "object", "properties": {"rows": {"type": "array"}}, "required": ["rows"]}


class Runner(FakeToolRunner):
    def __init__(self) -> None:
        super().__init__([])
        self.calls: list[ToolCall] = []

    async def execute(self, call: ToolCall) -> ToolResult:
        self.calls.append(call)
        return PAGE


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
) -> tuple[Any, RecordingSink]:
    offered = [descriptor(t) for t in tools]
    built, _, _ = engine([Script(*entries)], Runner(), offered)
    spec = spec_for(offered)
    definition = spec.definition.model_copy(update={"output_schema": output_schema})
    update: dict[str, Any] = {"task_input": task_input, "definition": definition}
    if binding is not None:
        update["memory_binding"] = binding
        built._build_services = lambda spec: Services()  # type: ignore[assignment]
    spec = spec.model_copy(update=update)
    sink = RecordingSink(spec)
    return await built.start(spec, sink, NoInputs(spec)), sink


def _why(sink: RecordingSink) -> str:
    return str(next(e for e in sink.events if e.type == "run.engine.failed").payload["message"])


def _notes(sink: RecordingSink) -> list[str]:
    said = [e.payload["message"] for e in sink.events if e.type == "run.progress.reported"]
    return [m for m in said if "web address" in m]


@pytest.mark.parametrize(
    "task_input",
    [
        {"message": URL},
        {"message": f"  {URL}\n"},
        {"url": URL, "limit": 5, "again": False},
        {"pages": [URL, "http://other.example/"]},
    ],
)
async def test_an_address_never_read_fails_the_run_and_says_why(task_input: Any) -> None:
    outcome, sink = await _run(task_input, answer(ROWS))
    assert (outcome.outcome, outcome.code) == ("failed", "engine.gave_up")
    assert "run.output.produced" not in sink.types
    assert "given only a web address and answered without using any tool" in _why(sink)


@pytest.mark.parametrize("task_input", [{}, {"message": "  "}, {"limit": 3}])
async def test_no_input_and_no_tool_call_fails_the_run_and_says_why(task_input: Any) -> None:
    outcome, sink = await _run(task_input, answer(ROWS))
    assert (outcome.outcome, outcome.code) == ("failed", "engine.gave_up")
    assert "the run gave it no input" in _why(sink)


async def test_a_structured_answer_is_not_a_tool_call() -> None:
    """The forced call that shapes the answer must not count as having read the page."""
    outcome, sink = await _run({"message": URL}, answer(ROWS), answer(ROWS), output_schema=SCHEMA)
    assert (outcome.outcome, outcome.code) == ("failed", "engine.gave_up")
    assert "answered without using any tool" in _why(sink)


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
