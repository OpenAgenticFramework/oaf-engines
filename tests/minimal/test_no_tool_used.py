# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A run whose task needed a page read, and that read nothing, is not a success
(OpenAgenticFramework#69).

Measured: an agent with a page reader called no tool, answered rows of made-up data, and the run
ended ``succeeded``. Given nothing but an address, or nothing when its instructions name the page,
it now fails and says why. Where that is not certain it finishes and says so on the run.
"""

from typing import Any

import pytest
from oaf_kernel.contracts.m05_tools import ToolCall, ToolResult
from oaf_kernel.contracts.m06_agents import SearchResult
from oaf_kernel.contracts.m07_engines import MemoryBinding
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.providers import Message

from tests.minimal.conftest import NoInputs, RecordingSink, answer
from tests.minimal.planted import calls, descriptor, engine, spec_for
from tests.minimal.services import KSET, Services, chunk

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
    services: Services | None = None,
    prompt: str = "Answer in rows.",
    **agent: Any,
) -> tuple[Any, RecordingSink]:
    offered = [descriptor(t) for t in tools]
    built, _, _ = engine([Script(*entries)], Runner(), offered)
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
    return await built.start(spec, sink, NoInputs(spec)), sink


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
        {"url": URL, "limit": 5, "again": False},
        {"pages": [URL, "http://other.example/"]},
        {"message": f"{URL}, http://other.example/"},
        {"message": f"<{URL}>"},
    ],
)
async def test_an_address_never_read_fails_the_run_and_says_why(task_input: Any) -> None:
    outcome, sink = await _run(task_input, answer(ROWS))
    assert (outcome.outcome, outcome.code) == ("failed", "engine.gave_up")
    assert "run.output.produced" not in sink.types
    assert "given only a web address and no tool gave it anything" in _why(sink)


NAMES_THE_PAGE: list[dict[str, Any]] = [
    {"prompt": f"Every morning, list the rows on {URL}."},
    {"prompt": "List what Shop.example sells.", "allowed_hosts": ("shop.example",)},
    {"prompt": "List what shop.example sells.", "allowed_hosts": ("*.shop.example",)},
]


@pytest.mark.parametrize("agent", NAMES_THE_PAGE)
@pytest.mark.parametrize("task_input", [{}, {"message": "  ", "rows": [], "since": None}])
async def test_no_input_and_a_page_in_the_instructions_never_read_fails(
    task_input: Any, agent: Any
) -> None:
    outcome, sink = await _run(task_input, answer(ROWS), **agent)
    assert (outcome.outcome, outcome.code) == ("failed", "engine.gave_up")
    assert "the run gave the agent no input" in _why(sink)


@pytest.mark.parametrize("prompt", ["Write a quote for the day.", "Write a quote for box.com."])
async def test_no_input_and_no_page_in_the_instructions_finishes_with_a_note(prompt: str) -> None:
    """A daily quote needs no page: the web tool it also has does not make that a failure, and
    ``x.com`` is not named by ``box.com``."""
    outcome, sink = await _run({}, answer("Be kind."), prompt=prompt, allowed_hosts=("x.com",))
    assert outcome.outcome == "finished"
    [note] = _notes(sink)
    assert "no input" in note


@pytest.mark.parametrize("task_input", [{"rows": [{"price": 1, "qty": 2}]}, {"dry_run": True}])
async def test_numbers_and_switches_are_input(task_input: Any) -> None:
    outcome, sink = await _run(task_input, answer(ROWS), prompt=f"Read {URL} if asked.")
    assert outcome.outcome == "finished"
    assert _notes(sink) == []


@pytest.mark.parametrize("task_input", [{"message": URL}, {}])
async def test_passages_the_knowledge_search_found_are_something_to_answer_from(
    task_input: Any,
) -> None:
    found = Services(searches=[SearchResult(chunks=(chunk(),), text_only=False)])
    outcome, sink = await _run(
        task_input, answer(ROWS), services=found, prompt=f"See {URL}", knowledge_set_id=KSET
    )
    assert outcome.outcome == "finished"
    assert len(_notes(sink)) == 1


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
    ended = answer(text or "x").model_copy(update={"stop_reason": stop})
    if not text:
        ended = ended.model_copy(update={"message": Message(role="assistant", parts=[])})
    outcome, sink = await _run({"message": URL}, ended)
    assert outcome.outcome == "failed"
    assert why in _why(sink)
    assert "no tool gave" not in _why(sink)


async def test_a_call_to_a_tool_that_does_not_exist_is_not_a_read() -> None:
    outcome, sink = await _run({"message": URL}, calls("page.open", {"url": URL}), answer(ROWS))
    assert (outcome.outcome, outcome.code) == ("failed", "engine.gave_up")
    assert "no tool gave it anything" in _why(sink)


@pytest.mark.parametrize("said", [ROWS, ""])
async def test_a_structured_answer_is_not_a_tool_call(said: str) -> None:
    """The forced call that shapes the answer must not count as having read the page, also when
    the model's own turn before it was empty."""
    turn = answer(said or "x")
    if not said:
        turn = turn.model_copy(update={"message": Message(role="assistant", parts=[])})
    outcome, sink = await _run({"message": URL}, turn, answer(ROWS), output_schema=SCHEMA)
    assert (outcome.outcome, outcome.code) == ("failed", "engine.gave_up")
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
