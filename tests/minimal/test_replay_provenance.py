# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A replayed assistant conversation marks the run untrusted only for results that may carry outside
content (M07 *Amendments (2026-11-25)*, OpenAgenticFramework#456).

Before: any replayed tool result marked the run, so the first resume of an assistant run -- an
approval wait is one -- turned it untrusted on the strength of its own ``agents.get`` results, and
the draft tools (``safe_after_untrusted`` false) asked a person again for every call after that.

**Unknown stays untrusted.** A result nobody recorded a verdict for marks the run exactly as before;
only a recorded ``False`` does not. And a thread (``agent_thread``) is unchanged: there any replayed
tool result still marks the run.
"""

from collections.abc import Mapping
from typing import Any

import pytest
from oaf_box.assistant_tools.executor import UNTRUSTED_TOOLS
from oaf_kernel.contracts.m05_tools import ToolCall, ToolDescriptor, ToolResult
from oaf_kernel.contracts.m06_agents import AgentLimits, PinnedAgentTool
from oaf_kernel.contracts.m07_engines import MemoryBinding
from oaf_kernel.contracts.m09_orchestrator import ToolPin
from oaf_kernel.providers import Message, TextPart, ToolCallPart, ToolResultPart
from oaf_kernel.providers.fake import FakeLLMProvider

from oaf_engines.minimal import MinimalEngine
from oaf_engines.minimal.ledger import from_outside
from oaf_engines.minimal.tools import ASSISTANT_PACKAGE
from tests.fixtures import frozen_agent, run_spec
from tests.minimal.conftest import (
    NoInputs,
    ProceedingLedger,
    ProviderFactory,
    RecordingSink,
    answer,
)
from tests.minimal.planted import calls
from tests.minimal.planted import descriptor as planted_descriptor
from tests.minimal.services import THREAD, Services

VERSION = "1.0.0"
IDENTITY = "sha256:" + "c3" * 32
CONVERSATION = "asc_01JD00000000000000000000AA"
INSIDE = "agents.get"  # the assistant's own platform read: never outside content
OUTSIDE = "tools.find"  # a publisher's descriptions: outside content (executor UNTRUSTED_TOOLS)


def _descriptor(tool_id: str, effect: str = "read") -> ToolDescriptor:
    return ToolDescriptor(
        tool_id=tool_id,
        name=tool_id,
        schema_version=1,
        input_schema={"type": "object"},
        output_schema={"type": "object"},
        effect=effect,  # type: ignore[arg-type]
        source="extension",
        package=ASSISTANT_PACKAGE,
        package_version=VERSION,
        identity_digest=IDENTITY,
    )


DESCRIPTORS = (_descriptor(INSIDE), _descriptor(OUTSIDE))


class _Executor:
    """The assistant executor's verdict, as oaf-box's sets it: by tool id."""

    def __init__(self) -> None:
        self.calls: list[ToolCall] = []

    async def execute(self, call: ToolCall) -> ToolResult:
        self.calls.append(call)
        return ToolResult(output={"ok": True}, untrusted=call.tool_id in UNTRUSTED_TOOLS)


def _assistant_spec() -> Any:
    pins = tuple(
        PinnedAgentTool(
            pin=ToolPin(
                package=ASSISTANT_PACKAGE,
                package_version=VERSION,
                tool_id=d.tool_id,
                schema_version=1,
                identity_digest=IDENTITY,
            )
        )
        for d in DESCRIPTORS
    )
    definition = frozen_agent(tools=pins, limits=AgentLimits(max_steps=12, max_run_time_s=600))
    return run_spec(definition=definition).model_copy(
        update={
            "memory_binding": MemoryBinding(
                kind="assistant_conversation", conversation_id=CONVERSATION
            )
        }
    )


async def _run_assistant(
    provider: FakeLLMProvider, services: Services
) -> tuple[RecordingSink, Any, _Executor]:
    executor = _Executor()
    built = MinimalEngine(
        descriptor=MinimalEngine.default_descriptor(),
        provider_factory=ProviderFactory(providers=[provider]),
        protocol_for=lambda spec: "openai_chat",
        tool_runner_factory=lambda spec: executor,
        tool_descriptors=(),
        ledger_factory=lambda spec: ProceedingLedger(),
        assistant_runner_factory=lambda spec, emit: (executor, DESCRIPTORS),
    )
    built._build_services = lambda spec: services
    spec = _assistant_spec()
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))
    return sink, outcome, executor


def _remembered(tool_id: str, verdict: bool | None) -> list[Message]:
    return [
        Message(role="user", parts=[TextPart(text="build me an agent")]),
        Message(role="assistant", parts=[ToolCallPart(id="c1", name=tool_id, arguments={})]),
        Message(
            role="tool",
            parts=[ToolResultPart(tool_call_id="c1", content="{}", untrusted=verdict)],
        ),
        Message(role="assistant", parts=[TextPart(text="done")]),
    ]


def _marked(sink: RecordingSink) -> list[Mapping[str, Any]]:
    return [e.payload for e in sink.events if e.type == "run.input.marked_untrusted"]


async def test_a_replayed_result_recorded_inside_does_not_mark_an_assistant_run() -> None:
    services = Services(memory={"": _remembered(INSIDE, False)})
    sink, outcome, _ = await _run_assistant(FakeLLMProvider([answer("ok")]), services)
    assert outcome.outcome == "finished"
    assert _marked(sink) == []


@pytest.mark.parametrize("verdict", [True, None], ids=["recorded-outside", "not-recorded"])
async def test_a_replayed_result_outside_or_unrecorded_marks_an_assistant_run(
    verdict: bool | None,
) -> None:
    # ``None`` is every turn stored before the verdict existed: it must stay untrusted.
    services = Services(memory={"": _remembered(INSIDE, verdict)})
    sink, _, _ = await _run_assistant(FakeLLMProvider([answer("ok")]), services)
    assert _marked(sink) == [{"source": "tool_result", "ref": f"memory:{CONVERSATION}"}]
    assert sink.types.index("run.input.marked_untrusted") < sink.types.index("run.llm_call.started")


async def test_one_outside_result_among_inside_ones_marks_the_run() -> None:
    remembered = _remembered(INSIDE, False) + _remembered(INSIDE, False)
    remembered[-2] = Message(
        role="tool", parts=[ToolResultPart(tool_call_id="c1", content="{}", untrusted=True)]
    )
    sink, _, _ = await _run_assistant(
        FakeLLMProvider([answer("ok")]), Services(memory={"": remembered})
    )
    assert len(_marked(sink)) == 1


@pytest.mark.parametrize(("tool_id", "outside"), [(INSIDE, False), (OUTSIDE, True)])
async def test_the_verdict_the_run_acted_on_is_stored_and_read_back_on_the_next_run(
    tool_id: str, outside: bool
) -> None:
    services = Services()
    first, outcome, executor = await _run_assistant(
        FakeLLMProvider([calls(tool_id), answer("done")]), services
    )
    assert outcome.outcome == "finished"
    assert [c.tool_id for c in executor.calls] == [tool_id]
    [stored] = services.appended
    [result] = [p for m in stored for p in m.parts if isinstance(p, ToolResultPart)]
    assert result.untrusted is outside  # recorded, never left unset
    assert bool(_marked(first)) is outside  # the live marking agrees with what was stored

    second, _, _ = await _run_assistant(FakeLLMProvider([answer("again")]), services)
    assert bool(_marked(second)) is outside


async def test_a_thread_still_counts_every_replayed_result() -> None:
    # Unchanged on purpose: a thread's turns can carry outside text nothing records (a triggered
    # start's input), so a recorded inside verdict does not clear a thread.
    from tests.minimal.test_memory import _run

    services = Services(memory={THREAD: _remembered("tool.lookup", False)})
    _, sink, _ = await _run(FakeLLMProvider([answer("ok")]), services)
    assert _marked(sink) == [{"source": "tool_result", "ref": f"memory:{THREAD}"}]


async def test_a_thread_stores_its_results_without_a_verdict() -> None:
    # Only an assistant conversation reads the verdict, so only it writes one: a thread's stored
    # parts stay readable by a reader on an older kernel.
    from tests.minimal.test_memory import _run

    services = Services()
    await _run(FakeLLMProvider([calls("tool.lookup"), answer("done")]), services)
    [stored] = services.appended
    [result] = [p for m in stored for p in m.parts if isinstance(p, ToolResultPart)]
    assert result.untrusted is None
    assert "untrusted" not in result.model_dump(mode="json")


@pytest.mark.parametrize("tool_id", sorted(UNTRUSTED_TOOLS))
def test_the_descriptor_verdict_reads_the_executors_outside_list(tool_id: str) -> None:
    # Defensive, not a live path today: every tool on the executor's list is a read, and reads
    # never pass the ledger. The list lives in oaf-box and no descriptor field carries it, so if a
    # write tool ever joins it, a result read back from M09's ledger -- and stored with that
    # verdict -- is still recorded outside. Built as ``write_act`` to be that future tool.
    assert from_outside(_descriptor(tool_id, "write_act")) is True


def test_an_assistant_tool_off_the_executor_list_is_inside_and_a_planted_one_unchanged() -> None:
    assert from_outside(_descriptor("agents.update_draft", "write_act")) is False
    # Same id, another package: the executor's list says nothing about it.
    assert from_outside(planted_descriptor(OUTSIDE)) is False
    assert from_outside(planted_descriptor("tool.lookup", hosts=("example.com",))) is True
