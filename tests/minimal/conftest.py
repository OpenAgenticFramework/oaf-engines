# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""What the minimal engine's tests build a provider and a sink from.

The provider is ADR 0001's scripted fake (``FakeLLMProvider``), handed to the engine by a factory
that records the three things ADR 0019 and M07 section 2 rule 6 care about: the **protocol** asked
for, the **base URL** (which must be the run's broker route and never a vendor address) and the
**credential** (which must be the broker token and never a tenant key).
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from oaf_kernel.contracts.m07_engines import EngineEvent, EngineRunSpec
from oaf_kernel.contracts.m09_orchestrator import LedgerDecision, OperationIntent, OperationOutcome
from oaf_kernel.errors import ApiError
from oaf_kernel.providers import (
    ChatResponse,
    LLMProvider,
    Message,
    ModelInfo,
    ProviderProtocol,
    TextPart,
)
from oaf_kernel.providers.fake import FakeLLMProvider, ScriptItem
from pydantic import SecretStr


def answer(
    text: str,
    *,
    model: str = "fixture-engine-chat",
    input_tokens: int | None = 31,
    output_tokens: int | None = 12,
) -> ChatResponse:
    """One scripted answer from the provider."""
    return ChatResponse(
        answered_model=model,
        message=Message(role="assistant", parts=[TextPart(text=text)]),
        stop_reason="end",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def wants_a_tool(*, model: str = "fixture-engine-chat") -> ChatResponse:
    """An answer that asks for a tool. Slice agents pin none (ruling S0-4), so the engine has
    nothing to run and the agent has not answered."""
    return ChatResponse(
        answered_model=model,
        message=Message(role="assistant", parts=[]),
        stop_reason="tool_call",
        input_tokens=5,
        output_tokens=1,
    )


class RaisingProvider:
    """A provider that raises one error, for the paths a script cannot express.

    ``FakeLLMProvider``'s ``ScriptedError`` carries only the three ``llm.*`` codes it retries, so a
    test that needs another code — an M07 one, or a refusal from the broker — scripts it here.
    """

    def __init__(self, error: ApiError) -> None:
        self.error = error
        self.calls = 0

    async def chat(self, req: Any) -> ChatResponse:
        self.calls += 1
        raise self.error


@dataclass
class RecordedBuild:
    protocol: str
    base_url: str
    credential: SecretStr
    models: tuple[ModelInfo, ...] = ()
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class ProviderFactory:
    """Builds the provider the engine calls, and records how it was asked to.

    ``providers`` is consumed in order, one per ``start``, so a test running the same agent twice
    gives one provider per run.
    """

    providers: list[LLMProvider] = field(default_factory=list)
    builds: list[RecordedBuild] = field(default_factory=list)

    def __call__(
        self,
        protocol: ProviderProtocol,
        base_url: str,
        credential: SecretStr,
        *,
        models: Sequence[ModelInfo] = (),
        **options: Any,
    ) -> LLMProvider:
        self.builds.append(
            RecordedBuild(
                protocol=protocol,
                base_url=base_url,
                credential=credential,
                models=tuple(models),
                options=dict(options),
            )
        )
        if not self.providers:
            raise AssertionError("the engine built more providers than the test scripted")
        return self.providers.pop(0)


def scripted(*script: ScriptItem) -> FakeLLMProvider:
    return FakeLLMProvider(script)


class RecordingSink:
    """The box harness's ``EventSink``, in memory, with the fencing each event went under.

    ``fail_at`` makes the n-th ``emit`` raise, which is how a stale claim arrives at an engine: the
    sink is the only thing in the box that talks to M09.
    """

    def __init__(
        self,
        spec: EngineRunSpec,
        *,
        fail_at: int | None = None,
        error: str = "run_operation.stale_fencing",
    ) -> None:
        self.fencing = spec.fencing
        self.calls: list[tuple[int, EngineEvent]] = []
        self.attempts = 0
        self._fail_at = fail_at
        self._error = error

    @property
    def events(self) -> list[EngineEvent]:
        return [event for _, event in self.calls]

    @property
    def types(self) -> list[str]:
        return [event.type for _, event in self.calls]

    @property
    def fencings(self) -> frozenset[int]:
        return frozenset(fencing for fencing, _ in self.calls)

    def payload_of(self, event_type: str) -> dict[str, Any]:
        matching = [e.payload for e in self.events if e.type == event_type]
        assert len(matching) == 1, f"expected one {event_type}, got {len(matching)}"
        return matching[0]

    async def emit(self, event: EngineEvent) -> None:
        self.attempts += 1
        if self._fail_at is not None and self.attempts == self._fail_at:
            raise ApiError(self._error, status=409)
        self.calls.append((self.fencing, event))


class NoInputs:
    """M07's ``InputSource`` for a one-shot run: the queue is empty (S7)."""

    def __init__(self, spec: EngineRunSpec) -> None:
        self.fencing = spec.fencing
        self.reads = 0

    @property
    def fencings(self) -> frozenset[int]:
        return frozenset({self.fencing}) if self.reads else frozenset()

    async def next(self) -> None:
        self.reads += 1
        return None


class ProceedingLedger:
    """M09's ledger for write/act calls whose approval is off: every call proceeds, once.

    The engine's ``RunLedger``, recording what it was sent. A test of the tool loop that is not
    about the ledger uses this; the ledger's own paths are driven by
    ``tests/harness/test_no_double_dispatch.py`` (proceed and reconcile),
    ``tests/harness/test_approval_is_spent.py`` (await_approval and its answers) and the
    conformance suite. **It used to name ``tests/minimal/test_ledger.py``, which does not
    exist** -- so the approval path was claimed as covered and was driven by nothing.
    """

    def __init__(self) -> None:
        self.intents: list[OperationIntent] = []
        self.completions: list[tuple[str, int, OperationOutcome]] = []
        #: Ledger rows M09 holds that this box's own markers do not name (oaf-engines#42).
        #: Empty is a fresh run -- nothing taken, so resume changes nothing. A test that wants
        #: the collision this read exists for appends rows shaped as M09 returns them.
        self.held_rows: list[dict[str, Any]] = []
        #: Every page this ledger was asked for, so a test can show the read happened.
        self.pages_read = 0

    async def list_run_operations(self, cursor: str | None = None) -> dict[str, Any]:
        """One page of this run's ledger rows, as ``RunLedger`` asks for them.

        **The method the engine actually calls.** An earlier version of this double implemented
        ``list_run_items``, which nothing called, so every resumed test silently exercised none of
        the read -- the suite was green and the path was untested.
        """
        self.pages_read += 1
        return {"items": list(self.held_rows), "next_cursor": None}

    async def begin_operation(self, intent: OperationIntent) -> LedgerDecision:
        self.intents.append(intent)
        key = f"{intent.run_id}:{intent.step_id}:{intent.item_index}"
        return LedgerDecision(key=key, action="proceed", entry=None, pending_action_id=None)

    async def complete_operation(self, key: str, fencing: int, outcome: OperationOutcome) -> None:
        self.completions.append((key, fencing, outcome))

    async def wait_for_answer(self, action_id: str) -> None:
        raise AssertionError("nothing in this test waits for a person")
