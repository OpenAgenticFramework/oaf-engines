# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``CodingCliEngine``: everything a coding-agent engine does that is not about one CLI.

One run is one non-interactive CLI session in the run's workspace (M07 *Engine A*):

1. **Refusals before anything starts.** A run whose provider route is not an API-key protocol the
   engine's descriptor lists is ``engine.provider_unsupported``, and so is one the step gate has no
   protocol for (``coding.protocols``). A run with no workspace, or pinning a tool this image
   cannot run, is ``engine.setting_unsupported``. No step is spent on either.
2. **The step gate** (``coding.gate``) is the CLI's base URL: every model call takes a step and is
   reported as ``run.llm_call.started`` *before* it is sent, and none is sent past ``max_steps``.
   The CLI's API key is a per-box token only the gate accepts; the gate alone holds the broker
   token.
3. **The platform toolset** (``coding.toolset``) is the CLI's one tool server: report progress,
   ask the human (a ``form`` pending action; the run waits in its own box), save an artifact (M18,
   owner ``run``), and the agent's pinned tools, which run exactly as the minimal engine runs them
   — write/act calls through M09's ledger, with their write markers.
4. **The CLI's stream** becomes ``run.log.appended`` lines, masked. Reading it is the per-CLI
   part's job (``CodingCli.mapper``); what it may say is ``coding.stream``'s four items.
5. **The outcome.** The CLI's final text is the answer (``Finished(output, files)``, the files being
   the artifacts it saved); an agent with an output schema gets its answer validated, with one
   repair turn in the same session (ADR 0001 rule 4); a CLI that ends without a result is
   ``engine.cli_exited``.

**The seam.** Everything above is the same whichever CLI runs, so it is here, and a per-CLI engine
is this class plus a ``CodingCli`` (``coding.cli``): the CLI's arguments and settings, its
tool-server file, its stream mapper, and where it must say its API key came from. A subclass adds
its engine id, its version and its descriptor, and nothing else. Nothing in this module names a
CLI, a vendor setting or a stream format; nothing in a per-CLI module takes a step, writes a
marker, calls the platform or decides an outcome.

**Shared with the minimal engine, on purpose.** ``CodingCliEngine`` extends ``MinimalEngine`` and
keeps its event contract, its masking, its tool path through M09's ledger and its record of earlier
boxes, so the engines cannot drift apart on the rules that matter most. Four of them, and each has
one place in the code that holds it, so a test can take that place away and watch its own check
fail (``tests/coding/test_invariants.py``):

====================================  =====================================================
no model call past ``max_steps``      ``gate.ModelGate._step_allowed``
no silent model switch                ``gate.ModelGate._model_allowed``
no write or effect sent again after   ``_unsettled_item`` here, and the minimal engine's
an unknown outcome                    ``_item_for`` for pinned tools
one approval gate, and it is M09's    ``PENDING_ACTION_KIND`` here (the engine creates a
                                      ``form`` action and never an approval), with every
                                      write/act call decided by ``beginOperation``
====================================  =====================================================

**Earlier boxes count.** A lost box is started again by M09 (M09 *Phase 2 values*: up to
``max_attempts``) and the harness calls ``start``, so ``start`` reads the run's record first
(``harness.record``): the steps earlier boxes spent, the writes they made (with M09's ledger) and
the toolset effects they sent. The CLI starts the task again from the beginning, with what is left
of the budget; a write or an effect it asks for again is answered from the record, never sent twice.
"""

import asyncio
import contextlib
import hashlib
import json
import mimetypes
import os
import secrets
import shutil
import tempfile
import uuid
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

import httpx
from oaf_box.agent.client import args_digest
from oaf_box.agent.errors import Refused, Unreachable
from oaf_kernel.contracts.m05_tools import ToolRunner
from oaf_kernel.contracts.m06_agents import ModelChoice
from oaf_kernel.contracts.m07_engines import (
    ERROR_CODES,
    STARTED_EVENT,
    UNKNOWN_USAGE,
    BoxRoute,
    EngineDescriptor,
    EngineOutcome,
    EngineRunSpec,
    EventSink,
    Finished,
    InputSource,
    SnapshotRef,
    Stopped,
    StopReason,
)
from oaf_kernel.contracts.m09_orchestrator import PendingActionCreate
from oaf_kernel.errors import ApiError
from oaf_kernel.providers import ToolCallPart
from oaf_kernel.providers.structured import schema_errors
from pydantic import SecretStr

from oaf_engines.coding.cli import CliInvocation, CliProcess, CliRefused, CliSession, CodingCli
from oaf_engines.coding.gate import GateCall, ModelGate
from oaf_engines.coding.protocols import (
    GATE_PROTOCOLS,
    OPENAI_CHAT,
    OPENAI_RESPONSES,
    GateProtocol,
)
from oaf_engines.coding.stream import Init, Log, Result
from oaf_engines.coding.toolset import (
    ASK_HUMAN,
    PLATFORM_TOOLS,
    REPORT_PROGRESS,
    SAVE_ARTIFACT,
    PlatformFactory,
    ToolsetPlatform,
    ToolsetSocket,
    box_platform,
    field_of,
)
from oaf_engines.coding.toolset_server import SERVER_NAME
from oaf_engines.harness.record import (
    Content,
    RunRecord,
    effect_done_marker,
    effect_made_marker,
    effect_marker,
)
from oaf_engines.minimal.engine import MinimalEngine, ModelCall, _summed
from oaf_engines.minimal.limits import StepBudget
from oaf_engines.minimal.prompt import build_system_turn, build_user_turn, empty_input_turn
from oaf_engines.minimal.provider import ProtocolUnresolved, route_for
from oaf_engines.minimal.tools import OfferedTool

__all__ = [
    "MAX_ARTIFACT_BYTES",
    "PENDING_ACTION_KIND",
    "CodingCliEngine",
    "run_output_cap",
    "WorkdirFactory",
    "new_workdir",
]

#: The largest file ``save_artifact`` uploads.
MAX_ARTIFACT_BYTES = 100 * 1024 * 1024

#: The one kind of pending action a coding engine creates: a question for a person. **Never
#: ``tool_approval``** — M09's ``beginOperation`` is the platform's single approval gate (C44), and
#: an engine that created one of its own would be a second gate nobody else can see.
PENDING_ACTION_KIND = "form"

#: The tool ids the toolset's effects are recorded under (``harness.record`` effect markers).
_ASK_ID = "oaf.ask_human"
_SAVE_ID = "oaf.save_artifact"

_REPAIR_TURN = (
    "Your last answer was not valid against the required output schema. Give the final answer "
    "again as one JSON value that matches it, and nothing else. Problems: "
)

#: An ``ApiError`` with one of these codes leaving a tool call means the box must stop.
_STOP_CODES = frozenset(
    {
        "run_operation.stale_fencing",
        "auth.unauthenticated",
        "run.ledger_unreachable",
        "run.record_unreadable",
    }
)

WorkdirFactory = Callable[[], Path]


def new_workdir(prefix: str) -> Path:
    """The engine's own scratch directory: the CLI's ``HOME``, its tool-server file and the
    toolset socket. Under ``TMPDIR`` (the runner's ``/tmp`` tmpfs), never in the workspace."""
    return Path(tempfile.mkdtemp(prefix=prefix))


class _CliRun:
    """What one CLI process said."""

    def __init__(self) -> None:
        self.init: Init | None = None
        self.result: Result | None = None
        self.exit_code: int | None = None
        self.stderr_tail = ""
        self.foreign_key_source: str | None = None


def run_output_cap(agent_cap: int | None, cli_ceiling: int) -> int:
    """The most output tokens one model call of this run may ask for, which the gate enforces.

    The agent's own cap when it declares one -- that number is the agent's decision and this is not
    the place to second-guess it -- and the CLI's ceiling when it does not. An agent with no cap is
    the case that needs a number at all: ``max_tokens`` and ``max_spend`` are both optional and both
    default to ``None``, so without a ceiling here an uncapped run has no token brake and no
    spending one either.
    """
    return cli_ceiling if agent_cap is None else agent_cap


class CodingCliEngine(MinimalEngine):
    """M07's ``Engine`` for a coding CLI. See the module docstring."""

    def __init__(
        self,
        *,
        cli: CodingCli,
        descriptor: EngineDescriptor,
        platform_factory: PlatformFactory = box_platform,
        gate_transport: httpx.AsyncBaseTransport | None = None,
        workdir_factory: WorkdirFactory,
        box_env: Mapping[str, str] | None = None,
        **minimal: Any,
    ) -> None:
        super().__init__(descriptor=descriptor, **minimal)
        self._cli = cli
        self._build_platform = platform_factory
        self._gate_transport = gate_transport
        self._new_workdir = workdir_factory
        self._box_env = box_env
        self._platform: ToolsetPlatform | None = None
        self._process: CliProcess | None = None
        #: The first stop answer a tool call got; the box stops with it once the CLI is down.
        self._fatal: ApiError | None = None
        #: Every CLI start, in order (the structured repair turn is a second one).
        self.invocations: list[CliInvocation] = []
        #: The M18 file ids of the artifacts the run saved, in order.
        self.files: list[str] = []
        #: Every toolset effect sent to the platform, as (tool id, item).
        self.effects_sent: list[tuple[str, int]] = []
        self._effect_next = 0
        self._effect_unsettled: dict[Content, int] = {}
        self._effect_replay: dict[Content, list[tuple[int, str]]] = {}

    # --- the Engine protocol --------------------------------------------------------------------

    async def start(
        self, spec: EngineRunSpec, sink: EventSink, inputs: InputSource
    ) -> EngineOutcome:
        """Read what earlier boxes of this run recorded, then take the turn (module docstring)."""
        record = await self._recover(spec)
        return await self._turn(spec, sink, inputs, record=record)

    async def stop(self, reason: StopReason) -> None:
        self._stop = reason
        if self._process is not None:
            await self._process.kill()

    # --- the turn -------------------------------------------------------------------------------

    def _adopt_effects(self, record: RunRecord) -> None:
        self._effect_next = max((e.item + 1 for e in record.effects), default=0)
        self._effect_unsettled = {e.content: e.item for e in record.effects if not e.settled}
        self._effect_replay = {}
        for e in record.effects:
            if e.settled and e.ref is not None:
                self._effect_replay.setdefault(e.content, []).append((e.item, e.ref))

    async def _held_turn(
        self,
        spec: EngineRunSpec,
        sink: EventSink,
        inputs: InputSource,
        record: RunRecord,
        snapshot: SnapshotRef | None,
    ) -> EngineOutcome:
        # One CLI session per run (M07 *Engine A*): no input queue and no snapshot to continue.
        self._adopt_record(spec, record)
        self._adopt_effects(record)
        definition = spec.definition
        model = definition.model.model
        await self._send(
            sink,
            STARTED_EVENT,
            {
                "engine": self.descriptor.engine_id,
                "engine_version": self.descriptor.version,
                "model": model.model_name,
            },
        )
        if self._stop is not None:
            return Stopped(reason=self._stop)

        # An agent that needs no input is run with none (OpenAgenticFramework#593 point 4).
        turn = build_user_turn(dict(spec.task_input)) or empty_input_turn()
        try:
            route, protocol = self._route(spec)
        except ApiError as refused:
            return await self._fail(sink, refused.code, self._refusal(refused))
        if spec.workspace_path is None:
            return await self._fail(
                sink,
                "engine.setting_unsupported",
                "a coding CLI runs in a workspace and the run has none",
            )
        prepared = await self._prepare_tools(spec, sink)
        if not isinstance(prepared, tuple):
            return prepared
        runner, offered = prepared
        clash = sorted(set(offered) & set(PLATFORM_TOOLS))
        if clash:
            return await self._fail(
                sink,
                "engine.setting_unsupported",
                f"a pinned tool has the name of a platform tool: {', '.join(clash)}",
            )

        budget = StepBudget.for_run(spec)
        budget.take(record.steps)
        if not budget.allows():
            # Earlier boxes spent the whole budget: the CLI is not even started.
            return await self._limit(sink)

        # The CLI's API key: random per box, accepted only by this box's gate, which swaps it for
        # the broker token. Held in the masking filter, like both run tokens.
        cli_token = SecretStr(secrets.token_urlsafe(32))
        workdir = self._new_workdir()
        gate = ModelGate(
            upstream=route.base_url,
            model=model.model_name,
            budget=budget,
            output_cap=run_output_cap(definition.model.max_tokens, self._cli.output_ceiling),
            on_step=lambda n: self._llm_started(sink, model, n),
            on_answered=lambda call: self._llm_answered(sink, model, call),
            cli_token=cli_token,
            broker_token=spec.broker_token,
            protocol=protocol,
            transport=self._gate_transport,
            provider_kind=route.provider_kind,
        )
        toolset = ToolsetSocket(
            str(workdir / "toolset.sock"),
            list_tools=lambda: self._list_tools(offered),
            call=lambda name, args: self._toolset_call(sink, spec, runner, offered, name, args),
        )
        held = contextlib.ExitStack()
        try:
            held.enter_context(self._mask.hold(cli_token.get_secret_value()))
            home = workdir / "home"
            home.mkdir(mode=0o700)
            await gate.start()
            await toolset.start()
            servers = self._cli.tool_server_file(workdir, socket_path=toolset.path)
            system = build_system_turn(definition)
            prompt_file: Path | None = None
            if system is not None:
                prompt_file = workdir / "system-prompt.txt"
                prompt_file.write_text(_text(system.parts), "utf-8")
            session = CliSession(
                model=model.model_name,
                gate_url=gate.url,
                cli_token=cli_token,
                max_tokens=definition.model.max_tokens,
                home=home,
                tool_servers=servers,
                system_prompt_file=prompt_file,
                session_id=str(uuid.uuid4()),
                workspace=spec.workspace_path or ".",
                box_env=self._box_env if self._box_env is not None else os.environ,
                openai_responses=protocol is OPENAI_RESPONSES,
            )

            def invocation(stdin: str, *, resume: bool) -> CliInvocation:
                return self._cli.invocation(session, stdin=stdin, resume=resume)

            first = await self._run_cli(sink, invocation(_text(turn.parts), resume=False))
            ended = await self._ended(sink, spec, gate, budget, first)
            if ended is not None:
                return ended
            assert first.result is not None
            usages = [first.result.usage]
            schema = definition.output_schema
            output: dict[str, Any]
            if schema is None:
                answer = first.result.text.strip()
                if not answer:
                    return await self._fail(
                        sink, "engine.gave_up", "the coding agent finished with no answer"
                    )
                output = {"answer": answer}
            else:
                value, problems = _validated(first.result.text, schema)
                if problems and budget.allows():
                    repair = await self._run_cli(
                        sink, invocation(_REPAIR_TURN + "; ".join(problems), resume=True)
                    )
                    ended = await self._ended(sink, spec, gate, budget, repair)
                    if ended is not None:
                        return ended
                    assert repair.result is not None
                    usages.append(repair.result.usage)
                    value, problems = _validated(repair.result.text, schema)
                if problems:
                    return await self._fail(
                        sink,
                        "engine.output_invalid",
                        "the answer did not match the output schema after one repair turn",
                    )
                output = {"data": value}
            await self._send(sink, "run.output.produced", {**output, "file_ids": list(self.files)})
            usage = _summed(usages)
            await self._send(sink, "run.engine.finished", {"usage": usage or UNKNOWN_USAGE})
            return Finished(
                output=self._masked(output), files=tuple(self.files), usage_known=usage is not None
            )
        except CliRefused as refused_start:
            return await self._fail(sink, "engine.setting_unsupported", str(refused_start))
        finally:
            if self._process is not None:
                await self._process.kill()
                self._process = None
            # Every model call the CLI made, as the gate forwarded it (failed ones included).
            self.llm_calls.extend(ModelCall(call.model, ok=call.ok) for call in gate.calls)
            await toolset.close()
            await gate.close()
            shutil.rmtree(workdir, ignore_errors=True)
            held.close()

    def _route(self, spec: EngineRunSpec) -> tuple[BoxRoute, GateProtocol]:
        """The run's provider route and the gate protocol for it, refused unless the route's
        protocol is one this descriptor lists **and** one the gate can serve."""
        model = spec.definition.model.model
        route = route_for(spec)
        if route is None:
            raise ApiError(
                "engine.provider_unsupported",
                status=ERROR_CODES["engine.provider_unsupported"],
                details={"reason": "no broker route for the pinned model's provider"},
            )
        try:
            protocol = self._protocol_for(spec)
        except ProtocolUnresolved:
            raise ApiError(
                "engine.provider_unsupported",
                status=ERROR_CODES["engine.provider_unsupported"],
                details={"reason": "the provider route names no protocol"},
            ) from None
        if protocol not in self.descriptor.supported_provider_protocols:
            raise ApiError(
                "engine.provider_unsupported",
                status=ERROR_CODES["engine.provider_unsupported"],
                details={"provider": model.provider_id, "protocol": protocol},
            )
        served = GATE_PROTOCOLS.get(protocol)
        if served is None:
            # Declared by the descriptor and unknown to the gate: a mistake in the descriptor,
            # not in the run. Refused here rather than forwarded with the wrong rules.
            raise ApiError(
                "engine.provider_unsupported",
                status=ERROR_CODES["engine.provider_unsupported"],
                details={"provider": model.provider_id, "protocol": protocol},
            )
        if (
            served is OPENAI_CHAT
            and route.provider_kind == "openai"
            and self._cli.speaks_openai_responses
        ):
            # OpenAI's newer models take tools only on its Responses API (oaf-engines#87).
            served = OPENAI_RESPONSES
        return route, served

    @staticmethod
    def _refusal(refused: ApiError) -> str:
        reason = refused.details.get("reason") if refused.details else None
        protocol = refused.details.get("protocol") if refused.details else None
        if protocol:
            return f"this engine cannot use a provider that speaks {protocol}"
        return f"this engine cannot use this provider: {reason or refused.code}"

    async def _ended(
        self,
        sink: EventSink,
        spec: EngineRunSpec,
        gate: ModelGate,
        budget: StepBudget,
        run: _CliRun,
    ) -> EngineOutcome | None:
        """The outcome a CLI run ended the whole run with; ``None`` when it answered."""
        if self._fatal is not None:
            raise self._fatal
        if self._stop is not None:
            return Stopped(reason=self._stop)
        if run.foreign_key_source is not None:
            return await self._fail(
                sink,
                "engine.setting_unsupported",
                "the coding agent used a credential other than the one this box gave it "
                f"({run.foreign_key_source}); only an API credential through the broker is allowed",
            )
        if gate.spend_hit:
            return await self._limit(sink, "max_spend")
        if gate.limit_hit:
            return await self._limit(sink)
        if gate.refused_models:
            return await self._fail(
                sink,
                "engine.llm_error",
                "the coding agent asked for a model other than the pinned one; it was refused",
            )
        if gate.refused_answers:
            # As for a model switch: the gate refused the call and the CLI was told, and a CLI that
            # asks one call for several answers will ask again, so the run ends here rather than
            # looping on a refusal the step budget cannot count.
            return await self._fail(
                sink,
                "engine.llm_error",
                "the coding agent asked one model call for a number of answers other than one; "
                "it was refused",
            )
        if run.result is None:
            if run.stderr_tail.strip():
                await self._log(sink, "coding agent stderr: " + run.stderr_tail.strip()[-2000:])
            return await self._fail(
                sink,
                "engine.cli_exited",
                f"the coding agent stopped (exit {run.exit_code}) without a result",
            )
        if run.result.ok and not run.result.closing and run.exit_code != 0:
            # The CLI's latest text, and then a process that did not end by itself: killed, out of
            # memory or crashed. What it said on the way is not the run's answer.
            if run.stderr_tail.strip():
                await self._log(sink, "coding agent stderr: " + run.stderr_tail.strip()[-2000:])
            return await self._fail(
                sink,
                "engine.cli_exited",
                f"the coding agent stopped (exit {run.exit_code}) before it finished",
            )
        if not run.result.ok:
            failed = [call for call in gate.calls if not call.ok]
            if failed and gate.calls and not gate.calls[-1].ok:
                if spec.definition.model.fallback and not budget.allows():
                    # As the minimal engine: a fallback would be a model call of its own, and with
                    # no step left it is never made. A coding CLI makes no fallback call at all
                    # (the session is pinned to one model), so with steps left the failure stands.
                    return await self._limit(sink)
                return await self._fail(
                    sink,
                    "engine.llm_error",
                    f"the model call failed: HTTP {gate.calls[-1].status}",
                )
            return await self._fail(
                sink, "engine.gave_up", f"the coding agent ended with {run.result.subtype}"
            )
        return None

    async def _run_cli(self, sink: EventSink, invocation: CliInvocation) -> _CliRun:
        """Start the CLI, map its stream to log lines until it exits, and answer what it said."""
        self.invocations.append(invocation)
        run = _CliRun()
        process = await self._cli.launch(invocation)
        self._process = process
        try:
            mapper = self._cli.mapper()
            async for raw in process.lines():
                for item in mapper.feed(raw):
                    if isinstance(item, Init):
                        run.init = item
                        await self._started_cli(sink, item, run)
                    elif isinstance(item, Log):
                        await self._log(sink, item.line)
                    elif isinstance(item, Result):
                        run.result = item
            run.exit_code = await process.wait()
            run.stderr_tail = process.stderr_tail
        finally:
            self._process = None
            await process.kill()
        return run

    async def _llm_answered(self, sink: EventSink, model: ModelChoice, call: GateCall) -> None:
        """``run.llm_call.completed`` for a model call whose whole answer passed through the gate,
        when the descriptor declares it: the pinned pair, the time the answer took and the token
        counts it carried. Trace only; the broker's record is the usage of record."""
        await self._send_optional(
            sink,
            "run.llm_call.completed",
            {
                "provider": model.provider_id,
                "requested_model": model.model_name,
                "latency_ms": call.latency_ms if call.latency_ms is not None else 0,
                "usage": call.usage or UNKNOWN_USAGE,
            },
        )

    async def _started_cli(self, sink: EventSink, init: Init, run: _CliRun) -> None:
        if init.api_key_source is not None and init.api_key_source != self._cli.key_source:
            run.foreign_key_source = init.api_key_source
            if self._process is not None:
                await self._process.kill()
            return
        # Both fields are what the CLI *said*, and a CLI whose stream names neither must not read
        # as one that named something wrong: "missing" is the CLI reporting tool servers without
        # this one, and an empty report is a CLI that reports none at all.
        model = init.model if init.model is not None else "unreported"
        state = init.tool_servers.get(SERVER_NAME, "missing" if init.tool_servers else "unreported")
        await self._log(sink, f"the coding agent started: model {model}, platform toolset {state}")

    # --- the toolset ----------------------------------------------------------------------------

    @staticmethod
    def _list_tools(offered: dict[str, OfferedTool]) -> list[dict[str, Any]]:
        tools = [{"name": name, **tool} for name, tool in PLATFORM_TOOLS.items()]
        for name, tool in offered.items():
            spec = tool.spec()
            tools.append(
                {"name": name, "description": spec.description, "inputSchema": spec.parameters}
            )
        return tools

    async def _toolset_call(
        self,
        sink: EventSink,
        spec: EngineRunSpec,
        runner: ToolRunner | None,
        offered: dict[str, OfferedTool],
        name: str,
        arguments: dict[str, Any],
    ) -> tuple[str, bool]:
        """One tool call from the CLI. A tool's failure goes back to the agent (rule 3); a stop
        answer stops the box, after the CLI is told the call was not made."""
        try:
            if name == REPORT_PROGRESS:
                return await self._report_progress(sink, arguments)
            if name == ASK_HUMAN:
                return await self._ask_human(sink, spec, arguments)
            if name == SAVE_ARTIFACT:
                return await self._save_artifact(sink, spec, arguments)
            call = ToolCallPart(
                id=f"toolset_{len(self.returned_to_agent)}", name=name, arguments=arguments
            )
            part, _opened = await self._run_call(sink, spec, runner, offered, call)
            return part.content, part.is_error
        except ApiError as stop:
            if isinstance(stop, Refused) and stop.code not in _STOP_CODES:
                return f"the platform refused the call: {stop.code}", True
            self._fatal = self._fatal or stop
            if self._process is not None:
                asyncio.get_running_loop().create_task(self._process.kill())
            return "the run was stopped by the platform; the call was not made", True

    async def _report_progress(
        self, sink: EventSink, arguments: dict[str, Any]
    ) -> tuple[str, bool]:
        message = arguments.get("message")
        if not isinstance(message, str) or not message.strip():
            return "report_progress needs a message", True
        message = message.strip()[:500]
        if "run.progress.reported" in self.descriptor.optional_events:
            await self._send(sink, "run.progress.reported", {"message": message})
        else:
            # Not declared, so not sent as that event (rule 5); the run view still shows it.
            await self._log(sink, f"progress: {message}")
        return "reported", False

    def _platform_for(self, spec: EngineRunSpec) -> ToolsetPlatform:
        if self._platform is None:
            self._platform = self._build_platform(spec)
        return self._platform

    def _unsettled_item(self, content: Content) -> int | None:
        """The item of an identical effect whose outcome is **unknown**, or ``None``.

        The one place the third invariant is enforced: an effect that may already have happened is
        never made again, for the rest of the run and across boxes. A test takes this method away
        and watches its own check fail."""
        return self._effect_unsettled.get(content)

    def _effect_item(self, content: Content) -> tuple[int | None, str | None, str | None]:
        """For a toolset effect about to be sent: ``(item, ref, refusal)``. ``ref`` is set when an
        earlier box already made this effect (replay it); ``refusal`` when an identical one's
        outcome is unknown (never send it again); otherwise a new item."""
        if self._unsettled_item(content) is not None:
            return (
                None,
                None,
                "an identical earlier call's outcome is unknown; not made again",
            )
        if self._effect_replay.get(content):
            item, ref = self._effect_replay[content].pop(0)
            return item, ref, None
        item = self._effect_next
        self._effect_next += 1
        return item, None, None

    async def _send_effect(
        self,
        sink: EventSink,
        content: Content,
        item: int,
        send: Callable[[], Any],
        finish: Callable[[str], Awaitable[None]] | None = None,
    ) -> tuple[str | None, str | None]:
        """Send one toolset effect with its markers: ``(ref, error)``.

        The effect marker is written before the first call; the done marker once the outcome is
        known. An effect of two calls (``finish``: save an artifact is create, then upload) writes
        a **made** marker with what the first call created before the second is sent: from then
        on nothing that goes wrong means "nothing was made", so a failure of the second call
        leaves the effect unsettled with that ref, and it is never made again. Only a refusal of
        the first call, or a first call that never left the box, settles with nothing made. An
        unknown outcome writes no done marker and stays unsettled for the rest of the run, across
        boxes."""
        await self._mark(sink, effect_marker(item, content))
        self.effects_sent.append((content[0], item))
        try:
            made = await send()
        except Refused as refused:
            if refused.code in _STOP_CODES:
                raise
            await self._mark(sink, effect_done_marker(item, None))
            return None, f"the platform refused it: {refused.code}"
        except Unreachable as unreachable:
            if not unreachable.maybe_delivered:
                await self._mark(sink, effect_done_marker(item, None))
                return None, "the platform could not be reached; nothing was sent"
            self._effect_unsettled[content] = item
            return None, "the outcome is unknown; it was not sent again"
        ref = str(made)
        if finish is not None:
            await self._mark(sink, effect_made_marker(item, ref))
            try:
                await finish(ref)
            except (Refused, Unreachable) as failed:
                if isinstance(failed, Refused) and failed.code in _STOP_CODES:
                    raise
                self._effect_unsettled[content] = item
                return (
                    None,
                    f"{ref} was created but its content may not have arrived; not made again",
                )
        await self._mark(sink, effect_done_marker(item, ref))
        return ref, None

    async def _ask_human(
        self, sink: EventSink, spec: EngineRunSpec, arguments: dict[str, Any]
    ) -> tuple[str, bool]:
        question = arguments.get("question")
        if not isinstance(question, str) or not question.strip():
            return "ask_human needs a question", True
        raw_choices = arguments.get("choices") or []
        choices = [c for c in raw_choices if isinstance(c, str) and c.strip()][:20]
        content: Content = (_ASK_ID, 1, args_digest({"question": question, "choices": choices}))
        item, action_id, refusal = self._effect_item(content)
        if refusal is not None:
            return refusal, True
        assert item is not None
        platform = self._platform_for(spec)
        if action_id is None:
            answer_field: dict[str, Any] = {"type": "string", "minLength": 1}
            if choices:
                answer_field["enum"] = choices
            request = PendingActionCreate(
                # A question for a person, never an approval: M09 owns the one approval gate.
                kind=PENDING_ACTION_KIND,
                run_id=spec.run_id,
                step_id=spec.step_id,
                subject=self._mask.mask(question.strip()[:200]),
                description=self._mask.mask(question.strip()),
                form_schema={
                    "type": "object",
                    "properties": {"answer": answer_field},
                    "required": ["answer"],
                },
            )

            # Recorded as the engine's own (``MinimalEngine.created_actions``), so the check that
            # the engine creates no approval of its own reads what it actually created: a list
            # nothing ever fills cannot fail.
            self.created_actions.append(request)

            async def create() -> Any:
                return field_of(await platform.create_pending_action(request), "id")

            action_id, error = await self._send_effect(sink, content, item, create)
            if error is not None or action_id is None:
                return f"the question was not asked: {error}", True
        # The run waits in its own box: the CLI session stays alive while a person answers
        # (M09 *Waiting*, a coding CLI cannot resume).
        await self._log(sink, "waiting for a person to answer a question")
        answered = await platform.wait_for_answer(action_id)
        status = field_of(answered, "status")
        if status != "approved":
            return f"the person did not answer the question (status {status})", True
        values = field_of(answered, "form_values") or {}
        return json.dumps(values, ensure_ascii=False, sort_keys=True), False

    async def _save_artifact(
        self, sink: EventSink, spec: EngineRunSpec, arguments: dict[str, Any]
    ) -> tuple[str, bool]:
        relative = arguments.get("path")
        if not isinstance(relative, str) or not relative.strip():
            return "save_artifact needs a path", True
        workspace = Path(spec.workspace_path or ".").resolve()
        try:
            target = (workspace / relative).resolve(strict=True)
        except (OSError, RuntimeError):
            return "there is no such file in the workspace", True
        if not target.is_relative_to(workspace):
            return "the path is outside the workspace", True
        if not target.is_file():
            return "the path is not a file", True
        size = target.stat().st_size
        if size > MAX_ARTIFACT_BYTES:
            return f"the file is larger than {MAX_ARTIFACT_BYTES} bytes", True
        data = target.read_bytes()
        named = arguments.get("name")
        name = named.strip() if isinstance(named, str) and named.strip() else target.name
        name = name.replace("/", "_").replace("\\", "_")[:255]
        content_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
        sha = hashlib.sha256(data).hexdigest()
        content: Content = (_SAVE_ID, 1, args_digest({"name": name, "sha256": sha}))
        item, file_id, refusal = self._effect_item(content)
        if refusal is not None:
            return refusal, True
        assert item is not None
        if file_id is None:
            platform = self._platform_for(spec)

            async def create() -> str:
                return await platform.create_file(name, content_type, len(data))

            async def upload(created: str) -> None:
                await platform.upload_file(created, content_type, data)

            file_id, error = await self._send_effect(sink, content, item, create, upload)
            if error is not None or file_id is None:
                return f"the artifact was not saved: {error}", True
        if file_id not in self.files:
            self.files.append(file_id)
        return json.dumps({"file_id": file_id, "name": name, "size": len(data)}), False


def _text(parts: Any) -> str:
    return "\n\n".join(getattr(part, "text", "") for part in parts if getattr(part, "text", ""))


def _validated(text: str, schema: dict[str, Any]) -> tuple[Any, list[str]]:
    """The answer parsed as JSON and checked against the schema: ``(value, problems)``."""
    candidate = text.strip()
    if candidate.startswith("```"):
        candidate = candidate.strip("`")
        candidate = candidate.partition("\n")[2] if "\n" in candidate else candidate
    try:
        value = json.loads(candidate)
    except ValueError:
        return None, ["the answer is not JSON"]
    problems = schema_errors(value, schema)
    return value, problems
