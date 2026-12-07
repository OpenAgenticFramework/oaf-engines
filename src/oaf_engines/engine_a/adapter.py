# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``EngineA``: the first coding-agent CLI of design 6.6, run in the box and pointed at the broker.

One run is one non-interactive CLI session in the run's workspace (M07 *Engine A*):

1. **Refusals before anything starts.** A run whose provider route is not an API-key protocol this
   engine's descriptor lists is ``engine.provider_unsupported`` (Bedrock waits for the broker's
   SigV4, P3-5e; Vertex is refused in phase 3, Gaps 6). A run with no workspace, or pinning a tool
   this image cannot run, is ``engine.setting_unsupported``. No step is spent on either.
2. **The step gate** (``engine_a.gate``) is the CLI's base URL: every model call takes a step and
   is reported as ``run.llm_call.started`` *before* it is sent, and none is sent past
   ``max_steps``. The CLI's API key is a per-box token only the gate accepts; the gate alone holds
   the broker token.
3. **The platform toolset** (``engine_a.toolset``) is the CLI's one tool server: report progress,
   ask the human (a ``form`` pending action; the run waits in its own box), save an artifact (M18,
   owner ``run``), and the agent's pinned tools, which run exactly as the minimal engine runs them
   — write/act calls through M09's ledger, with their write markers.
4. **The CLI's stream** (``engine_a.stream_map``) becomes ``run.log.appended`` lines, masked.
5. **The outcome.** The CLI's final text is the answer (``Finished(output, files)``, the files being
   the artifacts it saved); an agent with an output schema gets its answer validated, with one
   repair turn in the same session (ADR 0001 rule 4); a CLI that ends without a result is
   ``engine.cli_exited``.

**Shared with the minimal engine, on purpose.** ``EngineA`` extends ``MinimalEngine`` and keeps its
event contract, its masking, its tool path through M09's ledger and its record of earlier boxes, so
the two engines cannot drift apart on the rules that matter most: no model call past ``max_steps``,
no write sent again after an unknown outcome, one approval gate that is M09's. What it replaces is
the turn itself.

**Earlier boxes count.** A lost box is started again by M09 (M09 *Phase 2 values*: up to
``max_attempts``) and the harness calls ``start``, so ``start`` reads the run's record first
(``harness.record``): the steps earlier boxes spent, the writes they made (with M09's ledger) and
the toolset effects they sent. The CLI starts the task again from the beginning, with what is left
of the budget; a write or an effect it asks for again is answered from the record, never sent twice.

**Measured by P3-6a** (M07 OQ 1, ``measurements/``). The descriptor declares the optional events the
engine supplies (``SUPPLIED_OPTIONAL_EVENTS``) and ``can_resume: false``: the CLI keeps its session
under ``HOME``, outside the workspace M10 snapshots, so a fresh box has nothing to continue, and
the CLI does not refuse a damaged or edited transcript, so carrying one would need a check the
engine holds outside the box. A waiting run keeps its box (M09 *Waiting*).
"""

import asyncio
import contextlib
import hashlib
import json
import mimetypes
import os
import secrets
import shutil
import sys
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
from oaf_kernel.providers import ProviderProtocol, ToolCallPart
from oaf_kernel.providers.structured import schema_errors
from pydantic import SecretStr

from oaf_engines.engine_a.cli import (
    CliInvocation,
    CliLauncher,
    CliProcess,
    build_argv,
    build_env,
    launch,
    write_tool_servers,
)
from oaf_engines.engine_a.gate import GateCall, ModelGate
from oaf_engines.engine_a.stream_map import Init, Log, Result, StreamMapper
from oaf_engines.engine_a.toolset import (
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
from oaf_engines.engine_a.toolset_server import SERVER_NAME
from oaf_engines.harness.record import (
    Content,
    RunRecord,
    effect_done_marker,
    effect_made_marker,
    effect_marker,
)
from oaf_engines.minimal.engine import IMAGE_DIGEST_UNSET, MinimalEngine, ModelCall, _summed
from oaf_engines.minimal.limits import StepBudget
from oaf_engines.minimal.prompt import build_system_turn, build_user_turn, empty_input_turn
from oaf_engines.minimal.provider import ProtocolUnresolved, route_for
from oaf_engines.minimal.tools import OfferedTool

__all__ = [
    "ENGINE_ID",
    "ENGINE_VERSION",
    "EXPECTED_KEY_SOURCE",
    "MAX_ARTIFACT_BYTES",
    "SUPPLIED_OPTIONAL_EVENTS",
    "SUPPORTED_PROTOCOLS",
    "EngineA",
]

#: The slug of the first CLI of design 6.6, fixed here (M07 section 1: ``engine_a.<cli>``).
ENGINE_ID = "engine_a.claude_code"
ENGINE_VERSION = "0.1.0"

#: Provider API keys over the provider's own protocol. Bedrock is an API credential too, but the
#: broker cannot sign SigV4 until P3-5e (ruling S0-6, the same reason the minimal engine leaves it
#: out); Vertex has no injection kind (phase 3 Gaps 6). A run on either is refused with
#: ``engine.provider_unsupported`` at publish and again here.
SUPPORTED_PROTOCOLS: frozenset[ProviderProtocol] = frozenset({"anthropic_messages"})

#: What the engine supplies, measured by P3-6a (M07 OQ 1; ``measurements/engine_a_events.py``):
#: ``run.llm_call.completed`` for every model call whose answer passed through the step gate,
#: ``run.progress.reported`` from the toolset's ``report_progress``, and ``run.tool_call.*`` for the
#: agent's pinned tools, which run through the toolset. The CLI's own tools (shell, file edits)
#: have no platform tool id or schema version, which those events carry, so they stay log lines.
SUPPLIED_OPTIONAL_EVENTS: frozenset[str] = frozenset(
    {
        "run.llm_call.completed",
        "run.progress.reported",
        "run.tool_call.started",
        "run.tool_call.completed",
    }
)

#: Where the CLI must say its API key came from: the API-key setting, which holds its per-box token.
#: Anything else is a login or a key helper, and the run is stopped.
EXPECTED_KEY_SOURCE = "ANTHROPIC_API_KEY"

#: The largest file ``save_artifact`` uploads.
MAX_ARTIFACT_BYTES = 100 * 1024 * 1024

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


def _new_workdir() -> Path:
    """The engine's own scratch directory: the CLI's ``HOME``, its tool-server file and the
    toolset socket. Under ``TMPDIR`` (the runner's ``/tmp`` tmpfs), never in the workspace."""
    return Path(tempfile.mkdtemp(prefix="oaf-engine-a-"))


class _CliRun:
    """What one CLI process said."""

    def __init__(self) -> None:
        self.init: Init | None = None
        self.result: Result | None = None
        self.exit_code: int | None = None
        self.stderr_tail = ""
        self.foreign_key_source: str | None = None


class EngineA(MinimalEngine):
    """M07's ``Engine`` for the coding CLI. See the module docstring."""

    def __init__(
        self,
        *,
        descriptor: EngineDescriptor | None = None,
        launcher: CliLauncher = launch,
        platform_factory: PlatformFactory = box_platform,
        gate_transport: httpx.AsyncBaseTransport | None = None,
        workdir_factory: WorkdirFactory = _new_workdir,
        box_env: Mapping[str, str] | None = None,
        python: str = sys.executable,
        **minimal: Any,
    ) -> None:
        super().__init__(descriptor=descriptor or self.default_descriptor(), **minimal)
        self._launch = launcher
        self._build_platform = platform_factory
        self._gate_transport = gate_transport
        self._new_workdir = workdir_factory
        self._box_env = box_env
        self._python = python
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

    # --- the descriptor -------------------------------------------------------------------------

    @classmethod
    def default_descriptor(
        cls,
        *,
        version: str = ENGINE_VERSION,
        image_digest: str = IMAGE_DIGEST_UNSET,
        optional_events: frozenset[str] | None = None,
        can_resume: bool = False,
    ) -> EngineDescriptor:
        """What ``descriptors/engines.json`` ships for ``engine_a.claude_code@0.1.0``: the optional
        events and ``can_resume: false`` as P3-6a measured them (module docstring); a workspace and
        no git checkout (git workspaces are phase 6); no agent settings."""
        return EngineDescriptor(
            engine_id=ENGINE_ID,
            version=version,
            image_digest=image_digest,
            optional_events=(
                SUPPLIED_OPTIONAL_EVENTS if optional_events is None else optional_events
            ),
            can_resume=can_resume,
            supported_settings=frozenset(),
            supported_provider_protocols=SUPPORTED_PROTOCOLS,
            needs_workspace=True,
            needs_git_checkout=False,
        )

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
            route = self._route(spec)
        except ApiError as refused:
            return await self._fail(sink, refused.code, self._refusal(refused))
        if spec.workspace_path is None:
            return await self._fail(
                sink,
                "engine.setting_unsupported",
                "engine A runs in a workspace and the run has none",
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
            on_step=lambda n: self._llm_started(sink, model, n),
            on_answered=lambda call: self._llm_answered(sink, model, call),
            cli_token=cli_token,
            broker_token=spec.broker_token,
            transport=self._gate_transport,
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
            servers = write_tool_servers(workdir, python=self._python, socket_path=toolset.path)
            system = build_system_turn(definition)
            prompt_file: Path | None = None
            if system is not None:
                prompt_file = workdir / "system-prompt.txt"
                prompt_file.write_text(_text(system.parts), "utf-8")
            env = build_env(
                gate_url=gate.url,
                cli_token=cli_token,
                model=model.model_name,
                home=home,
                max_tokens=definition.model.max_tokens,
                box_env=self._box_env if self._box_env is not None else os.environ,
            )
            session_id = str(uuid.uuid4())

            def invocation(stdin: str, *, resume: bool) -> CliInvocation:
                return CliInvocation(
                    argv=build_argv(
                        model=model.model_name,
                        tool_servers=servers,
                        system_prompt_file=prompt_file,
                        session_id=session_id,
                        resume=resume,
                    ),
                    env=env,
                    cwd=spec.workspace_path or ".",
                    stdin=stdin,
                )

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

    def _route(self, spec: EngineRunSpec) -> BoxRoute:
        """The run's provider route, refused unless its protocol is one this descriptor lists."""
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
        return route

    @staticmethod
    def _refusal(refused: ApiError) -> str:
        reason = refused.details.get("reason") if refused.details else None
        protocol = refused.details.get("protocol") if refused.details else None
        if protocol:
            return f"engine A cannot use a provider that speaks {protocol}"
        return f"engine A cannot use this provider: {reason or refused.code}"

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
        if run.result is None:
            if run.stderr_tail.strip():
                await self._log(sink, "coding agent stderr: " + run.stderr_tail.strip()[-2000:])
            return await self._fail(
                sink,
                "engine.cli_exited",
                f"the coding agent stopped (exit {run.exit_code}) without a result",
            )
        if not run.result.ok:
            failed = [call for call in gate.calls if not call.ok]
            if failed and gate.calls and not gate.calls[-1].ok:
                if spec.definition.model.fallback and not budget.allows():
                    # As the minimal engine: a fallback would be a model call of its own, and with
                    # no step left it is never made. Engine A makes no fallback call at all (the
                    # CLI session is pinned to one model), so with steps left the failure stands.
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
        process = await self._launch(invocation)
        self._process = process
        try:
            mapper = StreamMapper()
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
        if init.api_key_source is not None and init.api_key_source != EXPECTED_KEY_SOURCE:
            run.foreign_key_source = init.api_key_source
            if self._process is not None:
                await self._process.kill()
            return
        state = init.tool_servers.get(SERVER_NAME, "missing")
        await self._log(
            sink, f"the coding agent started: model {init.model}, platform toolset {state}"
        )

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

    def _effect_item(self, content: Content) -> tuple[int | None, str | None, str | None]:
        """For a toolset effect about to be sent: ``(item, ref, refusal)``. ``ref`` is set when an
        earlier box already made this effect (replay it); ``refusal`` when an identical one's
        outcome is unknown (never send it again); otherwise a new item."""
        if content in self._effect_unsettled:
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
                kind="form",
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

            async def create() -> Any:
                return field_of(await platform.create_pending_action(request), "id")

            action_id, error = await self._send_effect(sink, content, item, create)
            if error is not None or action_id is None:
                return f"the question was not asked: {error}", True
        # The run waits in its own box: the CLI session stays alive while a person answers
        # (M09 *Waiting*, engine A cannot resume).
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
