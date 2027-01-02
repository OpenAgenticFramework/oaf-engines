# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``MinimalEngine``: the platform's own loop over any configured provider.

S7 gave it one turn: a system turn from the published prompt and guidelines, a user turn from the
run's input, one ``chat`` call through the run's broker route, and the answer reported as
``run.output.produced``. S17 (slice 2, M07 *The minimal engine in slice 2*) makes that turn a
**tool loop** and gives the run a **git checkout**:

* **The checkout.** When the spec carries one, the repository is cloned through the broker's
  ``github_git`` route and the run's branch checked out before the first model call
  (``oaf_engines.harness.checkout``); a failure is ``failed(git.checkout_failed)`` and no turn is
  taken.
* **The loop.** The agent's pinned tools are offered as ``ToolSpec``s; each tool call the model
  makes runs through the in-box tool library (``ToolRunner.execute``) and goes back as a tool
  result, until the model answers in text or ``max_steps`` model calls have been made
  (``limit_reached(max_steps)``; 20 when the agent sets none). A failed call goes back to the agent
  (rule 3). Every call is reported as ``run.tool_call.completed``, the first untrusted result as
  ``run.input.marked_untrusted`` (rule 7), and a pull request opened by ``git.open_pull_request``
  lands in ``run.output.produced`` as ``data.pull_request``.
* **No ledger and no approval** (S10-5): write/act calls do not call ``beginOperation``, so
  ``ledger_calls`` stays empty. The ledger, approvals, memory, knowledge, child agents, fallback,
  structured output, streaming and long-lived input stay with P3-5 and P3-5a.

P3-5a (oaf-engines#2) adds the rest of M07 *The minimal engine*: **memory** through the run's
binding (``minimal.memory``: loaded at start, each turn appended with its tool calls and results);
**knowledge** searched each turn (``minimal.knowledge``); **agents used as tools** as awaited child
runs (``minimal.children``); **fallback** as a separate recorded call (``minimal.fallback``);
**long-lived input**, one queued input at a time in ``seq`` order with ``run.input.accepted``
before work; and on ``resume``, the snapshot's workspace in front of the first turn. The platform
calls go through ``harness.services``.

S34 (slices 3 and 4, M07 *The minimal engine in slices 3 and 4*, ``minimal@0.3.0``) adds two things
and changes nothing else: the run's **preloaded conversation** (``EngineRunSpec.conversation``,
filled and capped by M9) is sent between the system turn and the new user turn, as
``[system, *conversation, user]``; and the image's tool library offers the reviewer's two tools,
``github.get_pull_request_files`` and ``github.post_pull_request_review``, when the agent pins them.
The engine still reads and writes no thread itself (that is P3-5).

P4-8b (oaf-engines#5) runs the **meta assistant**: a run whose memory binding is
``assistant_conversation`` offers only the pins of the signed ``oaf/assistant`` package (oaf-box's
``assistant_tool_runner`` verifies the mount and the installed code before any model call), keeps
its memory in the conversation (``listAssistantTurns`` / ``appendAssistantTurns``), and forwards the
executor's one line per public call through the sink instead of reporting a pair of its own.

What it keeps, and why each is here rather than in the ticket that will grow it:

* **The event contract** (M07 section 2 rule 1). ``run.engine.started`` first, exactly one of
  ``run.engine.finished`` or ``run.engine.failed`` last, and an optional event only when the
  descriptor declares it — the descriptor the engine was handed, not a set of its own, because a
  descriptor is a contract and the UI shows what it promises (6.6).
* **No secret in an event or a log line** (section 2 rule 6, ADR 0016 point 9). Both tokens go into
  the kernel's real ``MaskingFilter`` before the first event, and every payload leaves through one
  method that masks it. The kernel measured that masking only log lines left three other paths —
  an answer echoed from the model, a failure message, and a payload built from either.
* **A failure is returned, never raised** (section 2). Every provider failure becomes
  ``Failed``; the one thing that *does* leave ``start`` is a refusal from the sink, because a box
  whose claim is stale must stop rather than go on reporting (C43).
* **No silent model switch** (ADR 0001 rule 6, design 6.4). It calls the pinned model and nothing
  else, and falls back only when the frozen definition lists a fallback, as a separate recorded
  call (P3-5a, ``minimal.fallback``); an engine that quietly tried
  the next model would make the frozen definition a suggestion.

**The one thing it cannot work out for itself: the provider's wire protocol.** ``FrozenAgent``
names a provider and a model, and M04's ``getProvider`` is not readable by a run credential, so the
protocol comes in on the run's broker route (``BoxRoute.protocol``, oaf-kernel v0.5.0).
``protocol_for`` defaults to ``oaf_engines.minimal.provider.protocol_from_spec``, which reads it; a
route that carries none is reported as ``engine.provider_unsupported`` rather than guessed. A guess
is the dangerous answer: an OpenAI-shaped body sent to an Anthropic route is a wrong-protocol
request made with the broker's real key.
"""

import asyncio
import json
import re
import time
import urllib.parse
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import pydantic
from oaf_box.agent.client import args_digest
from oaf_box.assistant_tools._api import STEPS as ASSISTANT_STEPS
from oaf_box.library.runner import SAVE_ARTIFACT, _platform_package
from oaf_kernel.contracts.m05_tools import (
    OUTCOME_UNKNOWN,
    ToolDescriptor,
    ToolError,
    ToolResult,
    ToolRunner,
)
from oaf_kernel.contracts.m06_agents import AgentVersionRef, LimitName, ModelChoice
from oaf_kernel.contracts.m07_engines import (
    BROKER_LIMIT_CODES,
    ENGINE_SPEC_VERSION,
    ERROR_CODES,
    STARTED_EVENT,
    UNKNOWN_USAGE,
    BoxRoute,
    EngineDescriptor,
    EngineEvent,
    EngineOutcome,
    EngineRunSpec,
    EventSink,
    Failed,
    Finished,
    InputSource,
    LimitReached,
    SnapshotRef,
    Stopped,
    StopReason,
    Usage,
)
from oaf_kernel.contracts.m09_orchestrator import (
    OperationIntent,
    ProposedCall,
    RunInput,
    StartRunRequest,
)
from oaf_kernel.errors import ApiError
from oaf_kernel.logmask import MaskingFilter
from oaf_kernel.providers import (
    ChatRequest,
    ChatResponse,
    LLMProvider,
    Message,
    ModelInfo,
    ProviderProtocol,
    TextPart,
    ToolCallPart,
    ToolResultPart,
)
from oaf_kernel.providers.registry import adapter_for
from oaf_kernel.providers.structured import run_structured

from oaf_engines import __version__
from oaf_engines.harness.bounded import (
    BOUNDED_EVENTS,
    EVENT_LIMIT_BYTES,
    RECORD_BUDGET_BYTES,
    event_bytes,
)
from oaf_engines.harness.bounded import bound as bound_event
from oaf_engines.harness.broker import harness_proxy, spec_broker
from oaf_engines.harness.checkout import CheckoutFailed, clone_checkout, head_sha
from oaf_engines.harness.ledger import LEDGER_UNREACHABLE, LedgerFactory, RunLedger, box_ledger
from oaf_engines.harness.output_files import (
    ANSWER_CONTENT_TYPE,
    ANSWER_FILE,
    DATA_CONTENT_TYPE,
    DATA_FILE,
    OutputFilesFactory,
    box_output_files,
)
from oaf_engines.harness.record import (
    LLM_CALL_STARTED,
    MARKER_FIELD,
    UNSETTLED_STATES,
    Content,
    Marker,
    PriorChild,
    PriorRead,
    PriorStoredCall,
    PriorWrite,
    RunRecord,
    child_marker,
    marker_payload,
    recover_run,
    stored_call_marker,
    write_marker,
)
from oaf_engines.harness.services import RunServices, ServicesFactory, box_services
from oaf_engines.minimal.children import child_request, child_result, child_spec, child_tools
from oaf_engines.minimal.fallback import attempts
from oaf_engines.minimal.knowledge import TEXT_ONLY_LINE, TOKEN_BUDGET, TOP_K, knowledge_block
from oaf_engines.minimal.ledger import (
    Completion,
    LedgerRecords,
    from_outside,
    stored_result,
    through_ledger,
)
from oaf_engines.minimal.limits import DEFAULT_MAX_STEPS, StepBudget
from oaf_engines.minimal.memory import (
    for_replay,
    for_storage,
    legacy_stored_call_id,
    stored_call_id,
)
from oaf_engines.minimal.prompt import (
    build_conversation_turns,
    build_system_turn,
    build_user_turn,
    empty_input_turn,
)
from oaf_engines.minimal.provider import ProtocolUnresolved, protocol_from_spec, route_for
from oaf_engines.minimal.tools import (
    ASSISTANT_PACKAGE,
    REGISTERED_TOOLS,
    WORKING_TREE_TOOL_IDS,
    AssistantRunnerFactory,
    McpDescriptorFetcher,
    OfferedTool,
    PackagePreparer,
    ToolRunnerFactory,
    ToolsUnavailable,
    assistant_runner,
    box_runner,
    fetch_mcp_descriptors,
    fetch_openapi_descriptors,
    is_mcp_pin,
    is_openapi_pin,
    offered_tools,
    prepare_packages,
    result_content,
    run_tool,
    unknown_tool_result,
)
from oaf_engines.minimal.turn_guard import CARD_TOOLS, TurnGuard

__all__ = [
    "DEFAULT_MAX_STEPS",
    "ENGINE_ID",
    "CheckoutStep",
    "MinimalEngine",
    "ModelCall",
    "ProviderFactory",
    "SPEND_REFUSED",
]

#: The engine id its descriptor is published under (M07 section 1).
ENGINE_ID = "minimal"

#: The optional events this engine can supply **if** a descriptor declares them. The descriptor
#: is what decides (6.6): the engine honours the one it was handed rather than a set of its own.
SUPPLIED_OPTIONAL_EVENTS: frozenset[str] = frozenset(
    {
        "run.llm_call.completed",
        "run.progress.reported",
        "run.tool_call.started",
        "run.tool_call.completed",
    }
)

#: What the shipped descriptor declares. M07 *The minimal engine (phase 3)*: it "supplies every
#: optional event", so from ``minimal@0.4.0`` (P3-5) it declares all four. The earlier versions
#: keep what they declared (rule 10), and the file says so per version.
DECLARED_OPTIONAL_EVENTS: frozenset[str] = SUPPLIED_OPTIONAL_EVENTS

#: The agent settings this engine understands (S10-4): ``git: {connection_id, base_ref}``. M9 reads
#: it and turns it into the spec's routes, workspace and checkout; the engine reads only those.
#: ``validate_settings`` refuses any other setting at publish rather than letting a box discover it.
#: S34 (``minimal@0.3.0``) adds ``memory.conversation``: M9 preloads the thread's prior turns into
#: ``EngineRunSpec.conversation`` and the engine renders them, so M06's publish admits conversation
#: memory on this version and later. ``minimal@0.5.0`` adds ``reasoning_strategy``: the engine has
#: always sent ``ModelSettings.reasoning_strategy`` as ``ChatRequest.reasoning``, and declaring it
#: is what lets M06's publish admit an agent that sets one (oaf-engines#34). Which modes a model
#: takes is M04's model table, not this engine's.
SUPPORTED_SETTINGS: frozenset[str] = frozenset({"git", "memory.conversation", "reasoning_strategy"})

#: The three wire protocols of the slice. ``bedrock_converse`` waits for P3-5e's SigV4 (S0-6) and
#: Vertex needs an injection kind that does not exist (phase 3 Gaps 6), so neither is declared:
#: ``validate_settings`` refuses an agent on such a provider at publish with
#: ``engine.provider_unsupported``.
SUPPORTED_PROTOCOLS: frozenset[ProviderProtocol] = frozenset(
    {"openai_chat", "anthropic_messages", "gemini"}
)

#: What the descriptor ships until the images workflow writes the built image's digest into it.
#: Unmistakably not a digest: a plausible-looking 64 hex zeroes would be pulled, fail far from
#: here, and look like a registry problem.
IMAGE_DIGEST_UNSET = "sha256:unset-written-by-the-images-workflow"

ProviderFactory = Callable[..., LLMProvider]

#: Makes the run's checkout before the first turn; raises ``CheckoutFailed``.
CheckoutStep = Callable[[EngineRunSpec], Awaitable[None]]


def _kind_option(route: BoxRoute, protocol: str) -> dict[str, str]:
    """The route's provider kind, for the one kernel adapter that acts on it: on a route to OpenAI
    itself, a call chat completions refuses for its tools goes to the Responses API
    (oaf-engines#87). Said only when the route names one, so a factory that takes no options is
    called as before."""
    if protocol == "openai_chat" and route.provider_kind is not None:
        return {"provider_kind": route.provider_kind}
    return {}


async def _clone(spec: EngineRunSpec) -> None:
    """The default ``CheckoutStep``: ``clone_checkout`` off the event loop."""
    if spec.checkout is None:
        return
    try:
        access = harness_proxy(spec_broker(spec))
    except ValueError:
        raise CheckoutFailed("the run's routes are not all on one broker") from None
    await asyncio.to_thread(
        clone_checkout,
        spec.checkout,
        workspace_path=spec.workspace_path,
        broker_token=spec.broker_token,
        broker_access=access,
    )


async def _head_sha(spec: EngineRunSpec) -> str | None:
    if spec.checkout is None:
        return None
    return await asyncio.to_thread(head_sha, spec.checkout, workspace_path=spec.workspace_path)


#: The kernel's own refusals from ``adapter_for``, as the M07 code each one means. Both say the
#: run's provider cannot be called at all, which is what ``engine.provider_unsupported`` is for.
#: The broker's refusal of a model call over the run's ``max_spend`` (oaf-runner#73, ADR 0001
#: rule 7). Not a failure: the run ends ``limit_reached(max_spend)``, as it does at ``max_steps``.
SPEND_REFUSED = "broker.max_spend_reached"

#: The broker's refusal of the provider's **address** (M10 section 3): the name did not resolve, or
#: no address it resolved to may be reached. It is made before anything is sent, so nothing was
#: spent and the model saw nothing. A name that resolved a moment ago can fail one lookup, and one
#: such refusal ended a whole assistant conversation (OpenAgenticFramework#704), so the call is made
#: once more after ``REFUSED_RETRY_S``. Only this code: a provider's own 401 or 403
#: (``provider.key_rejected``) and every other broker refusal is the same answer the second time.
ADDRESS_REFUSED = "broker.upstream_refused"
REFUSED_RETRY_S = 2.0

_PROVIDER_CODES: dict[str, str] = {
    "provider.kind_unsupported": "engine.provider_unsupported",
    "provider.base_url_required": "engine.provider_unsupported",
}

#: The shortest value ``MaskingFilter`` will mask (its ``MIN_LENGTH``). A span shorter than this
#: would match ordinary text, so the filter refuses it rather than pretend to hide it.
MIN_MASKABLE_LENGTH = 4


class UnmaskableSecret(RuntimeError):
    """A token too short for the masking filter, so nothing could keep it out of an event.

    Carries the field's name and never its value.
    """


#: The provider's words for a model that takes no forced tool call: ``tool_choice`` naming the
#: ``tool`` and/or ``any`` type as not supported, quoted either way.
_FORCED_TOOL_UNSUPPORTED = re.compile(
    r"tool_choice\b.*\btype ['\"]?(?:tool|any)['\"]?(?: (?:and|or) ['\"]?(?:tool|any)['\"]?)?"
    r" (?:is|are) not supported",
    re.IGNORECASE,
)


def _forced_tool_refused(refused: ApiError) -> bool:
    """Whether the provider refused the request because the model takes no forced tool call: a
    400 whose own words say a forced ``tool_choice`` type is not supported (Anthropic's Sonnet 5.5,
    Opus 5.5 and Fable 5.1 and later answer ``tool_choice: type 'tool' and 'any' are not supported
    for this model.``, OpenAgenticFramework#628). Only ``request.validation`` from the provider
    qualifies. Any other ``tool_choice`` fault (an unknown tool name) is not this, and neither is
    a refusal by the broker."""
    if refused.code != "request.validation":
        return False
    details = refused.details if isinstance(refused.details, dict) else {}
    said = details.get("provider_message")
    if details.get("provider_status") != 400 or not isinstance(said, str):
        return False
    return _FORCED_TOOL_UNSUPPORTED.search(" ".join(said.split())) is not None


class _NoStepLeft(Exception):
    """A structured repair turn the step budget has no room for."""


@dataclass(frozen=True)
class ModelCall:
    """One call to a model, as the engine made it: which model, whose fallback it was, and whether
    it answered. Failed calls are recorded too: a step is spent either way."""

    model: str
    fallback_of: str | None = None
    ok: bool = True


#: M09's refusal when a recorded intent would be rewritten: the index is held by another call.
INTENT_MISMATCH = "run_operation.intent_mismatch"
#: M15's answer once an assistant conversation has ended (a completed onboarding), relayed by M9's
#: gate on every later ``beginOperation`` of the run (oaf-engines#99).
CONVERSATION_CLOSED = "assistant.conversation_closed"
CONVERSATION_CLOSED_LINE = (
    "This conversation has ended, so nothing more can be changed from it. Answer the person "
    "without calling another tool."
)
#: What the model is told when M9's ledger could not be reached for one write
#: (OpenAgenticFramework#627). The call may or may not have been recorded or made, so the model
#: must read the state before proposing it again.
LEDGER_UNREACHABLE_LINE = (
    "the outcome is unknown: the platform may have saved this; check before retrying "
    "(read the target or its pending actions first)"
)


#: Every ``LedgerState`` this release knows. A row in any other state is unreadable rather than
#: assumed settled -- assuming settled would hand back a stored result for a call that never ran.
_LEDGER_STATES = frozenset({"intended", "succeeded", "failed", "outcome_unknown", "reconciled"})

#: The assistant tools whose call asks a person something (``createPendingAction``): the publish and
#: test-run requests and the connection setup. Creating the question puts the run in ``waiting``,
#: and a waiting run has its box stopped -- before the turn that made the call reaches memory. Read
#: from the box's own step map, so a request tool added there is covered here without a second list.
ASKING_TOOLS = frozenset(
    tool
    for tool, operation in ASSISTANT_STEPS.items()
    if tool.count(".") == 1 and operation == "createPendingAction"
)

#: The assistant tools that make a new thing. Two approved identical calls make it twice, so a
#: leftover one is answered with the earlier call's result instead of run
#: (``_finish_unanswered_calls``).
CREATE_TOOLS = frozenset({"agents.create", "workflows.create"})

#: How many pages of a run's operations to read before refusing. A run with more items than this
#: is not one this engine can resume correctly, and saying so beats a silent partial answer.
_LEDGER_PAGE_LIMIT = 64

#: The least room worth a preview of an answer stored as a file: below it ``answer`` carries only
#: the line naming the file (OpenAgenticFramework#759).
_SHORTEST_PREVIEW = 256
#: Room kept for a marker's ``line`` when deciding whether an asking call's stored-call marker can
#: be written at all: the line is text for a person and is cut to fit, never the marker itself.
_MARKER_LINE_ROOM = 256
#: Stands in for the ledger key M09 has not yet answered, when an asking call's marker is measured
#: before ``beginOperation``. Longer than any key M09 issues, so the measure is never short.
_KEY_STAND_IN = "k" * 200
#: What a write's input is shortened to when its stored-call marker cannot hold it whole. The next
#: box shows it to the model, so it is a reminder of the call, not a copy of a large document.
_CUT_INPUT_BYTES = 8_192

#: Follows the calls an earlier box made, in the first request of a retaken turn.
_MADE_BEFORE = Message(
    role="user",
    parts=[
        TextPart(
            text=(
                "[The run was restarted. The calls above were already made for this message. "
                "Go on from their results and do not make them again.]"
            )
        )
    ],
)


#: The result of a write the box was stopped in, when no exact copy of the call is left to ask
#: M09 about.
_STOPPED_IN_CALL = (
    "the run was stopped during this call, so it may or may not have been made: check before "
    "making it again"
)


def _has_result(history: Sequence[Message], call_id: str) -> bool:
    return any(
        isinstance(part, ToolResultPart) and part.tool_call_id == call_id
        for message in history
        for part in message.parts
    )


def _answered_turn(
    own: Message | None, queued: RunInput, answers: Mapping[int, str]
) -> list[Message]:
    """An input an earlier box answered, as the turn it was: what was asked (with the run's own
    input ``own``, which went with the first) and what was answered."""
    said = build_user_turn(dict(queued.payload or {}))
    parts = [*(own.parts if own is not None else ()), *(said.parts if said else ())]
    if not parts:
        return []
    answered = answers.get(queued.seq) or "[Answered earlier; the answer was not kept as text.]"
    return [
        Message(role="user", parts=parts),
        Message(role="assistant", parts=[TextPart(text=answered)]),
    ]


def _row_content(row: Mapping[str, Any]) -> Content | None:
    """A ledger row as the record's own ``Content``, or ``None`` if it cannot be read.

    The same triple a write marker carries -- tool id, schema version, args digest -- so a row and
    a marker teach this box the same thing and the matching is one comparison, not two.
    """
    pin = row.get("tool")
    digest = row.get("args_digest")
    if not isinstance(pin, Mapping) or type(digest) is not str:
        return None
    tool_id, version = pin.get("tool_id"), pin.get("schema_version")
    if type(tool_id) is not str or type(version) is not int:
        return None
    return (tool_id, version, digest)


#: Detail keys a model-call failure may carry onto a customer-visible run. Each one admitted needs
#: a reason of its own: a failure's details are not this box's text.
#:
#: ``keyword`` and ``at`` arrive from ``check_schema`` (oaf-kernel#258) and are handled unlike the
#: rest. ``keyword`` comes from a closed vocabulary. ``at`` is a PATH whose segments are
#: author-chosen, so it is rewritten rather than repeated -- that module says of its own details
#: "this is not a sanitiser and must not be read as one", and deciding it here is what it asks for.
#:
#: ``header`` arrives from the kernel's internal RPC, which answers 400 ``request.validation`` with
#: ``details={"header": <name>}`` for a missing ``Idempotency-Key`` on a mutating operation or an
#: unparseable ``OAF-Deadline``. **It was the fault this allowlist caused.** A box's model step
#: failed three times on a live assistant build with `the model call failed: request.validation`
#: and nothing after it, because this set admitted only ``check_schema``'s keys and silently
#: dropped every other producer of that code. Three sessions across three repositories spent a
#: night narrowing toward an invalid schema that was never there; the absence of ``field=schema``
#: was the evidence, and nobody could read it because the line said nothing at all.
_ALLOWED_DETAIL = frozenset({"field", "reason", "keyword", "header"})


#: Keywords whose children are **author-chosen keys**. A segment after one of these is a name its
#: author wrote, whatever it looks like, and is always replaced.
_KEY_PARENTS = frozenset(
    {
        "properties",
        "patternProperties",
        "dependentSchemas",
        "dependentRequired",
        "$defs",
        "definitions",
    }
)

#: Keywords whose children are **positions**. An index is a number nobody chose, so it is kept.
_INDEX_PARENTS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems", "required", "enum", "items"})


@lru_cache(maxsize=1)
def _schema_keywords() -> frozenset[str]:
    """Keywords this release prints verbatim as structure.

    **Not the metaschema vocabulary**, and the difference is worth stating:
    ``Draft202012Validator.VALIDATORS`` is the set of validation *handlers*, so annotations like
    ``title``, ``$id`` and ``minContains`` are absent. A fault at one of those reduces to
    ``<redacted>`` -- less informative than it could be, and the safe direction.
    """
    # No stubs ship for jsonschema. It is already in this process -- the kernel's ``check_schema``
    # validates with the same class -- so this is the authoritative vocabulary rather than a list
    # typed here that would drift from the validator doing the refusing.
    from jsonschema.validators import (  # type: ignore[import-untyped]
        Draft202012Validator,
    )

    return frozenset(str(k) for k in Draft202012Validator.VALIDATORS) | _KEY_PARENTS


def _schema_path(at: str) -> str | None:
    """``at`` with its author-chosen segments replaced, or ``None`` if it cannot be read.

    **The structure is the actionable part and the names are not ours.** ``check_schema`` reports a
    path through the schema's own keys, so ``{"properties": {"SECRET": {"type": 1}}}`` arrives as
    ``properties/SECRET/type``. Naming ``SECRET`` on a customer-visible run repeats a string this
    box did not write -- the fault a review round found in the refusal path -- and withholding the
    whole path loses the one thing that makes the refusal actionable.

    **Classified by the PARENT keyword, not by the segment's own text**, and a review round is why.
    I first kept any segment that ``isdigit()``, reasoning that an index is a number nobody chose.
    JSON object keys may also be numeric, so a property named ``4111111111111111`` went onto the
    run verbatim -- reproduced against the merged kernel, under the length cap, in ``properties``,
    ``patternProperties`` and ``$defs`` alike. ``patternProperties`` keys are author-written
    regexes, which is worse again.

    **The placeholder is ``<redacted>`` and not ``<name>`` (oaf-box#112).** Measured on a live
    assistant build: a real path of ``properties/required`` rendered ``at=properties/<name>``, and
    the reader -- the meta assistant, explaining the failure to an operator -- took ``<name>`` for a
    property *called* ``name`` and sent them looking for a field that existed nowhere in the task,
    the schema or the answer. A human reads it the same way, because ``<name>`` is indistinguishable
    from a key somebody named ``name``. A placeholder has to be unmistakably a placeholder; what was
    removed is a key, and saying so is what the old word tried and failed to do.

    The parent is already in the string, so it decides:

    * after ``properties``, ``$defs`` and the rest of ``_KEY_PARENTS`` -- an author's key, always
      ``<redacted>``, numeric or not;
    * after ``allOf``, ``prefixItems`` and the rest of ``_INDEX_PARENTS`` -- a position, kept when
      it is digits and ``<redacted>`` when it is not;
    * otherwise a keyword if this release names it, else ``<redacted>``.

    ``_NEVER_SAID`` is applied to every surviving segment too. The vocabulary check does that work
    in practice -- ``api_key`` is no keyword -- but both protections failed together on the numeric
    case, so neither is left to stand alone.

    The kernel flattens this into a ``/``-joined string, which is what destroyed the
    key-versus-index distinction being reconstructed here. A structured path carrying each segment's
    role is the better shape; it is not taken now because it is another kernel change mid-build.
    """
    if at == "(root)":
        return at
    parts = at.split("/")
    out: list[str] = []
    for index, part in enumerate(parts):
        if not part:
            return None
        parent = parts[index - 1] if index else None
        if parent in _KEY_PARENTS:
            out.append("<redacted>")
        elif parent in _INDEX_PARENTS:
            out.append(part if part.isdigit() else "<redacted>")
        elif part in _schema_keywords() and part not in _NEVER_SAID:
            out.append(part)
        else:
            out.append("<redacted>")
    return "/".join(out) if out else None


#: Values a reason may never carry, whatever set they arrive in. ``credential`` names the
#: secret-bearing field; a set this engine reads from another module could grow to include it, and
#: this is the backstop for that (``test_no_excluded_value_is_reachable`` proves it bites).
_NEVER_SAID = frozenset({"credential", "credential_hash", "key", "api_key", "secret", "token"})

#: The cross-cutting ``request.*`` codes, which no contract's ``ERROR_CODES`` carries -- they are
#: literals in ``oaf_kernel.errors`` and its helpers. Read from the installed kernel when this was
#: written, and ``test_every_request_code_is_listed`` re-reads them, so a new one fails rather than
#: being silently withheld.
_REQUEST_CODES = frozenset(
    {
        "request.bad_cursor",
        "request.bad_id",
        "request.http_error",
        "request.idempotency_mismatch",
        "request.method_not_allowed",
        "request.not_found",
        "request.too_large",
        "request.validation",
    }
)

#: The longest failure line a run carries. 240 until oaf-engines#93: a provider's validation
#: message is about 130 characters on its own, and the code, status and provider status before it
#: took the rest, so the field the provider named was the part cut off.
_REASON_MAX = 480

#: A last shape check on a code this release *does* declare, so "one line" is true rather than
#: hoped for. ``fullmatch`` and ``\Z``: ``$`` matches before a final newline, which a review round
#: found -- ``"request.validation\n"`` passed a ``match`` with ``$`` and put a second line on a run.
_SAFE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.]{0,79}\Z")
#: A header name carries hyphens, which ``_SAFE_NAME`` forbids -- so ``OAF-Deadline`` and
#: ``Idempotency-Key`` would both be dropped by the shape check even once the closed set admits
#: them. The closed set is the real guarantee here; this is the same belt-and-braces check in the
#: shape a header actually has.
_SAFE_HEADER = re.compile(r"[A-Za-z][A-Za-z0-9-]{0,63}\Z")
#: At most this many field paths on one line; the rest are counted.
_MAX_LOCS = 6
#: The HTTP statuses this platform answers with, so a status is admitted from a closed set like
#: everything else on this line rather than printed because it happens to be an int.
_KNOWN_STATUSES = frozenset(
    {400, 401, 402, 403, 404, 409, 410, 412, 413, 422, 429, 500, 502, 503, 504}
)

#: Field names a model-call failure may name on a customer-visible run.
#:
#: **Enumerated, with a reason for each, and one deliberate exclusion.** The kernel's provider
#: adapters raise ``details={"field": ...}`` with exactly three values today -- read from the
#: installed package, not guessed (``tests/minimal/test_llm_reason.py`` fails if a release adds a
#: fourth):
#:
#: * ``schema`` -- an invalid JSON Schema, refused locally before any provider is called. This is
#:   the one that cost a day: three live assistant builds failed `request.validation` and said no
#:   more, so the failure read as the provider rejecting us (oaf-api#572).
#: * ``base_url`` -- a provider address that could not be used. Operational and safe to name.
#: * ``credential`` -- **NOT admitted.** It names the secret-bearing field, and narrowing exactly
#:   this away is why ``_known_fields`` reads declared models rather than ``vars()``
#:   (oaf-engines#39, which found ``credential`` and ``credential_hash`` in the broad set).
_LLM_FIELDS = frozenset({"schema", "base_url"})


@lru_cache(maxsize=1)
def _known_codes() -> frozenset[str]:
    """Every code this release declares: all contract tables, plus the ``request.*`` family.

    Derived from the installed contracts rather than typed out, so a release that adds a code needs
    no edit here -- and the one family that is not in a table is listed above with a drift control.
    """
    import importlib
    import pkgutil

    import oaf_kernel.contracts as contracts

    codes: set[str] = set(_REQUEST_CODES)
    for found in pkgutil.iter_modules(contracts.__path__):
        try:
            module = importlib.import_module(f"oaf_kernel.contracts.{found.name}")
        except Exception:  # noqa: BLE001 - a contract this release cannot import declares nothing
            continue
        table = getattr(module, "ERROR_CODES", None)
        if isinstance(table, Mapping):
            codes |= {c for c in table if type(c) is str}
    return frozenset(codes)


@lru_cache(maxsize=1)
def _contract_fields() -> frozenset[str]:
    """Every field name the kernel's contract models declare.

    Derived by walking the contract modules, not written out here, for the reason
    ``_internal_headers`` gives: a copy is a second declaration and the copy is what goes stale.
    """
    import importlib
    import pkgutil

    import pydantic
    from oaf_kernel import contracts

    names: set[str] = set()
    for found in pkgutil.iter_modules(contracts.__path__):
        try:
            module = importlib.import_module(f"oaf_kernel.contracts.{found.name}")
        except Exception:  # noqa: BLE001 - a module that will not import declares nothing here
            continue
        for obj in vars(module).values():
            if isinstance(obj, type) and issubclass(obj, pydantic.BaseModel):
                names |= set(obj.model_fields)
    return frozenset(names)


def _error_locs(details: Mapping[str, object]) -> tuple[tuple[str, ...], int, int]:
    """The field paths a validation refusal names, how many could not be read, and how many were
    read but not shown.

    **Three numbers, because a path it read is not an entry it failed to read.** Folding the cap
    into the unreadable count says the thirteenth readable path was unreadable, which is a false
    statement about the refusal -- the same fault a round caught in oaf-box#53 earlier today and
    which was reintroduced here.

    **The segments are classified, unlike the same read in a box.** A box prints a request-body
    ``loc`` verbatim because those are our own contract field names; here the rule has to be the
    one this module already applies to ``at``, because a body ``loc`` is not always ours. An
    undeclared field answers ``extra_forbidden`` at ``body/<the name the model invented>``, and a
    name a model wrote is exactly what this module rewrites everywhere else. So a segment is
    repeated only if the contracts declare it, and an index is kept because a number names no one.

    ``loc`` only, never an entry's ``msg``, ``input`` or ``ctx``: pydantic renders the offending
    value into ``msg`` and ``input`` IS the value.

    **Nothing here may raise.** It runs while reporting a failure, so an exception would replace
    the real one with this code's. ``details`` and everything under it arrive from elsewhere: a
    list SUBCLASS passes the type check and can still raise from ``__len__`` or ``__getitem__``,
    which is outside any per-entry guard, so the whole read is wrapped as well.
    """
    paths: list[str] = []
    unreadable = 0
    hidden = 0
    try:
        try:
            entries = details.get("errors")
        except Exception:  # noqa: BLE001 - a mapping that raises tells us nothing
            return (), 1, 0
        if not isinstance(entries, list):
            return (), 0, 0
        for entry in list(entries)[:_MAX_LOCS]:
            try:
                loc = entry.get("loc") if isinstance(entry, Mapping) else None
                if isinstance(loc, (str, bytes)) or not isinstance(loc, (list, tuple)) or not loc:
                    unreadable += 1
                    continue
                parts = list(loc)
                said: list[str] = []
                for part in parts:
                    if type(part) is int and not isinstance(part, bool):
                        text = str(part)
                        if len(text) > 6:
                            said = []
                            break
                        said.append(text)
                    elif type(part) is str and part and part not in _NEVER_SAID:
                        said.append(part if part in _contract_fields() else "<redacted>")
                    else:
                        said = []
                        break
                if len(said) != len(parts):
                    unreadable += 1
                    continue
                path = "/".join(said)
                if len(path) <= 120:
                    paths.append(path)
                else:
                    unreadable += 1
            except Exception:  # noqa: BLE001 - one bad entry costs one entry
                unreadable += 1
        extra = len(entries) - _MAX_LOCS
        if extra > 0:
            hidden = extra
    except Exception:  # noqa: BLE001 - a hostile container must not become the failure
        return tuple(paths), unreadable, hidden
    return tuple(paths), unreadable, hidden


@lru_cache(maxsize=1)
def _internal_headers() -> frozenset[str]:
    """The header names the kernel's internal RPC may name in a refusal.

    **Read from the kernel module, not copied.** A hand-written list here is a second declaration
    of the same thing, and the one that goes stale is always the copy -- this file already carries
    three corrections of exactly that shape. A header NAME is not a credential; the value behind
    ``Authorization`` is, and no value reaches this path.
    """
    from oaf_kernel.internal import http as internal

    # By NAME, not by shape over everything uppercase in the module. "every uppercase string that
    # looks like a header" is not a closed set: a constant such as `DEFAULT_METHOD = "POST"` would
    # join it, and the whole point of a closed set is that nothing can join it by accident.
    names = set()
    for attr in (
        "AUTHORIZATION",
        "DEADLINE",
        "IDEMPOTENCY_KEY",
        "ON_BEHALF_OF",
        "SOURCE",
        "TRACEPARENT",
    ):
        value = getattr(internal, attr, None)
        if type(value) is str and _SAFE_HEADER.fullmatch(value):
            names.add(value)
    return frozenset(names)


def _known_detail_values(key: str) -> frozenset[str]:
    """The values ``key`` may carry onto a run.

    Admitted by name from a closed set rather than by shape: ``"SECRETVALUE".isidentifier()`` is
    also True, which is the fault a review round found in the refusal path (oaf-engines#39).
    """
    if key == "field":
        # **`_LLM_FIELDS` alone was the last layer that hid this blocker.** It holds the two fields
        # a provider call names (`schema`, `base_url`), and the platform's refusals name platform
        # fields: M09's ledger answers `request.validation` with `details={"field": "tool"}` or
        # `{"field": "step_id"}` -- which `oaf_box.agent.client._error_details` has said in its own
        # docstring since oaf-box#47. Every such refusal was admitted by key and refused by value,
        # so it rendered nothing, and before #51 counted nothing either. Three live assistant
        # builds printed `the model call failed: request.validation` and the field was in the
        # exception the whole time.
        #
        # The union, not a replacement: `schema` is not a contract field name, so dropping
        # `_LLM_FIELDS` would lose `check_schema`'s own detail.
        # `_NEVER_SAID` is subtracted here as well as checked at render time. The contracts
        # declare a field called `credential`, and an existing assertion -- rightly -- says that
        # name must not be IN this set, not merely blocked one layer later. Defence in depth where
        # it costs nothing, and the test that caught it was testing the layer I had not thought
        # about.
        return (_LLM_FIELDS | _contract_fields()) - _NEVER_SAID
    if key == "keyword":
        return _schema_keywords()
    if key == "header":
        return _internal_headers()
    from oaf_engines.harness.ledger import LEDGER_REASONS
    from oaf_engines.harness.main import _known_reasons

    return _known_reasons() | LEDGER_REASONS


def _tool_identity(pin: object) -> tuple[object, ...] | None:
    """A pin's identity as the fields that name a tool, or ``None`` if it cannot be read.

    **Not ``==`` on the serialised pin.** Two encodings of one tool differ as dicts -- an omitted
    optional, an alias, a nested model, a field added by a later release -- so representation
    equality would report a DIFFERENT tool for the same one, which is the reading that matters most
    here. Compared field by field instead, and a pin that cannot be read is said to be unknown
    rather than guessed at.
    """
    if isinstance(pin, pydantic.BaseModel):
        pin = pin.model_dump(mode="json")
    if not isinstance(pin, dict):
        return None
    if not isinstance(pin.get("tool_id"), str):
        return None
    return tuple(pin.get(f) for f in ("package", "package_version", "tool_id", "schema_version"))


def _held_by(held: object, mine: object) -> str:
    """Which ``LEDGER_REASONS`` member describes the row holding the index."""
    theirs = _tool_identity(held)
    if theirs is None:
        return "unknown_tool_row"
    return "same_tool_may_have_run" if theirs == _tool_identity(mine) else "another_tools_row"


class MinimalEngine:
    """M07's ``Engine``: the platform's own loop over any configured provider."""

    def __init__(
        self,
        *,
        descriptor: EngineDescriptor | None = None,
        provider_factory: ProviderFactory = adapter_for,
        protocol_for: Callable[[EngineRunSpec], ProviderProtocol] = protocol_from_spec,
        tool_runner_factory: ToolRunnerFactory = box_runner,
        tool_descriptors: Sequence[ToolDescriptor] = REGISTERED_TOOLS,
        prepare_packages: PackagePreparer = prepare_packages,
        ledger_factory: LedgerFactory = box_ledger,
        recover_run: Callable[[EngineRunSpec], Awaitable[RunRecord]] = recover_run,
        checkout: CheckoutStep = _clone,
        head_sha_of: Callable[[EngineRunSpec], Awaitable[str | None]] = _head_sha,
        services_factory: ServicesFactory = box_services,
        assistant_runner_factory: AssistantRunnerFactory = assistant_runner,
        mcp_descriptors: McpDescriptorFetcher = fetch_mcp_descriptors,
        openapi_descriptors: McpDescriptorFetcher = fetch_openapi_descriptors,
        output_files: OutputFilesFactory = box_output_files,
    ) -> None:
        self.descriptor = descriptor or self.default_descriptor()
        self._build_provider = provider_factory
        self._protocol_for = protocol_for
        self._build_runner = tool_runner_factory
        self._tool_descriptors = tuple(tool_descriptors)
        self._prepare_packages = prepare_packages
        self._build_ledger = ledger_factory
        self._recover = recover_run
        self._checkout = checkout
        self._head_sha_of = head_sha_of
        self._build_services = services_factory
        self._build_assistant_runner = assistant_runner_factory
        self._mcp_descriptors = mcp_descriptors
        self._openapi_descriptors = openapi_descriptors
        self._build_output_files = output_files
        #: The lines the assistant's executor reported during the call being run, sent through the
        #: sink, in order, once the call returns (``_forward_assistant_lines``).
        self._assistant_lines: list[tuple[str, dict[str, Any]]] = []
        #: The assistant's per-turn guard (OpenAgenticFramework#637), set once its tools are
        #: prepared; ``None`` for every other run.
        self._turn_guard: TurnGuard | None = None
        self._services: RunServices | None = None
        self._providers: dict[str | None, LLMProvider] = {}
        #: Child agents offered as tools, by wire name.
        self._children: dict[str, AgentVersionRef] = {}
        self._stop: StopReason | None = None
        self._mask = MaskingFilter()
        self._ledger: RunLedger | None = None
        #: Every ``beginOperation`` this engine sent, as the intent, one per round (a call that
        #: waited for an approval asks twice). Read only intents: it holds no secret.
        self.ledger_calls: list[OperationIntent] = []
        #: Every ``completeOperation`` it sent.
        self.completions: list[Completion] = []
        #: Pending actions it created itself, read by the conformance suite: never an approval
        #: (C44, repo rule 3). **Empty for this engine, by construction**: its M09 client
        #: (``RunLedger``) has no ``createPendingAction``, so no code path could fill it. A coding
        #: engine does create one -- the ``form`` action behind its "ask the human" tool -- and
        #: records it here, so the suite's check reads what was created rather than a list nothing
        #: can fill.
        self.created_actions: list[Any] = []
        #: What each tool call handed back to the agent, in order.
        self.returned_to_agent: list[ToolResult] = []
        #: Each call of a web read (``WEB_READS``) this run made: its URL's host and why it read
        #: nothing, ``None`` when it read something (``_nothing_read``).
        self.web_reads: list[tuple[str, str | None]] = []
        #: Whether a knowledge search of this run found passages the model was shown.
        self._knowledge_found = False
        #: The file id of each ``files.save_artifact`` call that stored a file, once each, in save
        #: order. The run's output names them in ``file_ids`` (M07 *Engine events*), as engine A
        #: does with its own artifacts; ``_files_reported`` is how many an earlier per-input answer
        #: of a long-lived run already named.
        self.saved_files: list[str] = []
        self._files_reported = 0
        #: Every model call, failed ones included.
        self.llm_calls: list[ModelCall] = []
        #: What each model call was given, as text: the messages of its request, joined.
        self.model_inputs: list[str] = []
        #: Its log lines as they left the engine, after masking.
        self.logged: list[str] = []
        #: The memory bindings it loaded memory from, and every message it wrote through them.
        self.memory_loaded: list[Any] = []
        self.memory_written: list[Message] = []
        #: The child runs it started, and those whose end it read before going on.
        self.children: list[StartRunRequest] = []
        self.children_awaited: list[str] = []
        #: The snapshot the last ``resume`` continued from.
        self.resumed_from: SnapshotRef | None = None
        #: Whether a text-only knowledge search was already reported in the run view (once a run).
        self._reported_text_only = False
        #: The next child call's index, and child calls earlier boxes began, by content -> indexes.
        self._next_child = 0
        self._child_replay: dict[tuple[str, int, str], list[int]] = {}
        #: What earlier boxes read and which agents they asked, until shown (oaf-engines#24).
        self._prior_reads: tuple[PriorRead, ...] = ()
        self._prior_children: tuple[PriorChild, ...] = ()
        #: What the newest input an earlier box answered said.
        self._last_answered: str | None = None
        #: Set by ``stop``, so a long-lived run waiting for input stops waiting.
        self._stopped = asyncio.Event()
        #: Whether this run has reported ``run.input.marked_untrusted`` yet (rule 7: once).
        self._marked_untrusted = False
        #: Whether this run's tool results carry their verdict (``_result_part``): only on an
        #: assistant conversation, the one binding whose replay reads it (M07 *Amendments
        #: (2026-11-25)*). A thread's stored parts stay as before, so a reader on an older kernel
        #: still reads them.
        self._records_verdict = False
        #: The next write/act call's ``item_index`` (ADR 0013: run, step and item make the key).
        self._next_item = 0
        #: Write/act calls whose outcome is still unknown, by (tool, schema version, args
        #: digest) -> the item they were sent under.
        self._unsettled: dict[tuple[str, int, str], int] = {}
        #: The stored calls earlier boxes of this run began to run (``RunRecord.stored_calls``), and
        #: the writes' states by key, so a result such a box got and never remembered is shown.
        self._stored_calls: tuple[PriorStoredCall, ...] = ()
        self._keeps_no_data = False
        self._write_states: dict[str, str] = {}
        self._write_inputs: dict[int, int] = {}
        #: The input this box is working on, ``0`` before the first and in a one-shot run.
        self._input_now = 0
        #: Each unsettled row's own ledger key, as M9 wrote it (oaf-orchestrator#135). Kept rather
        #: than composed from the run, step and item: the key's string form is M9's, and a test
        #: written with the same formula could not catch a disagreement with it.
        self._unsettled_keys: dict[tuple[str, int, str], str] = {}
        #: A create an earlier box left unrun -> the same create, proposed in the same turn, that
        #: M09 holds as succeeded (oaf-engines#26).
        self._already_made: dict[tuple[str, int, str], PriorWrite] = {}
        #: After a resume: settled writes of earlier boxes, by content -> their items, in order.
        self._replay: dict[tuple[str, int, str], list[int]] = {}
        #: Items whose write marker is already in the run's record.
        self._marked_items: set[int] = set()
        #: A long-lived run's inputs earlier boxes answered (``RunRecord.inputs_done``): a
        #: resumed box skips them rather than answering them again.
        self._inputs_done = 0
        #: Whether this turn still owes the ledger read of oaf-engines#42. Set per turn from the
        #: claim's fencing and cleared by the read, so it happens once and only when resuming.
        self._read_ledger_items = False

    # --- the descriptor -------------------------------------------------------------------------

    @classmethod
    def default_descriptor(
        cls,
        *,
        version: str = __version__,
        image_digest: str = IMAGE_DIGEST_UNSET,
        optional_events: frozenset[str] | None = None,
        can_resume: bool = True,
    ) -> EngineDescriptor:
        """The descriptor this engine ships with (``descriptors/engines.json``).

        ``can_resume`` is ``True`` because M07 says the minimal engine resumes: M09 stops its box
        and calls ``resume`` in a fresh one rather than holding a box and a live credential while a
        run waits.
        """
        return EngineDescriptor(
            engine_id=ENGINE_ID,
            version=version,
            image_digest=image_digest,
            optional_events=(
                DECLARED_OPTIONAL_EVENTS if optional_events is None else optional_events
            ),
            can_resume=can_resume,
            supported_settings=SUPPORTED_SETTINGS,
            supported_provider_protocols=SUPPORTED_PROTOCOLS,
            # S10-4: read as "may use" from ``minimal@0.2.0``: M9 gives a workspace and a checkout
            # only to a run whose agent sets ``git``.
            needs_workspace=True,
            needs_git_checkout=True,
            # oaf-orchestrator#52: the spec revision this image reads, which is its kernel's.
            spec_version=ENGINE_SPEC_VERSION,
        )

    # --- the Engine protocol --------------------------------------------------------------------

    async def start(
        self, spec: EngineRunSpec, sink: EventSink, inputs: InputSource
    ) -> EngineOutcome:
        self.resumed_from = None
        return await self._turn(spec, sink, inputs)

    async def stop(self, reason: StopReason) -> None:
        self._stop = reason
        self._stopped.set()

    async def resume(
        self,
        spec: EngineRunSpec,
        snapshot: SnapshotRef | None,
        sink: EventSink,
        inputs: InputSource,
    ) -> EngineOutcome:
        """M07: only if the descriptor can resume, and refused before anything is reported.

        ``snapshot`` is ``None`` for a box re-claimed with no paused workspace -- after an approval,
        or after its predecessor died. The record is read all the same: it holds the steps spent,
        the inputs answered and the writes made (``harness.main._resumes``).

        It takes the turn again from what the platform recorded before each effect
        (``harness.record``): the steps earlier boxes spent, counted from the step markers each
        wrote *before* its model call, so ``max_steps`` holds run-wide and a call in flight at a
        crash still counts; and the writes they made, from the write markers and M09's ledger, so
        an identical write reuses its item — an unsettled one is never sent again, a settled one
        gets its stored result. A record that cannot be read stops the box. The first model call
        is given the snapshot's workspace (restored by M10, read back here) and the run's memory,
        which is loaded at every start.
        """
        if not self.descriptor.can_resume:
            raise ApiError("engine.cannot_resume", status=ERROR_CODES["engine.cannot_resume"])
        record = await self._recover(spec)
        self.resumed_from = snapshot
        return await self._turn(spec, sink, inputs, record=record, snapshot=snapshot)

    # --- the turn -------------------------------------------------------------------------------

    async def _turn(
        self,
        spec: EngineRunSpec,
        sink: EventSink,
        inputs: InputSource,
        *,
        record: RunRecord | None = None,
        snapshot: SnapshotRef | None = None,
    ) -> EngineOutcome:
        """One turn, with both tokens pinned in the masking filter for the whole of it.

        ``hold`` and not ``remember``: a remembered value expires after the filter's ttl (300 s),
        and a turn can outlive that — an adapter retries a model call up to three times and the
        read timeout of each is per chunk, while an agent's ``max_run_time_s`` may be 600. A turn
        that ran long would then write the broker token in **plaintext** into
        ``run.output.produced``, because the filter had quietly forgotten it. A hold has no expiry
        while it is open, which is what it exists for, and its failure mode is the safe one: a
        hold refused at the filter's cap masks every field instead of none.
        """
        broker, run_token = spec.broker_token, spec.run_token
        for name, secret in (("broker_token", broker), ("run_token", run_token)):
            if len(secret.get_secret_value()) < MIN_MASKABLE_LENGTH:
                # The filter cannot mask a value this short, so nothing below could keep it out of
                # an event. A box that was handed one cannot run: it is refused before the first
                # event rather than reported on the run, because reporting is the thing that is
                # not safe. ``main`` turns this into the box's "could not run" exit status.
                raise UnmaskableSecret(f"the run's {name} is too short to be masked")
        with (
            self._mask.hold(broker.get_secret_value()),
            self._mask.hold(run_token.get_secret_value()),
        ):
            return await self._held_turn(spec, sink, inputs, record or RunRecord(), snapshot)

    async def _held_turn(
        self,
        spec: EngineRunSpec,
        sink: EventSink,
        inputs: InputSource,
        record: RunRecord,
        snapshot: SnapshotRef | None,
    ) -> EngineOutcome:
        self._adopt_record(spec, record)
        self._read_ledger_items = spec.fencing > 1
        self._stopped = asyncio.Event()
        if self._stop is not None:
            self._stopped.set()
        self._services = None
        self._providers = {}
        self._reported_text_only = False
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
            # M09 owns the run's own transition, so a stopped run gets no terminal engine event.
            return Stopped(reason=self._stop)

        long_lived = definition.long_lived
        turn = build_user_turn(dict(spec.task_input))
        if turn is None and not long_lived:
            # An agent that needs no input is run with none (OpenAgenticFramework#593 point 4).
            turn = empty_input_turn()

        try:
            self._provider(spec, model)
        except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
            raise
        except BaseException as unbuildable:  # noqa: BLE001 - reported on the run, never raised
            # Through ``_code_of``, like the call below, and catching more than ``ApiError``.
            # Both halves were defects: ``adapter_for`` raises ``provider.kind_unsupported`` and
            # ``provider.base_url_required``, which are not M07 codes, so passing the code
            # straight through emitted ``run.engine.failed`` and *then* raised a
            # ``ValidationError`` out of ``start`` — after the terminal event was already
            # written. And a vendor SDK's constructor raises its own ``ValueError``, which left
            # the run with ``run.engine.started`` and no terminal event at all.
            return await self._fail(sink, self._code_of(unbuildable), self._reason(unbuildable))

        prepared = await self._prepare_tools(spec, sink)
        if not isinstance(prepared, tuple):
            return prepared
        runner, offered = prepared
        self._children = child_tools(definition.child_agents)
        tool_specs = [tool.spec() for tool in offered.values()]
        tool_specs += [child_spec(name, ref) for name, ref in self._children.items()]
        #: Wire name -> tool id, for storing tool calls in memory under their ids.
        tool_ids = {name: tool.pin.tool_id for name, tool in offered.items()}
        tool_ids.update({name: f"agent.{ref.id}" for name, ref in self._children.items()})

        # What came before this run's first turn: the remembered conversation when the run is
        # bound to memory (loaded at every start, so on resume too), else the turns M9 preloaded
        # (S34). Never both: they are the same thread.
        history: list[Message]
        self._records_verdict = spec.memory_binding.kind == "assistant_conversation"
        if spec.memory_binding.kind != "none":
            loaded = await self._load_memory(spec, sink)
            if not isinstance(loaded, list):
                return loaded
            history = loaded
            if not self._marked_untrusted and _replays_outside_content(spec, history):
                # Rule 7 on a replay (M07 *Amendments (2026-11-25)*, OpenAgenticFramework#456),
                # reported before the run does anything. ``_replays_outside_content`` says which
                # replayed results count; a result whose verdict nobody recorded always does.
                self._marked_untrusted = True
                await self._send(
                    sink,
                    "run.input.marked_untrusted",
                    {"source": "tool_result", "ref": f"memory:{_binding_ref(spec)}"},
                )
        else:
            history = build_conversation_turns(spec.conversation)
        # A resumed run is shown the workspace it paused with, once, in front of its first turn.
        restored: str | None = None
        if snapshot is not None:
            restored = _workspace_text(await self._services_for(spec).restore_snapshot(snapshot))

        state = _TurnState(
            budget=StepBudget.for_run(spec),
            history=history,
            tool_specs=tool_specs,
            tool_ids=tool_ids,
            runner=runner,
            offered=offered,
            extra=restored,
        )
        # oaf-runner#94 (M07 rule 2): a long-lived run's ``max_steps`` is per input. A resumed box
        # counts the steps spent on the input it is finishing; before any input, the run's steps.
        per_input = long_lived and record.current_input > 0
        state.budget.take(record.steps)
        if per_input:
            state.budget.used = record.input_steps
        current_input = record.current_input

        worked: Message | None = None
        if long_lived:
            # Rule 2: one input at a time, in ``seq`` order, ``run.input.accepted`` before any work
            # on it. The run's own input, if it has one, goes with the first.
            # The run's own input went with input 1, so once an earlier box answered that, it is
            # not owed again either.
            pending = turn if self._inputs_done == 0 else None
            while True:
                waited = await self._next_input(inputs)
                if isinstance(waited, Stopped):
                    return waited
                queued = waited
                if queued is not None and queued.seq <= self._inputs_done:
                    # Answered by an earlier box of this run: its turn is already in the memory
                    # this box loaded. Not accepted again and not answered again (#76: every
                    # resume re-answered the whole conversation and never reached the new input).
                    before = build_user_turn(dict(queued.payload))
                    self._last_answered = _plain(before) if before is not None else None
                    if spec.memory_binding.kind == "none":
                        # No memory holds that turn, so the model would answer the next input
                        # without it (oaf-engines#28): rebuilt from the input and the answer the
                        # run's events recorded, and never asked again.
                        own = turn if not state.history_rebuilt else None
                        state.history_rebuilt = True
                        state.history.extend(_answered_turn(own, queued, record.answers))
                    continue
                if queued is None:
                    if pending is not None:
                        outcome = await self._user_turn(spec, sink, state, pending, retaken=True)
                        if outcome is not None:
                            return outcome
                        worked = pending
                    break
                await self._send(sink, "run.input.accepted", {"seq": queued.seq})
                retaken = queued.seq <= record.current_input
                self._input_now = queued.seq
                if queued.seq > current_input:
                    # A new input: its own budget. Re-accepting the one a resumed box is
                    # finishing keeps that input's count. The broker's count, which only M9
                    # restarts, is the limit; this is the first line (M07 rule 2).
                    current_input = queued.seq
                    state.budget.restart()
                    if self._turn_guard is not None:
                        self._turn_guard.restart(queued.payload.get("approved_action_id"))
                payload = dict(queued.payload)
                if retaken and not payload:
                    payload = self._used_approval(queued.seq)
                if payload and "approved_action_id" not in payload:
                    # A write asked for in a new message is a new one, never an earlier message's
                    # replayed: "send it again" was answered with the first result and nothing
                    # sent. Only this input's own writes are replayed, when a box was stopped in
                    # it. An approval asks for nothing new, so there a repeat is the first one.
                    self._replay = {
                        content: [i for i in items if self._write_inputs.get(i, 0) == queued.seq]
                        for content, items in self._replay.items()
                    }
                    # And so is an agent asked again in a new message.
                    now = {c.index for c in self._prior_children if c.asked_in == queued.seq}
                    self._child_replay = {
                        content: [i for i in indexes if i in now]
                        for content, indexes in self._child_replay.items()
                    }
                said = build_user_turn(payload)
                parts = [
                    *(pending.parts if pending is not None else ()),
                    *(said.parts if said else ()),
                ]
                pending = None
                if not parts:
                    await self._log(sink, f"input {queued.seq} carried nothing to answer")
                    # Finished all the same: M9 marks the oldest open input at each answer, so an
                    # unanswered one would leave the newest open and the run never idle (#152).
                    await self._send(sink, "run.output.produced", {"file_ids": []})
                    continue
                current = Message(role="user", parts=parts)
                outcome = await self._user_turn(spec, sink, state, current, retaken=retaken)
                if outcome is not None:
                    return outcome
                worked = current
                # This input's answer, reported now rather than when the stream closes, which an
                # open conversation never does: M9 counts an input finished only at the
                # ``run.output.produced`` after its acceptance, and pauses a long-lived run (or
                # ends an ended conversation's) only once every input is finished
                # (oaf-orchestrator#152). The closing report below stays the run's output.
                # Raw text only for an agent without an output schema: nothing unvalidated reaches
                # ``run.output.produced`` (M06, amended 2026-11-25). A schema agent's input is
                # finished with no answer; its validated output is the closing report's.
                said_now = (
                    _text_of(state.response)
                    if state.response is not None and definition.output_schema is None
                    else ""
                )
                interim: dict[str, Any] = {"answer": said_now} if said_now else {}
                # The files this input saved; the closing report names every file of the run.
                interim["file_ids"] = self.saved_files[self._files_reported :]
                self._files_reported = len(self.saved_files)
                if state.pull_request is not None:
                    # As the closing report carries it, so the latest output still names it.
                    if definition.output_schema is None:
                        interim["data"] = {"pull_request": state.pull_request}
                    else:
                        interim["pull_request"] = state.pull_request
                produced = await self._produce(sink, spec, interim)
                if isinstance(produced, Failed):
                    return produced
                if self._stop is not None:
                    return Stopped(reason=self._stop)
            if worked is None or state.response is None:
                return await self._fail(sink, "engine.gave_up", "the run had no input to answer")
        else:
            assert turn is not None
            outcome = await self._user_turn(spec, sink, state, turn, retaken=True)
            if outcome is not None:
                return outcome
            unread = _nothing_read(self.web_reads)
            if unread is not None:
                return await self._fail(sink, "engine.gave_up", unread)
            if (
                _can_read_web(state.offered)
                and not _used_a_tool(state.history, state.tool_ids)
                # An earlier box of this run made calls, and what it read is not kept: unknown.
                and not self._stored_calls
                and not _fails_anyway(state.response, definition.output_schema is not None)
            ):
                given = _given(dict(spec.task_input))
                # A chat may fairly ask what to do with a link, and what the knowledge search found
                # is something to answer from: there it is only said on the run.
                certain = spec.memory_binding.kind == "none" and not self._knowledge_found
                if certain and _only_addresses(given):
                    # Told to read the address only when it never tried. After a call that failed,
                    # M9 looks for a refused site under ``engine.gave_up`` (M09, web access).
                    tried = _tried_a_tool(state.history, state.tool_ids)
                    code = "engine.gave_up" if tried else "engine.page_not_read"
                    return await self._fail(sink, code, _ONLY_ADDRESSES_GIVEN)
                note: str | None = None
                if any(isinstance(v, str) and _AN_ADDRESS.search(v) for v in given):
                    # Other words may be all the task needs: rows to sort, each with its link.
                    note = _ADDRESS_NOT_READ
                elif not given and not self._knowledge_found:
                    # Never a failure: an agent that writes a daily quote needs no page at all.
                    note = _NO_INPUT_NO_TOOL
                if note is not None:
                    await self._send_optional(sink, "run.progress.reported", {"message": note})

        response = state.response
        assert response is not None
        messages = state.messages
        provider = self._provider(spec, model)
        answer = _text_of(response)
        output: dict[str, Any]
        schema = definition.output_schema
        if schema is not None:
            structured = await self._structured(
                sink, spec, provider, messages, response, schema, state.budget, state.usages
            )
            if not isinstance(structured, dict):
                return structured
            output = structured
        else:
            if not answer:
                # The agent produced no answer: a content filter, or an empty turn. Section 2
                # rule 3's own code for it.
                return await self._fail(
                    sink,
                    "engine.gave_up",
                    f"the model ended with {response.stop_reason} and no text",
                )
            if response.stop_reason == "max_tokens" and not definition.long_lived:
                return await self._fail(sink, "engine.gave_up", _CUT_OFF)
            output = {"answer": answer}
        if state.pull_request is not None:
            if schema is None:
                # Slice 2's place for it (M07 *slice 2*), and there is no schema to break.
                output["data"] = {"pull_request": state.pull_request}
            else:
                # ``data`` is the value validated against the agent's output schema and is never
                # changed after that; the pull request sits beside it in the envelope.
                output["pull_request"] = state.pull_request
        output["file_ids"] = list(self.saved_files)
        produced = await self._produce(sink, spec, output)
        if isinstance(produced, Failed):
            return produced
        sent, files = produced
        usage = _summed(state.usages)
        await self._send(sink, "run.engine.finished", {"usage": usage or UNKNOWN_USAGE})
        return Finished(output=sent, files=files, usage_known=usage is not None)

    async def _produce(
        self, sink: EventSink, spec: EngineRunSpec, output: dict[str, Any]
    ) -> tuple[dict[str, Any], tuple[str, ...]] | Failed:
        """Send ``run.output.produced`` for ``output``; answer what was sent (without
        ``file_ids``) and the files it names.

        **An output that fits M09's event limit is sent as it is.** One that does not would be
        refused (``run.event_too_large``) and the refusal ends the box, so the run that had
        produced its answer failed ``box_exited`` (OpenAgenticFramework#759). The output cannot
        be cut like a tool call's record: it is what the run produced. So the largest of
        ``answer`` and ``data`` is stored as a file of the run (``harness.output_files``), then
        the next, until the event fits, and ``file_ids`` names each file. ``answer`` then keeps
        as much of its start as fits, ending in ``harness.bounded``'s ``[truncated: ...]`` line,
        and one line per stored field saying which file holds it. The file holds the masked text,
        what the event would have carried, as UTF-8: an unpaired surrogate, which UTF-8 cannot
        carry, is escaped losslessly and said so (``_answer_file_text``, ``_escape_surrogates``).
        An output that still cannot fit fails the run naming its size, before anything is stored
        when that can be known (``_output_too_large``).

        **A file that could not be stored fails the run, saying why.** It never falls back to a
        cut answer sent as if it were the whole output.
        """
        payload = self._masked({**output, "file_ids": list(output.get("file_ids", ()))})
        if event_bytes(payload) <= EVENT_LIMIT_BYTES:
            await self._send(sink, "run.output.produced", payload)
            sent = {k: v for k, v in payload.items() if k != "file_ids"}
            return sent, tuple(payload["file_ids"])
        total = event_bytes(payload)
        saver = self._build_output_files(spec)
        stored: dict[str, tuple[str, str]] = {}  # field -> (file name, file id)

        def notes() -> str:
            return "\n".join(
                f"[The full {'answer' if key == 'answer' else 'output data'} is the file "
                f"{name} of this run ({file_id}).]"
                for key, (name, file_id) in stored.items()
            )

        def skeleton() -> dict[str, Any]:
            kept = {k: v for k, v in payload.items() if k not in stored}
            kept["file_ids"] = [*payload["file_ids"], *(fid for _, fid in stored.values())]
            if stored:
                said = kept.get("answer")
                kept["answer"] = f"{said}\n{notes()}" if isinstance(said, str) and said else notes()
            return kept

        movable = [
            key
            for key in ("answer", "data")
            if key in payload and not (key == "answer" and not isinstance(payload[key], str))
        ]
        movable.sort(key=lambda key: -event_bytes(payload[key]))
        # **Refused before anything is stored when even storing both cannot make it fit** (many
        # ``file_ids``, a large ``pull_request``): measured with an id as long as M18's, so no
        # file is left behind for a run that then fails. The same check runs after the files are
        # stored, on the ids M18 answered.
        unstored = {k: v for k, v in payload.items() if k not in movable}
        unstored["file_ids"] = [*payload["file_ids"], *(_FILE_ID_STAND_IN for _ in movable)]
        unstored["answer"] = "\n".join(
            f"[The full output data is the file {DATA_FILE} of this run ({_FILE_ID_STAND_IN}).]"
            for _ in movable
        )
        if event_bytes(unstored) > EVENT_LIMIT_BYTES:
            return await self._output_too_large(sink, event_bytes(unstored))
        for key in movable:
            if event_bytes(skeleton()) <= RECORD_BUDGET_BYTES:
                break
            value = payload[key]
            if key == "answer":
                name, content_type = ANSWER_FILE, ANSWER_CONTENT_TYPE
                data = _answer_file_text(value).encode()
            else:
                name, content_type = DATA_FILE, DATA_CONTENT_TYPE
                data = _escape_surrogates(json.dumps(value, ensure_ascii=False)).encode()
            try:
                file_id = await saver.save(name, content_type, data)
            except ApiError as refused:
                return await self._service_failed(
                    sink,
                    refused,
                    f"the output is {total} bytes, over the {EVENT_LIMIT_BYTES}-byte event "
                    "limit, and could not be stored as a file of the run",
                )
            stored[key] = (name, file_id)
        sent = skeleton()
        if "answer" in stored:
            # As much of the answer's start as fits beside everything else, with the cut stated.
            room = RECORD_BUDGET_BYTES - event_bytes(sent)
            if room > _SHORTEST_PREVIEW:
                empty = event_bytes({"answer": ""})
                cut = bound_event({"answer": payload["answer"]}, budget=empty + room)["answer"]
                sent["answer"] = f"{cut}\n{sent['answer']}"
        if event_bytes(sent) > EVENT_LIMIT_BYTES:
            return await self._output_too_large(sink, event_bytes(sent))
        await self._send(sink, "run.output.produced", sent)
        files = tuple(sent["file_ids"])
        return {k: v for k, v in sent.items() if k != "file_ids"}, files

    async def _output_too_large(self, sink: EventSink, size: int) -> Failed:
        """**The last guarantee: never a 413 from M09.** An output still over the limit once its
        answer and data are files fails the run here, naming the size. ``engine.gave_up`` is the
        M07 section 5 code for it: the kernel catalogues no output-specific code for an engine
        failure, and ``Failed`` refuses any code outside that section."""
        return await self._fail(
            sink,
            "engine.gave_up",
            f"the output is {size} bytes with its answer and data stored as files of the run, "
            f"over the {EVENT_LIMIT_BYTES}-byte event limit",
        )

    async def _user_turn(
        self,
        spec: EngineRunSpec,
        sink: EventSink,
        state: "_TurnState",
        turn: Message,
        *,
        retaken: bool,
    ) -> EngineOutcome | None:
        """One user turn: the tool loop until the model answers in text. ``None`` when it answered
        (``state.response``); the outcome that ends the run otherwise. The turn — the user's own
        words, every tool call and result, and the answer — is added to the history and, when the
        run is bound to memory, appended there.

        ``retaken``: this is the turn an earlier box may have been stopped in, so the writes that
        box made answer **this** message. They go after it, where they happened (oaf-engines#29):
        in front of it they read as an older exchange and the model made them again."""
        definition = spec.definition
        model = definition.model.model
        extras: list[str] = []
        if state.extra is not None:
            extras.append(state.extra)
            state.extra = None
        if definition.knowledge_set_id is not None:
            found = await self._search(spec, sink, definition.knowledge_set_id, _plain(turn))
            if isinstance(found, Failed):
                return found
            if found is not None:
                extras.append(found)
        sent = (
            turn
            if not extras
            else Message(role="user", parts=[*(TextPart(text=e) for e in extras), *turn.parts])
        )
        system = build_system_turn(definition)
        # A resumed run finishes the call its approval was given for, before the model is asked
        # anything (oaf-orchestrator#135). The list is handed in and appended to as each call
        # completes, so a later one that raises cannot take the earlier results with it: their
        # effects have happened, and a result that lives only inside the helper is lost on the way
        # out. It holds the pairs -- an assistant turn carrying the call, then its result -- because
        # a tool result whose call is in no preceding message is one a provider refuses.
        finished: list[Message] = []
        outcome = await self._finish_unanswered_calls(
            spec, sink, state, finished, retaken=retaken, turn=turn
        )
        if not isinstance(outcome, list):
            return outcome
        # The closing line makes the model's next answer a new turn: a provider that signs its
        # reasoning refuses to go on from tool calls whose signature this box does not have. It is
        # for this request only and is not remembered.
        shown = [sent, *finished, _MADE_BEFORE] if retaken and finished else [*finished, sent]
        messages: list[Message] = [
            *([system] if system is not None else []),
            *for_replay(state.history),
            *shown,
        ]
        # **The result is remembered, not only shown.** ``added`` is what gets appended to the
        # conversation, so a result left out of it would be made, shown to this model once, and
        # lost: the next resume would replay the same dangling call and the loop would start again
        # one row later. A round found exactly that.
        added: list[Message] = [turn, *finished] if retaken else [*finished, turn]
        while True:
            request = ChatRequest(
                model=model.model_name,
                messages=list(messages),
                tools=state.tool_specs,
                max_tokens=definition.model.max_tokens,
                temperature=definition.model.creativity,
                reasoning=definition.model.reasoning_strategy,
            )
            await self._send_optional(
                sink, "run.progress.reported", {"message": "asking the model"}
            )
            answered = await self._chat(spec, sink, state, request)
            if not isinstance(answered, ChatResponse):
                return answered
            response = answered
            calls = [part for part in response.message.parts if isinstance(part, ToolCallPart)]
            if not calls:
                break
            said = _text_of(response)
            if said:
                # What the agent says while it works is part of the run's story: a log line.
                await self._log(sink, said)

            # The assistant turn goes back as it came (its tool calls, and any opaque part the
            # adapter replays only to the model that made it, ADR 0001 rule 2), then one tool
            # turn holding a result for every call, in the order the calls were made.
            messages.append(response.message)
            added.append(response.message)
            results: list[ToolResultPart] = []
            for call in calls:
                if call.name in self._children:
                    results.append(await self._call_child(spec, sink, call))
                    continue
                part, opened = await self._run_call(sink, spec, state.runner, state.offered, call)
                results.append(part)
                if opened is not None:
                    state.pull_request = opened
            tool_turn = Message(role="tool", parts=list(results))
            messages.append(tool_turn)
            added.append(tool_turn)
            if self._stop is not None:
                return Stopped(reason=self._stop)
        once = _said_once(response)
        if once is not None:
            await self._log(sink, "the model wrote its answer twice; one copy was kept")
            response = once
        added.append(response.message)
        state.response = response
        if (
            response.stop_reason == "max_tokens"
            and definition.output_schema is None
            and _text_of(response)
        ):
            # Said on the run in every case. A one-shot run then fails (``_held_turn``); a
            # conversation goes on, because the person reading it can ask for the rest.
            await self._log(sink, _CUT_OFF)
        state.messages = messages
        stored = for_storage(added, state.tool_ids)
        state.history.extend(stored)
        if spec.memory_binding.kind != "none":
            saved = await self._remember(spec, sink, stored)
            if saved is not None:
                return saved
        return None

    async def _chat(
        self, spec: EngineRunSpec, sink: EventSink, state: "_TurnState", request: ChatRequest
    ) -> ChatResponse | EngineOutcome:
        """One model call: the pinned model, then — only if it failed and the definition lists
        any — each fallback in turn, each a step and a recorded call of its own (``fallback``)."""
        failed: BaseException | None = None
        for choice, fallback_of in attempts(spec.definition.model):
            if not state.budget.allows():
                # A fallback is a model call of its own, so it is a step, and the budget is asked
                # before it like before any other call.
                return await self._limit(sink)
            try:
                provider = self._provider(spec, choice)
            except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
                raise
            except BaseException as unbuildable:  # noqa: BLE001 - a fallback that cannot be built
                # Never made, so not reported over the call that was: the pinned failure stands.
                failed = failed or unbuildable
                continue
            sent = request.model_copy(update={"model": choice.model_name})
            await self._step(sink, state.budget, choice, fallback_of=fallback_of)
            self.model_inputs.append(_rendered(sent.messages))
            started_at = time.monotonic()
            try:
                response = await self._call_model(sink, provider, sent)
            except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
                # Not an agent-level failure and not this engine's to report: the task was torn
                # down, and swallowing a ``CancelledError`` would turn M09 stopping a run into a
                # run that failed ``engine.llm_error`` — a wrong answer in the UI and a lost
                # cancellation.
                raise
            except BaseException as error:  # noqa: BLE001 - every other failure is reported
                self.llm_calls.append(ModelCall(choice.model_name, fallback_of, ok=False))
                limit = _broker_limit(error)
                if limit is not None:
                    # Asked before the fallback: a fallback is another call on the same spend, and
                    # another step of the same run.
                    return await self._limit(sink, limit)
                # The first failure is the run's: the pinned model's, when every fallback fails too.
                failed = failed or error
                continue
            latency_ms = int((time.monotonic() - started_at) * 1000)
            self.llm_calls.append(ModelCall(choice.model_name, fallback_of))
            state.usages.append(self._usage(response))
            await self._llm_completed(
                sink, choice.provider_id, choice.model_name, response, latency_ms, fallback_of
            )
            for note in response.notes:
                await self._log(
                    sink,
                    f"An earlier {note.provider}/{note.model} part was not sent to "
                    f"{choice.model_name}: it can only be replayed to the model that wrote it.",
                )
            return response
        assert failed is not None
        return await self._fail(sink, self._code_of(failed), self._reason(failed))

    async def _call_model(
        self, sink: EventSink, provider: LLMProvider, request: ChatRequest
    ) -> ChatResponse:
        """The call, and once more when the broker refused the provider's address
        (``ADDRESS_REFUSED``). One step: the refused attempt reached no model."""
        try:
            return await provider.chat(request)
        except Exception as refused:
            if getattr(refused, "code", None) != ADDRESS_REFUSED:
                raise
        await self._log(
            sink,
            f"The model provider's address was refused ({ADDRESS_REFUSED}); trying once more.",
        )
        await asyncio.sleep(REFUSED_RETRY_S)
        return await provider.chat(request)

    async def _next_input(self, inputs: InputSource) -> Any:
        """The next queued input, waiting as long as the source does: the box harness's source
        waits while the run's input stream is open and answers ``None`` only once it is closed
        (M07: "no more"). A stop ends the wait (``Stopped``)."""
        if self._stop is not None:
            return Stopped(reason=self._stop)
        reading = asyncio.ensure_future(inputs.next())
        stopping = asyncio.ensure_future(self._stopped.wait())
        try:
            await asyncio.wait({reading, stopping}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stopping.cancel()
        if not reading.done():
            reading.cancel()
            assert self._stop is not None
            return Stopped(reason=self._stop)
        return reading.result()

    # --- memory, knowledge, child agents --------------------------------------------------------

    def _services_for(self, spec: EngineRunSpec) -> RunServices:
        if self._services is None:
            self._services = self._build_services(spec)
        return self._services

    async def _load_memory(self, spec: EngineRunSpec, sink: EventSink) -> list[Message] | Failed:
        self.memory_loaded.append(spec.memory_binding)
        try:
            loaded = await self._services_for(spec).load_memory(spec.memory_binding)
        except ApiError as refused:
            return await self._service_failed(sink, refused, "memory could not be loaded")
        return list(loaded)

    async def _remember(
        self, spec: EngineRunSpec, sink: EventSink, messages: list[Message]
    ) -> Failed | None:
        """Append one turn to memory (rule 8). A turn the thread did not take is a run that
        cannot continue the conversation it claims to: refused, not skipped."""
        self.memory_written.extend(messages)
        try:
            await self._services_for(spec).append_memory(spec.memory_binding, messages)
        except ApiError as refused:
            return await self._service_failed(sink, refused, "memory could not be saved")
        return None

    async def _search(
        self, spec: EngineRunSpec, sink: EventSink, knowledge_set_id: str, query: str
    ) -> str | Failed | None:
        try:
            result = await self._services_for(spec).search_knowledge(
                knowledge_set_id, query or " ", TOP_K, TOKEN_BUDGET
            )
        except ApiError as refused:
            return await self._service_failed(sink, refused, "knowledge could not be searched")
        if result.text_only and not self._reported_text_only:
            self._reported_text_only = True
            await self._log(sink, TEXT_ONLY_LINE.format(reason=result.reason))
        if result.chunks and not self._marked_untrusted:
            # Rule 7: retrieved knowledge is outside content (see ``minimal.knowledge``).
            self._marked_untrusted = True
            await self._send(
                sink,
                "run.input.marked_untrusted",
                {"source": "knowledge_file", "ref": result.chunks[0].source_id},
            )
        self._knowledge_found = self._knowledge_found or bool(result.chunks)
        return knowledge_block(result)

    async def _call_child(
        self, spec: EngineRunSpec, sink: EventSink, call: ToolCallPart
    ) -> ToolResultPart:
        """An agent used as a tool: an awaited child run in M09 (``minimal.children``)."""
        ref = self._children[call.name]
        content = (ref.id, ref.version, args_digest(dict(call.arguments)))
        replay = self._child_replay.get(content)
        if replay:
            index = replay.pop(0)  # the call an earlier box began: its own child, by its own key
        else:
            index = self._next_child
            self._next_child += 1
            # Written before the child is started, so a box that dies now still used the index.
            await self._mark(sink, self._child_marker(index, content, dict(call.arguments)))
        return await self._ask_child(spec, sink, call, index)

    def _child_marker(self, index: int, content: Content, given: Mapping[str, Any]) -> Marker:
        """The marker of a child call with what was asked, so the next box can reach the same child
        and show its answer. Shortened when it does not fit one event; left out
        of a run that keeps no data."""
        bare = child_marker(index, content)
        if self._keeps_no_data:
            return bare
        whole = child_marker(index, content, given)
        if self._fits(whole):
            return whole
        short = bound_event({"input": dict(given)}, budget=_CUT_INPUT_BYTES)["input"]
        if not isinstance(short, Mapping):
            return bare
        cut = child_marker(index, content, short)
        return cut if self._fits(cut) else bare

    async def _ask_child(
        self, spec: EngineRunSpec, sink: EventSink, call: ToolCallPart, index: int
    ) -> ToolResultPart:
        """Start child ``index``, or reach the one its key already started, and wait for it."""
        ref = self._children[call.name]
        request = child_request(spec.run_id, ref, dict(call.arguments), index)
        self.children.append(request)
        services = self._services_for(spec)
        child_id = await services.start_child_run(request)
        child = await services.await_child(child_id)
        # Recorded only once M09 has ended the child: the parent read it before going on.
        self.children_awaited.append(child_id)
        result = child_result(child)
        self.returned_to_agent.append(result)
        if result.untrusted and not self._marked_untrusted:
            # Rule 7: a child's answer may carry what it read outside (``minimal.children``).
            self._marked_untrusted = True
            await self._send(
                sink,
                "run.input.marked_untrusted",
                {"source": "tool_result", "ref": f"agent.{ref.id}:{call.id}"},
            )
        return self._result_part(call, result)

    async def _service_failed(self, sink: EventSink, refused: ApiError, what: str) -> Failed:
        """A platform call the run depends on was refused. A stop answer or an API that could
        not be reached leaves the box (``harness.main``); a refusal M07 has a code for, or one
        that says the definition asks for something the platform will not give, fails the run."""
        if refused.code in _STOP_CODES:
            raise refused
        if refused.code in ERROR_CODES:
            return await self._fail(sink, refused.code, f"{what}: {refused.code}")
        return await self._fail(sink, "engine.setting_unsupported", f"{what}: {refused.code}")

    def _adopt_record(self, spec: EngineRunSpec, record: RunRecord) -> None:
        """Start from what earlier boxes of this run recorded (``harness.record``)."""
        # A run that M09 already marked (a triggered start, an earlier box's read) is not marked
        # again: rule 7 asks for the *first* time the run reads outside content.
        self._marked_untrusted = spec.untrusted_input_seen
        # The writes earlier boxes began: new items come after them, an unsettled one is reused by
        # its content, and a settled one is replayed (M09 answers ``return_result``).
        self._next_item = max((w.item + 1 for w in record.writes), default=0)
        self._unsettled = {w.content: w.item for w in record.writes if w.state in UNSETTLED_STATES}
        # A marker-built record carries the key too, so a resumed box can ask about the row it
        # names without composing one.
        self._unsettled_keys = {
            w.content: w.key for w in record.writes if w.state in UNSETTLED_STATES
        }
        left = {w.content: w for w in record.writes if w.state in UNSETTLED_STATES}
        self._already_made = {
            w.content: w
            for w in record.writes
            if w.state == "succeeded"
            and w.content[0] in CREATE_TOOLS
            and w.content in left
            and w.input == left[w.content].input
        }
        self._replay = {}
        for w in record.writes:
            if w.state not in UNSETTLED_STATES:
                self._replay.setdefault(w.content, []).append(w.item)
        self._marked_items = {w.item for w in record.writes}
        self._inputs_done = record.inputs_done
        self._stored_calls = record.stored_calls
        self._keeps_no_data = spec.definition.summary_only
        self._write_states = {w.key: w.state for w in record.writes}
        self._write_inputs = {w.item: w.input for w in record.writes}
        # Child calls: new indexes come after every index an earlier box used, so a key is never
        # reused for a different child; the same call again reaches its own child.
        self._next_child = max((index + 1 for index, _ in record.children), default=0)
        self._child_replay = {}
        for index, content in record.children:
            self._child_replay.setdefault(content, []).append(index)
        self._prior_children = record.child_calls
        self._last_answered = None
        # Not the reads of a run with a checkout: this box cloned it afresh, so what an earlier one
        # read there may not be what is there now. Nor an assistant's: its reads show drafts that
        # its writes, and the person, have changed since.
        assistant = spec.memory_binding.kind == "assistant_conversation"
        self._prior_reads = () if assistant or spec.checkout is not None else record.reads

    async def _adopt_ledger_items(self, spec: EngineRunSpec) -> None:
        """Learn the calls M09 holds for this run that this box's own markers do not name.

        **This is the phase 3 agents blocker** (oaf-engines#42). ``_adopt_record`` rebuilds the
        run's items from its write markers, and a marker is written only *after* ``beginOperation``
        returned the key. A box that died in that window left a row no marker names, so the next
        box landed back on that index with a differently-worded answer and M09 refused
        ``run_operation.intent_mismatch`` -- correctly, because a recorded intent may not be
        rewritten. Three live assistant builds died there and published no agent.

        **It matches by content, and that is the whole point.** An earlier draft took the next item
        index past every index the ledger held and judged nothing, which was wrong in the dangerous
        direction: landing back on a taken index is exactly how M09 recognises the same call -- by
        its tool and digest -- and hands back the stored result instead of running the tool again.
        Skipping the index loses that recognition and the effect happens twice.

        **Two versions of this were rejected and they failed differently, which is worth keeping
        straight.** The first moved the next index past every index the ledger held and matched
        nothing by content; the kernel's M07 conformance resume caught that one, re-sending an
        email. The second matched by content here but did not look again at the call site, so it
        fell through to a fresh index anyway -- and **no suite caught that**, because the
        conformance resume carries its markers and never reaches this read. Only the controls in
        ``tests/minimal/test_resume_past_ledger.py`` that drive ``_item_for`` do.

        So each row teaches this box the same two things a marker would: which index its content
        used, and whether it is settled. **The caller then looks up its content again** -- without
        that second lookup this would read the key and immediately allocate a different one, which
        is the second rejected design above. Content that matches no row -- or whose matching rows
        have all been consumed, which is how a genuine second identical write gets its own key --
        gets a fresh index, and ``_next_item`` has been moved past every index this step holds so
        that index is free.

        Rows are scoped to this turn's step. The ledger key is ``(run_id, step_id, item_index)``,
        so another step's index addresses nothing from here and must not move ``_next_item``
        either.

        A read that fails stops the run rather than guessing. "I could not look" is not "nothing is
        there", and the failure being fixed here is a box proceeding onto an index it could not see.

        **Once, lazily, and only on a resume.** Lazily because a run that makes no write/act call
        never needs an index at all -- a slice agent pins no tools (ruling S0-4), and this
        repository has a test asserting such a run makes no ledger call. Only on a resume because a
        first claim has no predecessor; the guard is the claim's fencing rather than an empty
        record, because an empty record is exactly what the dangerous case looks like.
        """
        if not self._read_ledger_items:
            return
        if self._ledger is None:
            self._ledger = self._build_ledger(spec)
        cursor: str | None = None
        followed: set[str] = set()
        rows: list[dict[str, Any]] = []
        for _ in range(_LEDGER_PAGE_LIMIT):
            page = await self._ledger.list_run_operations(cursor)
            rows.extend(r for r in page.get("items", []) if isinstance(r, dict))
            nxt = page.get("next_cursor")
            if nxt is None:
                break
            if type(nxt) is not str or nxt in followed:
                # Not progressing. Returning what we have would be the partial answer that puts
                # this box back onto a taken index with nothing looking wrong.
                raise ApiError(
                    LEDGER_UNREACHABLE,
                    status=503,
                    details={"reason": "cursor_did_not_advance"},
                )
            followed.add(nxt)
            cursor = nxt
        else:
            raise ApiError(LEDGER_UNREACHABLE, status=503, details={"reason": "too_many_pages"})
        # Cleared only now that every page is in hand. Clearing it before the read meant a read
        # that raised was never retried, and a later call allocated from a stale ``_next_item``
        # -- straight back onto an occupied index, which is the failure this exists to prevent.
        self._read_ledger_items = False
        step = spec.step_id or spec.run_id
        for row in rows:
            item = row.get("item_index")
            content = _row_content(row)
            state = row.get("state")
            row_step = row.get("step_id")
            if (
                type(item) is not int
                or content is None
                or state not in _LEDGER_STATES
                or type(row_step) is not str
                or not row_step
            ):
                # Including an unknown state, and including a row with no ``step_id``. A row this
                # release cannot read is not one to guess the meaning of: guessing "settled" would
                # hand back a stored result for a call that never ran, and letting a step-less row
                # fall through to the filter below would drop it silently, leaving its index free
                # for a fresh call to take. An empty step id is unreadable for the same reason: it
                # matches no real step, so it would be dropped as "another step's".
                raise ApiError(LEDGER_UNREACHABLE, status=503, details={"reason": "unreadable_row"})
            if row_step != step:
                # Another step's row. Its index is no use here: the ledger key is
                # (run_id, step_id, item_index), so proposing under this step's id makes a
                # different key and addresses nothing -- and letting it move ``_next_item`` would
                # push this step past indexes it never took.
                continue
            self._next_item = max(self._next_item, item + 1)
            if item in self._marked_items:
                continue  # this box's own marker already said it, and says it better
            row_key = row.get("key")
            if state in UNSETTLED_STATES and isinstance(row_key, str) and row_key:
                # **The row's own key, not one rebuilt from its parts.** The ledger key's string
                # form is M9's, so composing it here would be an assumption a test written the
                # same way could not catch.
                self._unsettled_keys.setdefault(content, row_key)
            if state in UNSETTLED_STATES:
                # One index per content, as the marker-built map already holds. A second unsettled
                # row for the same content is a duplicate intent M09 holds and will reconcile.
                self._unsettled.setdefault(content, item)
            elif item not in self._replay.setdefault(content, []):
                self._replay[content].append(item)
                self._replay[content].sort()

    async def _prepare_tools(
        self, spec: EngineRunSpec, sink: EventSink
    ) -> tuple[ToolRunner | None, dict[str, OfferedTool]] | Failed | Stopped:
        """The run's checkout and its pinned tools, before any model call: the runner and the
        tools offered to the model by wire name, or the outcome that ends the run instead (a
        refusal is reported here). Shared with engine A, whose toolset offers the same tools."""
        definition = spec.definition
        if spec.memory_binding.kind == "assistant_conversation":
            return await self._prepare_assistant_tools(spec, sink)
        # The tools before the checkout, and both before the first model call: an agent pinning a
        # tool this image cannot run is refused without cloning anything, and a checkout that
        # fails is refused without spending a model call (S10-4: "no turn is taken").
        pins = [t.pin for t in definition.tools]
        # An imported MCP tool's pin carries no package, like a built-in's, but it is not one: it
        # runs through its server's broker route and needs no checkout (oaf-box ``mcp_client``).
        mcp_pins = [pin for pin in pins if is_mcp_pin(pin)]
        # An imported API operation's pin is the same shape: no package, no checkout; it is sent
        # on its import's broker route (oaf-box ``openapi_client``, M05 B5).
        openapi_pins = [pin for pin in pins if is_openapi_pin(pin)]
        builtin_pins = [
            pin
            for pin in pins
            if pin.package is None and not is_mcp_pin(pin) and not is_openapi_pin(pin)
        ]
        package_pins = [pin for pin in pins if pin.package is not None]
        mcp_tools: tuple[ToolDescriptor, ...] = ()
        openapi_tools: tuple[ToolDescriptor, ...] = ()
        try:
            if mcp_pins:
                mcp_tools = tuple(await self._mcp_descriptors(spec, mcp_pins))
            if openapi_pins:
                openapi_tools = tuple(await self._openapi_descriptors(spec, openapi_pins))
            imported = (*mcp_tools, *openapi_tools)
            offered = offered_tools(
                [*builtin_pins, *mcp_pins, *openapi_pins], [*self._tool_descriptors, *imported]
            )
        except ToolsUnavailable as unavailable:
            return await self._fail(sink, "engine.setting_unsupported", str(unavailable))

        if builtin_pins and spec.checkout is None:
            return await self._fail(
                sink,
                "engine.setting_unsupported",
                "the agent pins tools but the run has no checkout to use them in",
            )

        if spec.checkout is not None:
            try:
                await self._checkout(spec)
            except CheckoutFailed as failed_checkout:
                return await self._fail(sink, "git.checkout_failed", str(failed_checkout))
            if self._stop is not None:
                return Stopped(reason=self._stop)

        runner: ToolRunner | None = None
        if pins:
            try:
                # Each argument only when the run has such tools, so a factory that runs none of
                # them needs no new parameter.
                extra: dict[str, tuple[ToolDescriptor, ...]] = {}
                if mcp_tools:
                    extra["mcp_tools"] = mcp_tools
                if openapi_tools:
                    extra["openapi_tools"] = openapi_tools
                runner = self._build_runner(spec, **extra)
            except ToolsUnavailable as unavailable:
                return await self._fail(sink, "engine.setting_unsupported", str(unavailable))
        if package_pins and runner is not None:
            try:
                packaged = await self._prepare_packages(runner, package_pins)
                offered = offered_tools(pins, [*self._tool_descriptors, *imported, *packaged])
            except ToolsUnavailable as unavailable:
                return await self._fail(sink, "engine.setting_unsupported", str(unavailable))
            except ApiError as refused:
                # A package that fails its signature, ABI or manifest check at this box start
                # (ADR 0002 rules 4-5): no tool of it runs, and the run cannot do what was
                # published. The library's code is named in the message; the run's code is M07's.
                return await self._fail(
                    sink,
                    "engine.setting_unsupported",
                    f"a pinned package was refused at box start: {refused.code}",
                )
        return runner, offered

    async def _prepare_assistant_tools(
        self, spec: EngineRunSpec, sink: EventSink
    ) -> tuple[ToolRunner | None, dict[str, OfferedTool]] | Failed:
        """The meta assistant's run (M15, oaf-engines#5): its tools are the signed ``oaf/assistant``
        package's and nothing else. Each pin must name that package and a tool the verified mount
        offers at that schema version; no pin at all, a pin of any other tool, a mount that is not
        the pinned copy, a package that fails to verify or installed code that is not the signed
        code ends the run before any model call."""
        pins = [t.pin for t in spec.definition.tools]
        foreign = sorted(p.tool_id for p in pins if p.package != ASSISTANT_PACKAGE)
        if foreign:
            return await self._fail(
                sink,
                "engine.setting_unsupported",
                f"an assistant run offers only the assistant's tools, not {foreign}",
            )
        if not pins:
            # M15 section 3 (amended 2026-11-20, oaf-orchestrator#6): no pin, no tools from
            # anywhere, and an assistant without its tools does not run.
            return await self._fail(
                sink,
                "engine.setting_unsupported",
                "an assistant run's spec pins no oaf/assistant package",
            )
        self._assistant_lines = []
        try:
            runner, descriptors = self._build_assistant_runner(spec, self._assistant_line)
            offered = offered_tools(pins, descriptors)
        except ToolsUnavailable as unavailable:
            return await self._fail(sink, "engine.setting_unsupported", str(unavailable))
        except (ApiError, OSError, ValueError) as refused:
            # The verifier's refusal, a missing mount or root, or ``CodeMismatch`` (a
            # ``ValueError``): no assistant tool runs. The library's code, never a value.
            code = refused.code if isinstance(refused, ApiError) else type(refused).__name__
            return await self._fail(
                sink,
                "engine.setting_unsupported",
                f"the assistant's tool package was refused at box start: {code}",
            )
        self._turn_guard = TurnGuard()
        return runner, offered

    def _assistant_line(self, event_type: str, payload: dict[str, Any]) -> None:
        self._assistant_lines.append((event_type, payload))

    async def _forward_assistant_lines(self, sink: EventSink) -> None:
        """The executor's lines for the call just run: each public call's
        ``run.tool_call.started`` / ``.completed`` pair (rule 1: one line per API call), sent when
        the descriptor declares them. Its ``run.input.marked_untrusted`` lines are not forwarded:
        the engine reports that once a run, from the call's result (rule 7)."""
        lines, self._assistant_lines = self._assistant_lines, []
        for event_type, payload in lines:
            if event_type in ("run.tool_call.started", "run.tool_call.completed"):
                await self._send_optional(sink, event_type, payload)

    async def _structured(
        self,
        sink: EventSink,
        spec: EngineRunSpec,
        provider: LLMProvider,
        messages: list[Message],
        last: ChatResponse,
        schema: dict[str, Any],
        budget: StepBudget,
        usages: list[dict[str, Any] | None],
    ) -> dict[str, Any] | EngineOutcome:
        """The answer in the agent's output schema (ADR 0001 rule 4), through the kernel's
        structured call: a forced tool call (the box knows no model capabilities, so never native),
        with **at most one repair turn**, after which the run fails ``engine.output_invalid``.

        Each of the two calls is a step and each is asked for on its own, through the ``chat``
        handed to ``run_structured``: the answer needs one step left, and a repair turn with no
        step left is not made — the answer stands as it came, invalid, so ``engine.output_invalid``.
        """
        if not budget.allows():
            return await self._limit(sink)
        model = spec.definition.model.model
        request = ChatRequest(
            model=model.model_name,
            messages=[
                *messages,
                last.message,
                Message(
                    role="user",
                    parts=[TextPart(text="Give the final answer in the required format.")],
                ),
            ],
            max_tokens=spec.definition.model.max_tokens,
            temperature=spec.definition.model.creativity,
        )

        async def one_step(req: ChatRequest) -> ChatResponse:
            if not budget.allows():
                raise _NoStepLeft
            await self._step(sink, budget, model)
            self.model_inputs.append(_rendered(req.messages))
            started_at = time.monotonic()
            try:
                response = await self._call_model(sink, provider, req)
            except BaseException:
                self.llm_calls.append(ModelCall(model.model_name, ok=False))
                raise
            self.llm_calls.append(ModelCall(model.model_name))
            usages.append(self._usage(response))
            latency_ms = int((time.monotonic() - started_at) * 1000)
            await self._llm_completed(
                sink, model.provider_id, model.model_name, response, latency_ms
            )
            return response

        try:
            try:
                answered = await run_structured(one_step, request, schema, native=False)
            except ApiError as refused:
                if not _forced_tool_refused(refused):
                    raise
                # The model takes no forced tool call (OpenAgenticFramework#628): asked once more
                # with the schema sent natively, as a step of its own.
                await self._log(
                    sink,
                    "The model does not accept a forced tool call; asking for the answer in its "
                    "JSON-schema mode instead.",
                )
                try:
                    answered = await run_structured(one_step, request, schema, native=True)
                except _NoStepLeft:
                    # No answer was given at all, so this is the step limit, not a bad answer.
                    return await self._limit(sink)
        except (KeyboardInterrupt, SystemExit, asyncio.CancelledError):
            raise
        except _NoStepLeft:
            return await self._fail(
                sink,
                "engine.output_invalid",
                "the answer did not match the output schema and no step was left to repair it",
            )
        except BaseException as failed:  # noqa: BLE001 - reported, never raised
            limit = _broker_limit(failed)
            if limit is not None:
                return await self._limit(sink, limit)
            if getattr(failed, "code", None) == "llm.structured_output_invalid":
                return await self._fail(
                    sink,
                    "engine.output_invalid",
                    "the answer did not match the output schema after one repair turn",
                )
            return await self._fail(sink, self._code_of(failed), self._reason(failed))
        if answered.responses[-1].stop_reason == "max_tokens":
            # The start of a list can match the schema as well as the whole list does.
            return await self._fail(sink, "engine.gave_up", _CUT_OFF)
        # Exactly the validated value, whatever its type: an array, a string or a number is the
        # answer the schema asked for, not something to wrap.
        return {"data": answered.value}

    async def _llm_completed(
        self,
        sink: EventSink,
        provider_id: str | None,
        model_name: str,
        response: ChatResponse,
        latency_ms: int,
        fallback_of: str | None = None,
    ) -> None:
        payload: dict[str, Any] = {
            "provider": provider_id,
            "requested_model": model_name,
            "answered_model": response.answered_model,
            "latency_ms": latency_ms,
            "usage": self._usage(response) or UNKNOWN_USAGE,
        }
        if fallback_of is not None:
            payload["fallback_of"] = fallback_of
        await self._send_optional(sink, "run.llm_call.completed", payload)

    async def _step(
        self,
        sink: EventSink,
        budget: StepBudget,
        model: ModelChoice,
        *,
        fallback_of: str | None = None,
    ) -> None:
        """Spend a step and write it down **before** the model call it is for, as
        ``run.llm_call.started`` (M07 section 2, oaf-kernel#176): it is what a resumed box counts,
        so a call in flight when a box died still counts. Always allowed, and required of an engine
        whose descriptor says ``can_resume`` (``REQUIRED_WHEN_RESUMABLE``), so it is sent whatever
        the descriptor's optional events. A fallback call, when there is one, comes through here
        too, naming the model it falls back from."""
        budget.take()
        await self._llm_started(sink, model, budget.total, fallback_of=fallback_of)

    async def _llm_started(
        self, sink: EventSink, model: ModelChoice, step: int, *, fallback_of: str | None = None
    ) -> None:
        """``run.llm_call.started``: only the closed schema's fields (M09
        ``LlmCallStartedPayload``), each a pinned identifier of the frozen definition, never text
        from the model or a tool. M9 refuses a pair the definition does not pin, so the model named
        is always the one called."""
        payload: dict[str, Any] = {
            "provider": model.provider_id,
            "requested_model": model.model_name,
            "step": step,
        }
        if fallback_of is not None:
            payload["fallback_of"] = fallback_of
        await self._send(sink, LLM_CALL_STARTED, payload)

    async def _log(self, sink: EventSink, line: str) -> None:
        """A log line: text for a person, from the model, a tool or the engine. It is only ever
        ``line``, so nothing written here can be read back as a marker."""
        # Bounded after masking, as a tool call's record is (OpenAgenticFramework#759): what the
        # model says between tool calls is the model's to size, and a line M09 refused ended the
        # box. A cut line says so, with its numbers (``harness.bounded``).
        payload = bound_event({"line": self._mask.mask(line)})
        self.logged.append(payload["line"])
        await self._send(sink, "run.log.appended", payload)

    async def _mark(self, sink: EventSink, marker: Marker) -> None:
        """A marker a later box reads (``harness.record``): the one writer of ``MARKER_FIELD``."""
        payload = self._masked(marker_payload(marker))
        if event_bytes(payload) > EVENT_LIMIT_BYTES:
            # **The marker is never cut; its ``line`` is** (OpenAgenticFramework#759). A later box
            # replays the marker exactly, but the line is text for a person that ``harness.record``
            # never reads, and it repeats the marker's whole body a second time. An asking call
            # whose marker cannot fit even so is refused before it reaches the ledger
            # (``_unstorable``); anything else still over is M09's to refuse, never cut here.
            fixed = event_bytes({**payload, "line": ""})
            room = EVENT_LIMIT_BYTES - fixed
            if room >= _MARKER_LINE_ROOM:
                empty = event_bytes({"line": ""})
                payload["line"] = bound_event({"line": payload["line"]}, budget=empty + room)[
                    "line"
                ]
        self.logged.append(payload["line"])
        await sink.emit(EngineEvent(type="run.log.appended", payload=payload))

    async def _limit(self, sink: EventSink, limit: LimitName = "max_steps") -> LimitReached:
        """A limit reached — ``max_steps`` counted here, ``max_spend`` refused by the broker: no
        further model call is made, and M09 turns ``run.limit.reached`` into the run's own
        transition, as it does for a stop, so no terminal engine event follows it."""
        await self._send(sink, "run.limit.reached", {"limit": limit})
        return LimitReached(limit=limit)

    # --- one tool call ---------------------------------------------------------------------------

    async def _finish_unanswered_calls(
        self,
        spec: EngineRunSpec,
        sink: EventSink,
        state: "_TurnState",
        recorded: list[Message],
        *,
        retaken: bool = True,
        turn: Message | None = None,
    ) -> list[Message] | Failed | Stopped | LimitReached:
        """Run the calls M9 holds an unspent approval for, from **M9's copy** of each call.

        **What this replaces, and why the first version could not work.** It used to look for the
        call in the replayed conversation and match it by `args_digest`. That could only act when
        exactly one content was unsettled and unambiguous, because arguments cannot say *which*
        occurrence of a repeated call a row belongs to -- and a real run has several writes in
        flight. Measured: it fired **zero** times in 253 model calls while 22 approvals went
        unspent. The call is now stored by M9 and served back per key, so there is nothing to match
        and nothing to guess.

        **One `getOperation` per row this box is about to run.** The list says *which* rows exist
        and carries no call -- its response model refuses one, because a proposed call is
        model-generated text about to be executed and so outside content, exactly as a result is.
        So the call is fetched by key, and only for a row M9 serves it for: `intended`, still
        gated, approval `approved` and unspent.

        **The box checks what it was served rather than trusting it.** `args_digest` is on the row,
        so this hashes the served `input` and **declines to execute on a mismatch** -- that makes
        "the right call was served" this box's measurement instead of M9's claim, and it is the
        guard that holds if either side is wrong. A mismatch is reported and the row is left for a
        person, never executed and never silently skipped.

        **Nothing here decides whether the call may happen.** It re-proposes the same intent under
        the same key; M9 answers `proceed` and spends the approval, or `await_approval`, or
        `rejected`, exactly as for a first attempt. The engine takes no new authority, which is why
        a row whose `proceeded` is already true **is asked about and serves no call** -- M9
        withholds it, because such a row may have dispatched and is M9's to reconcile. This asks
        per row and lets M9 decide; it does not decide for itself which rows are eligible.

        **An interrupted write of the turn being retaken is asked about again too**
        (oaf-engines#29). A box that died with a write in flight left a row nobody can call done.
        Left to the model, the same write came back in other words, which is another key and so a
        second effect. The call this box recorded is proposed again under **its own** key: M9 then
        reconciles it, asks a person or says it was refused, and never answers with a blind second
        send.
        """
        outcome = await self._show_results_not_remembered(
            spec, sink, state, recorded, turn, retaken=retaken
        )
        if outcome is not None:
            return outcome
        if not self._unsettled:
            return list(recorded)
        if self._ledger is None:
            self._ledger = self._build_ledger(spec)
        ours = {c.key: c for c in self._stored_calls if retaken and self._owed(c)}
        # Ordered by item so a batch runs in the order the calls were proposed.
        for content, _item in sorted(self._unsettled.items(), key=lambda kv: kv[1]):
            tool_id, schema_version, digest = content
            # **The whole content, and it must still write.** Matching on `tool_id` alone was a
            # P1: a tool that is now non-writing would be run by `_run_call` directly, with no
            # ledger and so no authorisation, and a tool at a different schema version makes
            # different content, so `_item_for` would allocate a second key and leave this
            # approved row available -- the same effect twice once both proceed.
            offered = next(
                (
                    t
                    for t in state.offered.values()
                    if t.pin.tool_id == tool_id and t.pin.schema_version == schema_version
                ),
                None,
            )
            if offered is None or not offered.writes:
                continue
            if tool_id in WORKING_TREE_TOOL_IDS and offered.pin.package is None:
                # **Not from the stored copy: the tree it commits is gone.** This box cloned the
                # checkout afresh, and the files an earlier box wrote lived only in that box, so
                # the stored ``git.open_pull_request`` answered ``git.nothing_to_commit``, spent
                # the approval, and the model's next attempt asked a person again (the phase 3
                # exit run on glue 1ac02ae, after #74 made every re-claimed box resume). Left
                # unsettled, the model writes the files again and proposes the same call, which
                # reuses this row's item and so the approval granted for it.
                await self._send_optional(
                    sink,
                    "run.progress.reported",
                    {
                        "message": (
                            f"the approved {tool_id} call is made again by the model: it commits "
                            "the working tree, which this box cloned afresh"
                        )
                    },
                )
                continue
            key = self._unsettled_keys.get(content)
            if key is None:
                continue  # no key for this row: nothing to ask about, and none is composed
            row = await self._ledger.get_operation(key)
            if not isinstance(row, Mapping):
                continue
            served = row.get("proposed_call")
            approved = isinstance(served, Mapping)
            if not isinstance(served, Mapping):
                # M9 serves it only for a gated, approved, unspent row. Any other row is asked
                # about only with the call this run itself recorded.
                if key not in ours:
                    continue
                if ours[key].cut or args_digest(dict(ours[key].input)) != digest:
                    # Only a shortened or masked copy is left, which must not be sent. The model
                    # is told, so it looks before it makes the write again.
                    call = ToolCallPart(
                        id=stored_call_id(key),
                        name=offered.name,
                        arguments=dict(ours[key].input),
                    )
                    if not _has_result(state.history, call.id):
                        lost = ToolResult(
                            error=ToolError(code=OUTCOME_UNKNOWN, message=_STOPPED_IN_CALL),
                            outcome_unknown=True,
                            untrusted=False,
                        )
                        recorded.append(Message(role="assistant", parts=[call]))
                        recorded.append(Message(role="tool", parts=[self._result_part(call, lost)]))
                    continue
                served = {"schema_version": ours[key].schema_version, "input": ours[key].input}
            given = served.get("input")
            if not isinstance(given, Mapping):
                continue
            if served.get("schema_version") != schema_version:
                continue  # a call for another version of this tool is not this row's call
            if args_digest(dict(given)) != digest:
                await self._send_optional(
                    sink,
                    "run.progress.reported",
                    {
                        "message": (
                            f"the stored call for {tool_id} does not match the digest its ledger "
                            "row records, so it was not run"
                        )
                    },
                )
                continue
            call = ToolCallPart(id=stored_call_id(key), name=offered.name, arguments=dict(given))
            answered_as = {call.id, legacy_stored_call_id(key)}
            answered = any(
                isinstance(part, ToolResultPart) and part.tool_call_id in answered_as
                for message in state.history
                for part in message.parts
            )
            first = self._already_made.get(content)
            if first is not None:
                # **Already made** (oaf-engines#26). The model asked for the same create twice in
                # one turn and a person approved both; running the leftover one makes a duplicate
                # nobody asked for. The model is shown what the first call made, and the row is let
                # go: the same call made again is the first one replayed, never this approval.
                self._unsettled.pop(content, None)
                self._replay[content] = [first.item]
                made = None if answered else await self._ledger.get_operation(first.key)
                if isinstance(made, Mapping) and made.get("state") == "succeeded":
                    result = stored_result(
                        made.get("result"), None, from_outside(offered.descriptor)
                    )
                    recorded.append(Message(role="assistant", parts=[call]))
                    recorded.append(Message(role="tool", parts=[self._result_part(call, result)]))
                    await self._send_optional(
                        sink,
                        "run.progress.reported",
                        {
                            "message": (
                                f"a second approved {tool_id} call is the same as one already "
                                "made, so it was not run"
                            )
                        },
                    )
                continue
            if answered:
                continue
            await self._send_optional(
                sink,
                "run.progress.reported",
                {
                    "message": (
                        f"running the approved {tool_id} call this run already proposed"
                        if approved
                        else f"checking the {tool_id} call this run was stopped in"
                    )
                },
            )
            # **Written before the call runs.** The call can put the run back to ``waiting`` (an
            # assistant tool that asks the person something), and a waiting run has its box
            # stopped -- before this turn reaches memory. The result then lives only in M9's
            # ledger, and without this marker the next box cannot tell that it is owed: it asked
            # the model again, got the same call reworded, and spent the run on approvals (#76).
            fitted = self._fitted_call(key, offered, given)
            if fitted is not None:
                await self._mark(sink, fitted)
            part, opened = await self._run_call(
                sink, spec, state.runner, state.offered, call, admitted=True
            )
            # **Recorded before the next row is tried.** A later call that raises must not take
            # earlier results with it: their effects have happened, and a result that exists only
            # in a local list is lost on the way out. Appending as we go is also what makes the
            # pair well-formed -- an assistant turn holding the call, then its result.
            recorded.append(Message(role="assistant", parts=[call]))
            recorded.append(Message(role="tool", parts=[part]))
            if opened is not None:
                state.pull_request = opened
            if self._stop is not None:
                return Stopped(reason=self._stop)
        return list(recorded)

    def _used_approval(self, seq: int) -> dict[str, Any]:
        """The approval input ``seq`` was, when a box was stopped after using it: M9 lists a used
        approval as an empty input, and closing it as one that carries nothing left the writes of
        its turn unaccounted for. Rebuilt from the confirming call that turn made, so the turn in
        memory is the one the person's approval started. Empty when no such call was recorded."""
        for call in self._stored_calls:
            if call.asked_in == seq and isinstance(call.input.get("action_id"), str):
                return {"approved_action_id": call.input["action_id"]}
        return {}

    def _owed(self, call: PriorStoredCall | PriorRead | PriorChild) -> bool:
        """Whether ``call`` belongs to a turn no earlier box finished. A finished input's turn is
        in memory already, or its thread no longer reaches back that far."""
        return call.asked_in == 0 or call.asked_in > self._inputs_done

    async def _show_results_not_remembered(
        self,
        spec: EngineRunSpec,
        sink: EventSink,
        state: "_TurnState",
        recorded: list[Message],
        turn: Message | None = None,
        *,
        retaken: bool = True,
    ) -> Stopped | None:
        """Show the model the result of each stored call an earlier box ran and never remembered.

        **The defect** (OpenAgenticFramework#76, measured on glue 7551221 with oaf-engines#74 in
        it). A resumed box ran the stored ``agents.request_test_run`` call; the call asked the
        person to approve the test (an ``assistant_change``), which put the run back to
        ``waiting``, and the box was stopped before its turn was remembered. The result -- "waiting
        for approval, action ``pact_...``" -- was in M9's ledger and nowhere else. The next box
        re-took the input, the model asked to test again in new words (a new digest, so a new
        approval), and that went round once per approval until ``max_steps``. The person's approval
        of the first test arrived as the next input and was never reached.

        **Nothing is run here.** The call already happened; this reads the row M9 holds for it
        (``getOperation``) and hands the model the stored result, or the stored error, as the
        result of the call the marker names. Only a row M9 records as **settled** is shown. An
        unsettled one is the next loop's to run, or M9's to reconcile.

        A row that cannot be read is left out rather than guessed at: the model then works without
        that result, which is what every box did before this.

        **What it read and whom it asked is shown too** (oaf-engines#24), each at its place among
        the writes, when this is the turn being retaken: a read from its own event, an agent's
        answer from the same child, reached by its key and never started a second time.
        """
        reads: Sequence[PriorRead] = self._prior_reads if retaken else ()
        children: Sequence[PriorChild] = self._prior_children if retaken else ()
        if retaken:
            self._prior_reads, self._prior_children = (), ()
        if not (self._stored_calls or reads or children):
            return None
        if self._stored_calls and self._ledger is None:
            self._ledger = self._build_ledger(spec)
        # The turn being retaken, if it reached memory all the same. Only that one is looked at: the
        # same call in an older turn, made or refused, says nothing about this one. A one-shot
        # run's thread holds other runs' turns, so there the call is shown.
        in_memory: list[Any] = []
        if turn is not None and spec.definition.long_lived:
            asked = [i for i, m in enumerate(state.history) if m.role == "user"]
            # The message before this one may say the same ("send it" twice): then the turn in
            # memory is that one's. Shown twice is harmless; left out, the work is done again.
            said = _plain(turn)
            if asked and _plain(state.history[asked[-1]]) == said and said != self._last_answered:
                in_memory = [part for m in state.history[asked[-1] :] for part in m.parts]
        there = {
            (part.name, args_digest(dict(part.arguments)))
            for part in in_memory
            if isinstance(part, ToolCallPart)
        }
        # Saving a file writes nothing outside the run, so it has no ledger row and is one of the
        # reads: the file is still this run's output, also when its turn is in memory already.
        for read in reads:
            saver = next(
                (t.descriptor for t in state.offered.values() if t.pin.tool_id == read.tool_id),
                None,
            )
            if saver is None or not self._owed(read):
                continue
            saved = _saved_file(saver, stored_result(read.output, read.error, True))
            if saved is not None and saved not in self.saved_files:
                self.saved_files.append(saved)
        # In memory a tool is named by its id, an agent as ``agent.<id>`` (``tool_ids``).
        reads = [r for r in reads if (r.tool_id, args_digest(dict(r.input))) not in there]
        children = [c for c in children if (f"agent.{c.content[0]}", c.content[2]) not in there]
        earlier: list[PriorStoredCall | PriorRead | PriorChild] = [
            *self._stored_calls,
            *(r for r in reads if self._owed(r)),
            *(c for c in children if self._owed(c)),
        ]
        for prior in sorted(earlier, key=lambda call: call.at):
            if isinstance(prior, PriorRead):
                await self._show_read(spec, sink, state, recorded, prior)
                continue
            if isinstance(prior, PriorChild):
                await self._show_child(spec, sink, recorded, prior)
                if self._stop is not None:
                    return Stopped(reason=self._stop)
                continue
            assert self._ledger is not None
            state_now = self._write_states.get(prior.key)
            if state_now is None or state_now in UNSETTLED_STATES or not self._owed(prior):
                continue
            call_id = stored_call_id(prior.key)
            answered_as = {call_id, legacy_stored_call_id(prior.key)}
            if any(
                isinstance(part, ToolResultPart) and part.tool_call_id in answered_as
                for message in [*state.history, *recorded]
                for part in message.parts
            ):
                continue  # remembered after all, or already shown in this box
            offered = next(
                (
                    t
                    for t in state.offered.values()
                    if t.pin.tool_id == prior.tool_id
                    and t.pin.schema_version == prior.schema_version
                ),
                None,
            )
            if offered is None:
                continue  # no name this run can show the call under
            if any(
                isinstance(part, ToolCallPart)
                and part.name in (offered.name, prior.tool_id)
                and dict(part.arguments) == dict(prior.input)
                for part in in_memory
            ):
                # Remembered under the model's own call id: a call from the ordinary loop whose
                # turn reached memory before its box was stopped (oaf-orchestrator#151).
                continue
            row = await self._ledger.get_operation(prior.key)
            if not isinstance(row, Mapping) or row.get("state") in UNSETTLED_STATES:
                continue
            result = stored_result(
                row.get("result"), row.get("error"), from_outside(offered.descriptor)
            )
            call = ToolCallPart(id=call_id, name=offered.name, arguments=dict(prior.input))
            await self._send_optional(
                sink,
                "run.progress.reported",
                {
                    "message": (
                        f"the {prior.tool_id} call an earlier box ran was not remembered; "
                        "showing its stored result"
                    )
                },
            )
            recorded.append(Message(role="assistant", parts=[call]))
            recorded.append(Message(role="tool", parts=[self._result_part(call, result)]))
            # What the call made is still this run's output: the model has no reason to call again.
            saved = _saved_file(offered.descriptor, result)
            if saved is not None and saved not in self.saved_files:
                self.saved_files.append(saved)
            if prior.tool_id == "git.open_pull_request" and result.error is None:
                state.pull_request = await self._pull_request(spec, result) or state.pull_request
            if self._turn_guard is not None and prior.tool_id in CARD_TOOLS:
                # The run waited on this card and is running again, so it was answered; the answer
                # is a later input, and an edit before then would undo it (OpenAgenticFramework#29).
                confirmed = prior.input.get("action_id")
                if confirmed is None:
                    self._turn_guard.answered((result.output or {}).get("action_id"))
                else:
                    self._turn_guard.used(confirmed)
            if result.untrusted and not self._marked_untrusted:
                self._marked_untrusted = True
                await self._send(
                    sink,
                    "run.input.marked_untrusted",
                    {"source": "tool_result", "ref": f"{prior.tool_id}:{call_id}"},
                )
            if self._stop is not None:
                return Stopped(reason=self._stop)
        return None

    async def _show_read(
        self,
        spec: EngineRunSpec,
        sink: EventSink,
        state: "_TurnState",
        recorded: list[Message],
        prior: PriorRead,
    ) -> None:
        """Give the model what an earlier box read, instead of reading it again. Only a tool this
        run still offers, and only one that writes nothing."""
        offered = next(
            (
                t
                for t in state.offered.values()
                if t.pin.tool_id == prior.tool_id
                and t.pin.schema_version == prior.schema_version
                and not t.writes
            ),
            None,
        )
        if offered is None:
            return
        # Outside content stays outside: what the event says, or what the tool is.
        outside = prior.untrusted or from_outside(offered.descriptor)
        result = stored_result(prior.output, prior.error, outside)
        if prior.tool_id in WEB_READS:
            # A page whose record was cut was read all the same, so the run did not go without.
            unread = _unread(result) if prior.output or prior.error is not None else None
            self.web_reads.append((_host_of(prior.input.get("url")), unread))
        if prior.cut:
            return
        call = ToolCallPart(
            id=stored_call_id(f"{spec.run_id}:read:{prior.at}"),
            name=offered.name,
            arguments=dict(prior.input),
        )
        recorded.append(Message(role="assistant", parts=[call]))
        recorded.append(Message(role="tool", parts=[self._result_part(call, result)]))
        await self._send_optional(
            sink,
            "run.progress.reported",
            {"message": f"using the {prior.tool_id} result from before the restart"},
        )
        if outside and not self._marked_untrusted:
            self._marked_untrusted = True
            await self._send(
                sink,
                "run.input.marked_untrusted",
                {"source": "tool_result", "ref": f"{prior.tool_id}:{call.id}"},
            )

    async def _show_child(
        self, spec: EngineRunSpec, sink: EventSink, recorded: list[Message], prior: PriorChild
    ) -> None:
        """Give the model the answer of an agent an earlier box asked: the same child by its own
        key, waited for if it still runs. Without it the model asked again in other words, which is
        another key and a second child, and a child may write."""
        agent, version, digest = prior.content
        name = next(
            (n for n, r in self._children.items() if (r.id, r.version) == (agent, version)), None
        )
        if name is None or prior.input is None:
            return
        call = ToolCallPart(
            id=stored_call_id(f"{spec.run_id}:child:{prior.index}"),
            name=name,
            arguments=dict(prior.input),
        )
        if args_digest(dict(prior.input)) != digest:
            # Only a shortened or masked copy is left: sent under the same key it is another
            # request, which M9 refuses. The model is told, so it looks before it asks again.
            lost = ToolResult(
                error=ToolError(code=OUTCOME_UNKNOWN, message=_STOPPED_IN_CALL),
                outcome_unknown=True,
                untrusted=False,
            )
            part = self._result_part(call, lost)
        else:
            await self._send_optional(
                sink,
                "run.progress.reported",
                {"message": "getting the answer of an agent asked before the restart"},
            )
            part = await self._ask_child(spec, sink, call, prior.index)
        recorded.append(Message(role="assistant", parts=[call]))
        recorded.append(Message(role="tool", parts=[part]))

    async def _run_call(
        self,
        sink: EventSink,
        spec: EngineRunSpec,
        runner: ToolRunner | None,
        offered: dict[str, OfferedTool],
        call: ToolCallPart,
        *,
        admitted: bool = False,
    ) -> tuple[ToolResultPart, dict[str, Any] | None]:
        """Run one call and report it; answer the tool result for the model, and the pull request
        when this call opened one.

        A **read** tool runs directly. A **write/act** tool goes through M09's ledger
        (``minimal.ledger``): ``beginOperation`` first and M09's answer decides, approvals
        included. Never raises for the tool's sake (rule 3): an unknown name, a runner that raised,
        a tool that failed and a call a person rejected all come back as an error result the agent
        reads. Only M09 may stop the box from here — a stale claim or a revoked credential (C43).

        ``admitted``: the turn guard let this call through when it was first proposed, and an
        earlier box may have made it, so the guard is told and cannot refuse it now.
        """
        tool = offered.get(call.name)
        if tool is None or runner is None:
            # Reported like any other call: every call the model makes is a row of the run's
            # history. The tool id is the name the model used, since it names no offered tool,
            # and there is no schema version to report.
            result = unknown_tool_result(call.name)
            self.returned_to_agent.append(result)
            await self._report_call(sink, call.name, None, dict(call.arguments), result, None)
            return self._result_part(call, result), None

        tool_call = tool.call(dict(call.arguments))
        if tool.writes:
            unstorable = self._unstorable(tool, tool_call.input)
            if unstorable is not None:
                # Refused before ``beginOperation`` (OpenAgenticFramework#759): nothing reaches
                # M09, no card is shown, and the model reads why. Reported here, since no
                # executor line will be. Before the turn guard, so a request that was never
                # made does not count as one of the turn's test runs.
                self.returned_to_agent.append(unstorable)
                await self._send_optional(
                    sink,
                    "run.tool_call.started",
                    {
                        "tool_id": tool_call.tool_id,
                        "schema_version": tool_call.schema_version,
                        "input": tool_call.input,
                    },
                )
                await self._report_call(
                    sink,
                    tool_call.tool_id,
                    tool_call.schema_version,
                    tool_call.input,
                    unstorable,
                    None,
                )
                return self._result_part(call, unstorable), None
        guard = self._turn_guard if tool.descriptor.package == ASSISTANT_PACKAGE else None
        if guard is not None:
            refused = guard.admit(tool_call.tool_id, tool_call.input)
            if refused is not None and not admitted:
                # Past the turn's budget (OpenAgenticFramework#637): the call is not made, so
                # nothing reaches M09 or the box. Reported here, since no executor line will be.
                self.returned_to_agent.append(refused)
                await self._send_optional(
                    sink,
                    "run.tool_call.started",
                    {
                        "tool_id": tool_call.tool_id,
                        "schema_version": tool_call.schema_version,
                        "input": tool_call.input,
                    },
                )
                await self._report_call(
                    sink,
                    tool_call.tool_id,
                    tool_call.schema_version,
                    tool_call.input,
                    refused,
                    None,
                )
                return self._result_part(call, refused), None
        # The assistant's executor reports its own line per public call (oaf-box
        # ``REPORTS_TOOL_CALLS``); a second pair from here would show one call twice.
        reports_itself = tool.descriptor.package == ASSISTANT_PACKAGE
        if not reports_itself:
            await self._send_optional(
                sink,
                "run.tool_call.started",
                {
                    "tool_id": tool_call.tool_id,
                    "schema_version": tool_call.schema_version,
                    "input": tool_call.input,
                },
            )
        ledger_key: str | None = None
        if tool.writes:
            digest = args_digest(tool_call.input)
            content = (tool.pin.tool_id, tool.pin.schema_version, digest)
            # The same write again while an earlier one of it is still unsettled (its outcome
            # unknown) reuses that call's item, so M09 answers for the entry it already holds —
            # reconcile, a person, or the stored result — instead of a fresh key and ``proceed``,
            # which would send the write a second time. A settled call frees its content: two
            # identical writes the agent means to make are two items, two keys.
            # After a resume, an identical write an earlier box settled is replayed under its own
            # item, so M09 hands back the stored result rather than running it again.
            item, fresh = await self._item_for(spec, content)
            if self._ledger is None:
                self._ledger = self._build_ledger(spec)
            result, ledger_key, settled, item = await self._propose(
                spec=spec,
                sink=sink,
                runner=runner,
                tool=tool,
                tool_call=tool_call,
                digest=digest,
                content=content,
                item=item,
                fresh=fresh,
            )
            if settled:
                self._unsettled.pop(content, None)
            else:
                self._unsettled[content] = item
        else:
            result = await run_tool(runner, tool_call)
        if guard is not None:
            # What the model is shown, with a note when the call repeats a failure or undoes an
            # addition of this turn. The ledger keeps the result as the tool answered it.
            result = guard.annotate(tool_call.tool_id, tool_call.input, result)
        self.returned_to_agent.append(result)
        saved = _saved_file(tool.descriptor, result)
        if saved is not None and saved not in self.saved_files:
            self.saved_files.append(saved)
        if tool_call.tool_id in WEB_READS and not reports_itself:
            self.web_reads.append((_host_of(tool_call.input.get("url")), _unread(result)))
        if reports_itself:
            await self._forward_assistant_lines(sink)
        else:
            await self._report_call(
                sink,
                tool_call.tool_id,
                tool_call.schema_version,
                tool_call.input,
                result,
                ledger_key,
            )
        if result.untrusted and not self._marked_untrusted:
            # Rule 7: required of every engine, the first time a run reads outside content, and
            # once — for read tools too, which never reach the ledger. M09 records it; it is not
            # optional, so it does not depend on the descriptor.
            self._marked_untrusted = True
            await self._send(
                sink,
                "run.input.marked_untrusted",
                {"source": "tool_result", "ref": f"{tool_call.tool_id}:{call.id}"},
            )

        opened: dict[str, Any] | None = None
        if tool_call.tool_id == "git.open_pull_request" and result.error is None:
            opened = await self._pull_request(spec, result)
        return self._result_part(call, result), opened

    def _unstorable(self, tool: Any, given: Mapping[str, Any]) -> ToolResult | None:
        """The error result for an asking call whose stored-call marker cannot fit M09's event
        limit, else ``None``.

        The marker carries the call's whole input, and a resumed box replays it exactly, so it
        cannot be cut (OpenAgenticFramework#759). Written after M09 has answered for the item and
        before the tool runs, a marker M09 refused ended the box with the card half made. So the
        call is measured first, as ``_mark`` will send it (masked, its ``line`` cut to the least
        room, a key longer than any M09 issues), and one that cannot fit is never proposed.
        """
        if not _marks_stored_call(tool, given):
            return None
        marker = stored_call_marker(_KEY_STAND_IN, tool.pin.tool_id, tool.pin.schema_version, given)
        needed = event_bytes(self._masked({MARKER_FIELD: dict(marker), "line": ""}))
        needed += _MARKER_LINE_ROOM
        if needed <= EVENT_LIMIT_BYTES:
            return None
        size = event_bytes(dict(given))
        return ToolResult(
            error=ToolError(
                code="run.event_too_large",
                message=(
                    f"This request was not made: its input is {size} bytes, and a request that "
                    "asks a person is stored whole so the run can resume, which allows about "
                    f"{EVENT_LIMIT_BYTES - (needed - size)} bytes. Ask again with a smaller input."
                ),
            ),
            untrusted=False,
        )

    async def _item_for(self, spec: EngineRunSpec, content: Content) -> tuple[int, bool]:
        """The item index this call goes under, and whether it is a fresh one.

        Three answers, in order, and the order is the correctness:

        1. **This box's own record.** An unsettled call of the same content reuses its item, so M09
           answers for the entry it already holds -- reconcile, a person, or the stored result --
           instead of a fresh key and ``proceed``, which would send the write a second time. A
           settled call is replayed under its own item so M09 hands back the stored result. A
           settled content otherwise frees itself: two identical writes the agent means to make are
           two items and two keys.
        2. **The run's ledger rows, then the same lookup again.** Nothing matching in the record is
           what a lost marker produces -- a marker is written only after ``beginOperation`` returned
           the key, so a box that died in that window left a row no marker names. The rows are read
           and **the lookup is repeated**. Without that second lookup this falls straight through to
           (3), which is the version of this change a review round rejected: it read the key and
           then allocated a different one, so the effect happened twice. The ledger's protection
           lives in the key, so an engine that moves off the key gives it up.
        3. **A fresh index**, for content that matches nothing anywhere. ``_adopt_ledger_items`` has
           already moved ``_next_item`` past every index this step holds, so it is free.

        Extracted so this is testable on its own. The tool loop's own harness keeps write/act calls
        off the ledger by design (S10-5), and the resume path through it therefore cannot show which
        index a call went under -- which is how the rejected version passed a full suite.
        """
        item = self._unsettled.get(content)
        if item is None and self._replay.get(content):
            item = self._replay[content].pop(0)
        if item is None:
            await self._adopt_ledger_items(spec)
            item = self._unsettled.get(content)
            if item is None and self._replay.get(content):
                item = self._replay[content].pop(0)
        if item is not None:
            return item, False
        item = self._next_item
        self._next_item += 1
        return item, True

    async def _propose(
        self,
        *,
        spec: EngineRunSpec,
        sink: Any,
        runner: Any,
        tool: Any,
        tool_call: Any,
        digest: str,
        content: tuple[str, int, str],
        item: int,
        fresh: bool,
    ) -> tuple[Any, str | None, bool, int]:
        """Record the intent and make the call; on a mismatch, say which row holds the index.

        **A resumed box can land on an index M09 already holds.** It rebuilds its items from its own
        ``oaf.write`` markers (``harness.record``), and a marker can only be written AFTER
        ``beginOperation`` returns the key -- so a box that died in that window left an ``intended``
        row with no marker. ``_next_item`` lands back on it, the model's new answer digests
        differently, and M09 refuses: a recorded intent may not be rewritten.

        **This does not step over the index, and two review rounds are why.** Taking the next index
        instead looked safe and is not:

        * ``through_ledger`` writes the marker, runs the tool and completes the operation. A
          mismatch raised anywhere in there -- not only by ``beginOperation`` -- would have been
          read as a collision, and the tool would have run a second time. One effect became two.
        * Two boxes on one run collide on an index by design; that collision is what
          ``(run_id, step_id, item_index)`` exists to produce. A box that answers it by taking the
          next index converts the ledger's refusal into permission, and both boxes proceed.
        * ``fresh`` only means this box has no ``_unsettled`` or ``_replay`` entry. It says nothing
          about what M09 has seen -- which is precisely the case this docstring opens with.

        So the run stops here, as it did before, but **legibly**: the orphan is read by the key the
        refusal carries and the reason names what holds the index. Fixing it for real means the
        engine replaying its recorded transcript rather than asking the model again, which needs a
        read that lets a resumed box enumerate its run's operations (oaf-engines#42).
        """
        if self._ledger is None:
            self._ledger = self._build_ledger(spec)
        intent = OperationIntent(
            run_id=spec.run_id,
            step_id=spec.step_id or spec.run_id,
            item_index=item,
            tool=tool.pin,
            fencing=spec.fencing,
            args_digest=digest,
            # **The call, not only its digest** (oaf-orchestrator#135). A digest identifies
            # arguments and cannot reproduce them, so M9 could not serve a gated call back to the
            # box that replaces this one -- and the model, asked again, proposes different words.
            proposed_call=ProposedCall(
                schema_version=tool_call.schema_version, input=tool_call.input
            ),
        )
        try:
            result, ledger_key, settled = await through_ledger(
                ledger=self._ledger,
                runner=runner,
                descriptor=tool.descriptor,
                intent=intent,
                call=tool_call,
                records=LedgerRecords(self.ledger_calls, self.completions),
                on_decided=self._write_marker(sink, item, content, tool, tool_call.input),
            )
        except ApiError as refused:
            if refused.code == CONVERSATION_CLOSED:
                # **The conversation ended under this turn** (oaf-engines#99). A save that
                # completes an onboarding profile ends its conversation at once (M15, amended
                # 2026-11-26), and from then on M9's gate, which reads the assistant's definition
                # from M15 for every write/act call, answers ``beginOperation`` with this 409.
                # The model is still mid-turn and may propose another write; that refusal used to
                # leave the box as "a code this release does not name" and exit 70, so a wizard
                # that had just succeeded showed as a failed run. Nothing began (M09 wrote no
                # row), so the call goes back to the model as a tool error, the turn ends with its
                # answer, and M9 ends the run at idle as it does for every completed onboarding.
                return (
                    ToolResult(
                        error=ToolError(code=CONVERSATION_CLOSED, message=CONVERSATION_CLOSED_LINE),
                        untrusted=False,
                    ),
                    None,
                    True,
                    item,
                )
            if refused.code == LEDGER_UNREACHABLE:
                # **One write's ledger call went unanswered** (OpenAgenticFramework#627).
                # ``BoxLedger`` retried ``beginOperation`` or ``completeOperation`` and gave up, and
                # that ended the box with "the box could not go on: <a code this release does not
                # name> (http=503)" and exit 70, for a single call. It is that call's error result
                # instead, saying its outcome is unknown, and the run goes on. Left **unsettled**:
                # the same write proposed again reuses this item, so M09 answers for whatever row
                # it holds (reconcile, a person, the stored result) and the write is never made
                # twice. A box whose API is really gone still stops, at its next event or call.
                return (
                    ToolResult(
                        error=ToolError(
                            code="platform.unavailable", message=LEDGER_UNREACHABLE_LINE
                        ),
                        untrusted=False,
                    ),
                    None,
                    False,
                    item,
                )
            if refused.code != INTENT_MISMATCH:
                raise
            raise await self._mismatch(refused, item=item, tool=tool, fresh=fresh) from None
        return result, ledger_key, settled, item

    async def _mismatch(self, refused: ApiError, *, item: int, tool: Any, fresh: bool) -> ApiError:
        """The same refusal, with what holds the index added to it.

        The key comes from M09 (``error("run_operation.intent_mismatch", key=key)``), so the row can
        be read without deriving a key this engine has no way to build.

        **Nothing here may replace the refusal the caller is already raising.** The read is on an
        error path: if it raises, is refused, or the ledger predates it, the original is raised
        unchanged. A diagnostic that can mask the fault it describes is worse than none.
        """
        details = dict(refused.details) if isinstance(refused.details, dict) else {}
        key = details.get("key")
        reason = "unreadable_row"
        state: object | None = None
        read = getattr(self._ledger, "get_operation", None)
        if callable(read) and isinstance(key, str):
            try:
                row = await read(key)
            except Exception:
                # Including ApiError: this path exists to explain a refusal, never to add one.
                row = None
            if isinstance(row, dict):
                state = row.get("state")
                reason = _held_by(row.get("tool"), tool.pin)
        return ApiError(
            refused.code,
            status=refused.status if type(refused.status) is int else 409,
            details={
                **details,
                "item_index": item,
                "reason": reason,
                "state": state,
                # Not freshly allocated: it came from this box's own record OR from a ledger
                # row it did not write (oaf-engines#42). Either way the index was already
                # spoken for by this content, which is what a reader of this needs to know.
                "reused_index": not fresh,
            },
        )

    def _fitted_call(self, key: str, tool: Any, given: Mapping[str, Any]) -> Marker | None:
        """The stored-call marker of a write that asks nobody: whole when it fits one event, else
        with its input shortened and marked ``cut``, so a later box can show the call but never
        make it from the copy. ``None`` when no useful copy fits."""

        pin = tool.pin
        marker = stored_call_marker(key, pin.tool_id, pin.schema_version, given)
        if self._fits(marker):
            return marker
        short = bound_event({"input": dict(given)}, budget=_CUT_INPUT_BYTES)["input"]
        if not isinstance(short, Mapping):
            return None
        marker = stored_call_marker(key, pin.tool_id, pin.schema_version, short, cut=True)
        return marker if self._fits(marker) else None

    def _fits(self, marker: Marker) -> bool:
        """Whether ``marker`` fits one event, as ``_mark`` sends it."""
        size = event_bytes(self._masked({MARKER_FIELD: marker, "line": ""}))
        return size + _MARKER_LINE_ROOM <= EVENT_LIMIT_BYTES

    def _write_marker(
        self,
        sink: EventSink,
        item: int,
        content: tuple[str, int, str],
        tool: Any = None,
        given: Mapping[str, Any] | None = None,
    ) -> Callable[[str], Awaitable[None]]:
        """What ``through_ledger`` calls once M09 has answered for a new item and before the tool
        runs: the record of which call the item is, for a resumed box (``harness.record``).

        **An assistant tool that asks a person is also marked as a stored call**
        (oaf-orchestrator#151). Its question puts the run in ``waiting`` and the box is stopped
        before this turn reaches memory, so its answer ("waiting for approval, action
        ``pact_...``") lives only in M9's ledger. A gated call reaches that ledger through
        ``_finish_unanswered_calls``, which writes this marker; since the publish and test-run
        requests carry ``approval_off`` (OpenAgenticFramework#529) they run here instead, and
        without the marker the next box re-took the input, the model asked again in new words (a
        new digest, so a new card), and the approval -- the run's next input -- was never reached.
        With it, ``_show_results_not_remembered`` hands the next box the stored answer, the model
        finishes the input, and the box takes the approval.

        **So is every other write** (oaf-engines#29): a box stopped later in the same turn, for
        any reason, left the next one unable to say what had been done, and the model did it again
        in other words. Not in a run that keeps no data, whose events must not hold the input.
        """

        # An unsettled write of an earlier input, proposed again in this one: it is settled here, so
        # it is written down again as this input's. Left under the earlier one, the next box would
        # neither show nor replay it, and the same call would go out twice.
        taken_over = (
            self._unsettled.get(content) == item
            and self._write_inputs.get(item, self._input_now) < self._input_now
        )

        async def mark(key: str) -> None:
            again = taken_over and self._write_inputs.get(item) != self._input_now
            if item in self._marked_items and not again:
                return
            self._marked_items.add(item)
            self._write_inputs[item] = self._input_now
            await self._mark(sink, write_marker(item, key, content))
            if tool is None or given is None:
                return
            if _marks_stored_call(tool, given):
                marker = stored_call_marker(key, tool.pin.tool_id, tool.pin.schema_version, given)
            else:
                fitted = None if self._keeps_no_data else self._fitted_call(key, tool, given)
                if fitted is None:
                    return
                marker = fitted
            await self._mark(sink, marker)

        return mark

    async def _report_call(
        self,
        sink: EventSink,
        tool_id: str,
        schema_version: int | None,
        tool_input: dict[str, Any],
        result: ToolResult,
        ledger_key: str | None,
    ) -> None:
        """``run.tool_call.completed`` for one call (M09 section 4), when the descriptor
        declares it. A write/act call names its ledger key, so the run view can join the call to
        its operation."""
        event: dict[str, Any] = {
            "tool_id": tool_id,
            "schema_version": schema_version,
            "input": tool_input,
            "untrusted": result.untrusted,
        }
        if ledger_key:
            event["ledger_key"] = ledger_key
        if result.error is not None:
            event["error"] = {"code": result.error.code, "message": result.error.message}
        else:
            event["output"] = result.output or {}
        await self._send_optional(sink, "run.tool_call.completed", event)

    async def _pull_request(self, spec: EngineRunSpec, result: ToolResult) -> dict[str, Any] | None:
        """``{number, url, branch, head_sha}`` for ``run.output.produced``'s ``data.pull_request``
        (the slice 2 demo). ``branch`` is the run's own; ``head_sha`` its local head, read after
        the tool pushed it, and left out if it cannot be read."""
        output = result.output or {}
        number, url = output.get("number"), output.get("url")
        if not isinstance(number, int) or not isinstance(url, str):
            return None
        pull: dict[str, Any] = {"number": number, "url": url}
        if spec.checkout is not None and spec.checkout.branch is not None:
            pull["branch"] = spec.checkout.branch
        sha = await self._head_sha_of(spec)
        if sha is not None:
            pull["head_sha"] = sha
        return pull

    def _result_part(self, call: ToolCallPart, result: ToolResult) -> ToolResultPart:
        # Masked like an event: a tool result is about to be sent to a provider, and the broker
        # token has no business in a prompt either.
        # On an assistant conversation the verdict this run acted on is stored with the result,
        # so a replay keeps it instead of guessing (M07 *Amendments (2026-11-25)*): a ``bool``
        # there, never left unset. Elsewhere it is left unset, which every reader takes as outside.
        return ToolResultPart(
            tool_call_id=call.id,
            content=self._mask.mask(result_content(result)),
            is_error=result.error is not None,
            untrusted=bool(result.untrusted) if self._records_verdict else None,
        )

    # --- the provider ----------------------------------------------------------------------------

    def _provider(self, spec: EngineRunSpec, choice: ModelChoice) -> LLMProvider:
        """The provider for one model of the definition, built once per provider and run."""
        if choice.provider_id not in self._providers:
            pinned = spec.definition.model.model
            if choice.provider_id == pinned.provider_id:
                provider, _protocol, _route = self._provider_for(spec)
            else:
                provider = self._fallback_provider(spec, choice)
            self._providers[choice.provider_id] = provider
        return self._providers[choice.provider_id]

    def _fallback_provider(self, spec: EngineRunSpec, choice: ModelChoice) -> LLMProvider:
        """A fallback model on another provider: that provider's own broker route and protocol."""
        route = next((r for r in spec.routes if r.provider_id == choice.provider_id), None)
        if route is None or route.protocol is None:
            raise ApiError(
                "engine.provider_unsupported",
                status=ERROR_CODES["engine.provider_unsupported"],
                details={"provider": choice.provider_id, "reason": "no broker route for it"},
            )
        if route.protocol not in self.descriptor.supported_provider_protocols:
            raise ApiError(
                "engine.provider_unsupported",
                status=ERROR_CODES["engine.provider_unsupported"],
                details={"provider": choice.provider_id, "protocol": route.protocol},
            )
        return self._build_provider(
            route.protocol,
            route.base_url,
            spec.broker_token,
            models=self._catalogue(choice.model_name),
            **_kind_option(route, route.protocol),
        )

    def _provider_for(self, spec: EngineRunSpec) -> tuple[LLMProvider, ProviderProtocol, Any]:
        """The provider for the pinned model: the run's broker route as base URL, the broker token
        as the API key (ADR 0019, repo rule 1)."""
        model = spec.definition.model.model
        route = route_for(spec)
        if route is None:
            raise ApiError(
                "engine.provider_unsupported",
                status=ERROR_CODES["engine.provider_unsupported"],
                details={"provider": model.provider_id, "reason": "no broker route for it"},
            )
        try:
            protocol = self._protocol_for(spec)
        except ProtocolUnresolved as unresolved:
            raise ApiError(
                "engine.provider_unsupported",
                status=ERROR_CODES["engine.provider_unsupported"],
                details={"provider": model.provider_id, "reason": str(unresolved)},
            ) from None
        if protocol not in self.descriptor.supported_provider_protocols:
            raise ApiError(
                "engine.provider_unsupported",
                status=ERROR_CODES["engine.provider_unsupported"],
                details={"provider": model.provider_id, "protocol": protocol},
            )
        provider = self._build_provider(
            protocol,
            route.base_url,
            # The spec's own ``SecretStr``, not a copy of its plaintext: the fewer places the
            # value is unwrapped, the fewer places it can be printed from.
            spec.broker_token,
            models=self._catalogue(model.model_name),
            **_kind_option(route, protocol),
        )
        return provider, protocol, route

    @staticmethod
    def _catalogue(model_name: str) -> Sequence[ModelInfo]:
        """What the adapter is told about the model it is calling.

        Only its name: the capability table is M04's and a box cannot read it (``listModels`` takes
        a session or an API key, not a run credential). An adapter uses the catalogue for native
        structured output and embeddings, and the slice uses neither.
        """
        return (ModelInfo(model_name=model_name),)

    @staticmethod
    def _code_of(failed: BaseException) -> str:
        """The section 5 code for a model call that could not be built or could not be made.

        A failure already carrying an M07 code is reported as that code — relabelling one M07 owns
        would hide the one the run needs. The two codes ``adapter_for`` raises are mapped by name,
        because both mean *this run's provider cannot be called* rather than *the model failed*.
        Everything else, every other ``llm.*`` and ``provider.*`` code and every transport
        exception, is ``engine.llm_error``.

        It must return a section 5 code whatever it is handed: the value goes into
        ``run.engine.failed`` and then into ``Failed(code=…)``, which validates against M07's
        table — so a code from outside it raised a ``ValidationError`` out of ``start`` *after*
        the terminal event had been written.
        """
        code = getattr(failed, "code", None)
        if not isinstance(code, str):
            return "engine.llm_error"
        if code in ERROR_CODES:
            return code
        return _PROVIDER_CODES.get(code, "engine.llm_error")

    def _reason(self, failed: BaseException) -> str:
        """A one-line, masked reason for the run's failure event.

        The exception's own **text** is never used: an adapter's exception can render the request it
        sent, and that request carries the broker token in a header.

        **The allow-listed field is used, and the reason it has to be** (oaf-api#572): three live
        assistant builds failed `engine.llm_error / request.validation` and the run said no more
        than that. On this path `request.validation` is raised by the kernel's own `check_schema` --
        an invalid JSON Schema, refused locally in 0.2 s before any provider was called -- and it
        carries `details={"field": "schema"}`, which says exactly that. Discarding it sent the
        search to a provider that was never asked.

        **Nothing reaches the run unvetted, and a review round is why this is spelled out.** It
        found that the code and the exception type were going out raw while the prose beside them
        claimed they were "ours and safe". They are not: a code this release does not declare, or a
        dynamically built exception class, is text this box did not choose. So:

        * a code is printed only if the contracts declare it (``_known_codes``, the same allow-list
          the harness uses), and otherwise named as one this release does not know;
        * a code or type name is cut to ``_SAFE_NAME`` -- which is what keeps this to one line;
        * a detail value is admitted only by name from a closed set, never by shape, because
          ``"SECRETVALUE".isidentifier()`` is True;
        * ``_NEVER_SAID`` is a backstop over every path, so a set this module reads from elsewhere
          cannot quietly start naming a credential.

        A hostile ``details`` mapping can raise from ``get``; that is caught, because a diagnostic
        must not replace the failure it describes.
        """
        said = [self._named(failed)]
        # The HTTP status, always, from a closed set of the codes this platform answers with.
        #
        # **This is the line that was missing.** A bare `request.validation` is raised by at least
        # three unrelated things -- `check_schema` (400), the internal RPC's header checks (400)
        # and the HTTP body validation handler (422) -- and the allow-list above can only name a
        # producer that put a key it recognises in `details`. Three live builds carried none of
        # them, so the line said the code alone, and a code with three producers names no fault.
        # The status separates 422 from 400 without reading anything the answering service chose.
        # `getattr` with a default does NOT catch an exception raised by a property, so this is
        # wrapped: an otherwise usable failure whose `status` raises must still be reported.
        try:
            status = getattr(failed, "status", None)
        except Exception:  # noqa: BLE001 - a diagnostic must not replace the failure
            status = None
        # `type(status) is int` and not a bool, which is an int subclass and would print as `True`.
        if type(status) is int and status in _KNOWN_STATUSES:
            said.append(f"status={status}")
        try:
            details = getattr(failed, "details", None)
        except Exception:  # noqa: BLE001 - as above
            details = None
        # **Say which of the three it was**, because they are three different investigations and
        # they were indistinguishable: no `details` attribute at all, an empty mapping, or a
        # mapping whose keys this method would not repeat. Counting what is withheld rather than
        # staying silent is the discipline the harness already applies in `_as_line`; a diagnostic
        # whose failure mode is silence is indistinguishable from the healthy case.
        if details is None:
            said.append("details=absent")
        elif isinstance(details, Mapping):
            # A `Mapping` whose `__len__` raises is not empty and is not readable either; saying
            # NOTHING for it is the fault this whole clause exists to remove, so it is named.
            try:
                empty = len(details) == 0
            except Exception:  # noqa: BLE001 - a mapping that raises tells us nothing
                said.append("details=unreadable")
            else:
                if empty:
                    said.append("details=empty")
        else:
            said.append("details=unreadable")
        # Which keys this method ACTUALLY put on the line, not which ones it would admit by name.
        # The two differ exactly where it matters: a `header` that is present but refused by the
        # closed set is admitted by name and rendered by nothing, and a count keyed on the name
        # would report it as said.
        rendered: set[str] = set()
        if isinstance(details, Mapping):
            for key in sorted(_ALLOWED_DETAIL):
                try:
                    value = details.get(key)
                except Exception:  # noqa: BLE001 - a mapping that raises tells us nothing
                    continue
                if type(value) is not str or value in _NEVER_SAID:
                    continue
                shape = _SAFE_HEADER if key == "header" else _SAFE_NAME
                if value in _known_detail_values(key) and shape.fullmatch(value):
                    said.append(f"{key}={value}")
                    rendered.add(key)
            # ``at`` last, so the line reads field, keyword, then where.
            try:
                at = details.get("at")
            except Exception:  # noqa: BLE001 - a mapping that raises tells us nothing
                at = None
            # The whole-string ``_NEVER_SAID`` check a round asked for, and it has NO LIVE PATH:
            # a bare ``credential`` as ``at`` is a single segment, no metaschema keyword, so
            # ``_schema_path`` already returns ``<name>``. Planting its removal changes nothing
            # observable. Kept as a backstop with that said plainly, and asserted directly in
            # ``test_the_whole_string_backstop_holds`` rather than through ``_reason``, so the test
            # cannot pass for the segment check's reason.
            if type(at) is str and at and at not in _NEVER_SAID:
                path = _schema_path(at)
                if path is not None and len(path) <= 120:
                    said.append(f"at={path}")
                    rendered.add("at")
            # ``errors`` last, and it needs its own read: it is a LIST, so the value loop above
            # cannot see it at all. That double exclusion -- absent from the allow-list AND the
            # wrong type for the loop -- is why a refusal from the HTTP validation handler printed
            # as the bare code while #48's schema detail worked perfectly beside it.
            paths, unreadable, hidden = _error_locs(details)
            # `provider_status` is an INT, so the value loop above cannot see it -- the same
            # double exclusion that hid `errors`. It is the number the provider actually answered
            # with, and it is the fact that finally named the phase 3 blocker: a 402 reported as
            # `request.validation` because an unmapped provider status fell through to that code
            # (oaf-kernel#260 now names 402 and 429, and oaf-kernel#261 holds the rest). A status
            # is a number from a closed set and names nobody, so it is repeated as it came.
            try:
                provider_status = details.get("provider_status")
            except Exception:  # noqa: BLE001 - a mapping that raises tells us nothing
                provider_status = None
            # `type(x) is int` already rejects `True`: a bool's type IS `bool`, not `int`. An
            # explicit `not isinstance(..., bool)` beside it was dead, and the bool cases in the
            # tests passed for that other reason -- a round caught it. Exact type, then range.
            if type(provider_status) is int and 100 <= provider_status <= 599:
                said.append(f"provider_status={provider_status}")
                rendered.add("provider_status")
            # The provider's own words for a 4xx (oaf-engines#93). The kernel adapter keeps them
            # only after removing its credential -- inside a box, the broker token -- and every
            # secret-shaped run, and this line is masked again below. It is the one value here a
            # closed set cannot vouch for, and it is admitted anyway because without it a 400 from
            # the provider named no field: the run that refused a tool call id over 64 characters
            # said `request.validation provider_status=400` and nothing an operator could act on.
            try:
                provider_message = details.get("provider_message")
            except Exception:  # noqa: BLE001 - a mapping that raises tells us nothing
                provider_message = None
            if type(provider_message) is str and provider_message.strip():
                # Flattened and with its own quotes swapped, so it can neither start a second
                # line nor close the quotes and read as more fields. **Not cut here**: the mask
                # matches a whole token only, so a cut before it could leave half a token for it
                # to miss. The line is masked whole and only then cut to ``_REASON_MAX``.
                flat = " ".join(provider_message.split()).replace('"', "'")
                said.append(f'provider_message="{flat}"')
                rendered.add("provider_message")
            if paths:
                said.append("loc=" + ",".join(paths))
            # Three separate facts, in three separate words.
            if unreadable:
                said.append(f"unreadable={unreadable}")
            if hidden:
                said.append(f"more={hidden}")
            if paths or unreadable or hidden:
                rendered.add("errors")
            # What this method did NOT put on the line, counted -- keyed on what was rendered, so
            # a key that was admitted by name and then refused by its closed set is counted here
            # rather than passed over. A failure to count says so: turning it into zero is the
            # silence this whole clause exists to remove.
            # **Split by whether the KEY is one this method knows.** A single withheld key is
            # shape-compatible with several producers at once -- `{"field": <a name the closed set
            # refuses>}` and `{"header": <not a kernel header>}` both print `withheld=1` -- so the
            # count alone cannot end the enumeration it was added to end. These two say which:
            #
            #   refused=1  a key this method repeats, whose VALUE its closed set refused
            #   unknown=1  a key this method has never heard of
            #
            # Neither names the key or the value. It is one bit about our own vocabulary, and it
            # is the difference between "widen a closed set" and "a producer nobody has listed".
            # `at`, `errors` and `provider_status` are repeated by their own clauses rather
            # than by the value loop, so they are keys this line KNOWS. A test caught them
            # missing here: a `provider_status` refused by its range was reported as a key nobody
            # has heard of, which would send the next reader looking for an unlisted producer.
            known = _ALLOWED_DETAIL | {"at", "errors", "provider_status", "provider_message"}
            try:
                refused = sum(1 for key in details if key not in rendered and key in known)
                unknown = sum(1 for key in details if key not in rendered and key not in known)
            except Exception:  # noqa: BLE001 - a mapping that raises tells us nothing
                said.append("withheld=unreadable")
            else:
                if refused:
                    said.append(f"refused={refused}")
                if unknown:
                    said.append(f"unknown={unknown}")
        line = self._mask.mask(f"the model call failed: {' '.join(said)}")
        # One line, bounded, after masking rather than before: the mask is not this module's and a
        # review round was right that nothing here establishes it preserves either property.
        return line.splitlines()[0][:_REASON_MAX] if line else "the model call failed"

    @staticmethod
    def _named(failed: BaseException) -> str:
        """The failure's code, admitted from a closed set, or a fixed label.

        **Two rounds argued about this and the allow-list won.** I first printed the code raw, then
        sanitised it by shape on the argument that a code is "set by our own adapter from its own
        constants". That argument is an unchecked implementation fact, not a property: nothing stops
        an adapter copying a provider's response, an SDK string or a configuration value into
        ``ApiError.code``, and ``ApiError("SECRETVALUE")`` would then have put that on the run. A
        regex constrains syntax; it says nothing about confidentiality.

        So a code is printed only if this release **declares** it -- every contract's
        ``ERROR_CODES`` plus the cross-cutting ``request.*`` family, which lives in
        ``oaf_kernel.errors`` as literals and in no contract table. That union is what the first
        attempt at an allow-list got wrong: it used ``harness.main._known_codes()``, which is M07
        and M09 only, and suppressed the three codes this path actually produces.

        **The exception class name is no longer used at all.** It is chosen by whoever raised, a
        dynamically built class can be named anything, and there is no set to admit it from. The
        cost is real and small: a failure carrying no code reads ``<a failure with no code>``
        instead of ``TimeoutError``. The box's own log still has the traceback.
        """
        try:
            code = getattr(failed, "code", None)
        except Exception:  # noqa: BLE001 - a hostile property must not replace the failure
            return "<a failure whose code could not be read>"
        if type(code) is not str or not code:
            return "<a failure with no code>"
        if code in _NEVER_SAID or not _SAFE_NAME.fullmatch(code):
            return "<a code this release cannot repeat>"
        return code if code in _known_codes() else "<a code this release does not name>"

    @staticmethod
    def _usage(response: ChatResponse) -> dict[str, Any] | None:
        """The engine's token trace, or ``None`` when the provider reported no count at all.

        Never a zero standing in for a count nobody has (M07 section 2's event table): the broker's
        record is the usage of record whatever this says (ADR 0001 rule 7).
        """
        usage = Usage(
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cached_tokens=response.cached_tokens,
        )
        if (usage.input_tokens, usage.output_tokens, usage.cached_tokens) == (None, None, None):
            return None
        return usage.model_dump(mode="json")

    # --- the one way out -------------------------------------------------------------------------

    async def _fail(self, sink: EventSink, code: str, message: str) -> Failed:
        masked = self._mask.mask(message)
        await self._send(sink, "run.engine.failed", {"code": code, "message": masked})
        return Failed(code=code, message=masked)

    async def _send(self, sink: EventSink, event_type: str, payload: dict[str, Any]) -> None:
        """Every event this engine emits is built and masked here, except markers (``_mark``).

        A payload carrying the marker field is refused: whatever built it (a tool's output, a
        model's answer) is not the marker writer, and a later box would trust it.

        A tool call's record is bounded to fit M09's event limit, after masking, so the bound
        measures what is sent (``harness.bounded``, OpenAgenticFramework#758): a tool's result is
        the tool's to size, and a record M09 refused ended the box although the call had worked.
        Only the record is cut; the model already has the tool's own result."""
        if MARKER_FIELD in payload:
            raise ValueError(f"only the marker writer sets {MARKER_FIELD}")
        masked = self._masked(payload)
        if event_type in BOUNDED_EVENTS:
            masked = bound_event(masked)
        await sink.emit(EngineEvent(type=event_type, payload=masked))

    async def _send_optional(
        self, sink: EventSink, event_type: str, payload: dict[str, Any]
    ) -> None:
        if event_type in self.descriptor.optional_events:
            await self._send(sink, event_type, payload)

    def _masked(self, value: Any) -> Any:
        """Every string **value** in a payload, through the masking filter.

        Values and not keys: the kernel measured that masking keys collapsed a payload of three
        into one, because two secrets masked to a string that was already a key there. Payload keys
        are M09 section 4's field names, so there is nothing of the run's in them to mask.
        """
        if isinstance(value, str):
            return self._mask.mask(value)
        if isinstance(value, dict):
            return {key: self._masked(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._masked(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._masked(item) for item in value)
        if isinstance(value, (set, frozenset)):
            return {self._masked(item) for item in value}
        return value


#: Refusals that end the box rather than the run (``harness.main``): a stale claim, a credential
#: that is no longer good, an API the box could not reach.
_STOP_CODES = frozenset({"run_operation.stale_fencing", "auth.unauthenticated", LEDGER_UNREACHABLE})


#: The built-in tools that read a page or a feed from the web. A run that called them and got
#: nothing from any call has nothing to answer from (``_nothing_read``).
WEB_READS = frozenset({"rss.read", "web.fetch", "http.get"})


def _saved_file(descriptor: ToolDescriptor, result: ToolResult) -> str | None:
    """The file id a ``files.save_artifact`` call stored, or ``None``.

    Only the platform package's tool, which oaf-box runs in the box process and stores as a file
    owned by this run (M18), and only a result that stored something. The run's output lists it in
    ``file_ids``, so the run view, ``runs.get`` and a workflow's agent item all see the file; the
    model naming it in its answer is not required (the answer is free text)."""
    if descriptor.tool_id != SAVE_ARTIFACT or not _platform_package(descriptor):
        return None
    if result.error is not None or result.output is None:
        return None
    file_id = result.output.get("file_id")
    return file_id if isinstance(file_id, str) and file_id else None


def _host_of(url: object) -> str:
    """The host of a tool call's ``url``, or ``""`` when it names none."""
    if not isinstance(url, str):
        return ""
    try:
        return urllib.parse.urlsplit(url).hostname or ""
    except ValueError:
        return ""


def _unread(result: ToolResult) -> str | None:
    """Why a web read got nothing, or ``None`` when it read something. ``http.get`` answers an
    HTTP error as a result with its status, not as a failure: here that is a read of nothing too."""
    if result.error is not None:
        return result.error.message or result.error.code
    status = (result.output or {}).get("status")
    if isinstance(status, int) and status >= 400:
        return f"HTTP {status}"
    return None


_AN_ADDRESS = re.compile(r"https?://\w", re.IGNORECASE)
#: One web address and nothing else, with what people put around one (``<https://...>,``).
_ONLY_ADDRESS = re.compile(r"[<(\[\"']*https?://\S+", re.IGNORECASE)
_ONLY_ADDRESSES_GIVEN = (
    "the agent was given only a web address and no tool gave it anything, so the page was never "
    "read and its answer is not that page's content. Tell the agent in its instructions to read "
    "the address it is given, then run it again"
)
_ADDRESS_NOT_READ = (
    "the task names a web address and no tool gave the agent anything, so that page was not read: "
    "check the answer against it"
)
_NO_INPUT_NO_TOOL = (
    "the run gave the agent no input and no tool gave it anything, so its answer comes from its "
    "instructions and the model alone: check it if it states facts"
)


def _can_read_web(offered: Mapping[str, OfferedTool]) -> bool:
    """Whether the agent has a web read. Without one it could not have read anything: that is the
    agent's setup, which the assistant's workflow check names, not this run's."""
    return any(tool.pin.tool_id in WEB_READS for tool in offered.values())


def _used_a_tool(history: Sequence[Message], tool_ids: Mapping[str, str]) -> bool:
    """Whether any tool or child agent gave a result in ``history``: this run's calls, those an
    earlier box of it made, and a remembered conversation's, which may hold what the answer needed.
    A refused or failed call gave nothing, and neither did saving a file: an agent that turns a page
    into a file saves made-up rows as well as real ones. The structured answer's own forced call is
    made after this is asked, so it never counts."""
    saves: set[str] = set()
    others: set[str] = set()
    for part in (p for m in history for p in m.parts if isinstance(p, ToolCallPart)):
        saving = tool_ids.get(part.name, part.name) == SAVE_ARTIFACT
        (saves if saving else others).add(part.id)
    # Some servers send no call ids, or start them again each turn: an id a save shares with
    # another call may be that call's result, so it counts as one.
    saves -= others
    return any(
        isinstance(part, ToolResultPart) and not part.is_error and part.tool_call_id not in saves
        for m in history
        for part in m.parts
    )


def _tried_a_tool(history: Sequence[Message], tool_ids: Mapping[str, str]) -> bool:
    """Whether the agent called a tool or child agent it has, whatever came of it. Saving a file is
    not trying to read a page, and a name the agent was never offered is not a tool. A finished turn
    names a call by its tool id (``for_storage``), so both names are looked for."""
    others = {tool_id for tool_id in tool_ids.values() if tool_id != SAVE_ARTIFACT}
    return any(
        isinstance(part, ToolCallPart) and tool_ids.get(part.name, part.name) in others
        for m in history
        for part in m.parts
    )


def _fails_anyway(response: ChatResponse | None, structured: bool) -> bool:
    """Whether the run is about to fail for how the model's turn ended, which is then the reason to
    give: no text, or cut off. Not a ``structured`` answer: a second call shapes that one, and makes
    it up from an empty or cut-off turn too."""
    if response is None:
        return True
    return not structured and (response.stop_reason == "max_tokens" or not _text_of(response))


def _given(value: Any) -> list[Any]:
    """Every value in a run's input that says something, at any depth: a blank text, a null and an
    empty list or object do not."""
    if isinstance(value, Mapping):
        return [leaf for item in value.values() for leaf in _given(item)]
    if isinstance(value, (list, tuple)):
        return [leaf for item in value for leaf in _given(item)]
    if value is None or (isinstance(value, str) and not value.strip()):
        return []
    return [value]


def _only_addresses(given: Sequence[Any]) -> bool:
    """Whether a run was given web addresses and nothing else at all (OpenAgenticFramework#69).

    Measured: an agent with a page reader answered rows of made-up data and the run succeeded. This
    is the one input that leaves no doubt: any other word, number or switch may be what the answer
    was made from. A bare mark between addresses (``-``) is not a word."""
    if not given or not all(isinstance(value, str) for value in given):
        return False
    words = [
        word for value in given for word in re.split(r"[\s,]+", value) if re.search(r"\w", word)
    ]
    return bool(words) and all(_ONLY_ADDRESS.fullmatch(word) for word in words)


def _nothing_read(reads: list[tuple[str, str | None]]) -> str | None:
    """Why the run must fail when it called a web read and every call failed, else ``None``.

    Measured: two feed hosts refused ``rss.read`` (HTTP 403 and 502), the agent answered with an
    empty list, and the workflow ended ``succeeded`` with a file holding no items. An answer made
    from nothing it could read is not one: the run fails ``engine.gave_up`` naming each host and
    the reason its tool gave, so the person, or the assistant reading the test run, sees which
    site refused. One call that read something is enough to answer; a partial answer is the
    agent's to explain."""
    if not reads or any(why is None for _, why in reads):
        return None
    seen: dict[str, str] = {}
    for host, why in reads:
        seen.setdefault(host or "(no host)", why or "")
    said = "; ".join(f"{host}: {why}" for host, why in list(seen.items())[:5])
    more = f" and {len(seen) - 5} more" if len(seen) > 5 else ""
    return f"every web read of this run failed, so it had nothing to answer from ({said}{more})"


@dataclass
class _TurnState:
    """What a run's turns share: the step budget, the conversation so far, the tools, and what
    the last turn answered."""

    budget: StepBudget
    history: list[Message]
    tool_specs: list[Any]
    tool_ids: dict[str, str]
    runner: ToolRunner | None
    offered: dict[str, OfferedTool]
    #: Text to put in front of the next user turn once (a resumed run's workspace).
    extra: str | None = None
    usages: list[dict[str, Any] | None] = field(default_factory=list)
    pull_request: dict[str, Any] | None = None
    response: ChatResponse | None = None
    messages: list[Message] = field(default_factory=list)
    #: Whether a skipped input was put back in ``history``: the run's own went with the first.
    history_rebuilt: bool = False


#: Why a run whose answer stopped at the model's output limit failed (#17). What came is the start
#: of an answer, and nothing after it (a workflow step, an API caller) can tell it from a whole one.
_CUT_OFF = (
    "the answer was cut off: the model reached its output limit before finishing. Raise the "
    "agent's output limit, or ask for a shorter answer"
)

#: An unpaired surrogate: UTF-8 cannot carry one, and a Python ``str`` holds a valid pair as one
#: code point, so anything in this range is unpaired.
_SURROGATE = re.compile("[\ud800-\udfff]")
#: Stands in for an M18 file id (``file_`` and 32 hex) when an output is measured before storing.
_FILE_ID_STAND_IN = "file_" + "0" * 32
#: The first line of an ``answer.txt`` whose answer held an unpaired surrogate.
_ESCAPED_NOTE = (
    "[This answer holds {n} unpaired surrogate code point(s), which UTF-8 cannot carry. Each is "
    "written as \\uXXXX and every backslash is doubled; undo both to read the answer exactly.]\n"
)


def _escape_surrogates(text: str) -> str:
    """``text`` with each unpaired surrogate written as its six-character ``\\uXXXX`` escape.

    Lossless only where a backslash cannot already mean something else: inside JSON produced by
    ``json.dumps``, where every literal backslash is already escaped, so ``\\udXXX`` decodes back
    to the same surrogate."""
    return _SURROGATE.sub(lambda found: f"\\u{ord(found.group()):04x}", text)


def _answer_file_text(answer: str) -> str:
    """What ``answer.txt`` holds: the answer itself, or, when it holds an unpaired surrogate that
    UTF-8 cannot carry, a first line saying so and the answer with backslashes doubled and each
    surrogate escaped, which reverses exactly. Never a silent replacement character."""
    found = len(_SURROGATE.findall(answer))
    if not found:
        return answer
    return _ESCAPED_NOTE.format(n=found) + _escape_surrogates(answer.replace("\\", "\\\\"))


def _marks_stored_call(tool: Any, given: Mapping[str, Any]) -> bool:
    """Whether this call is written as a stored-call marker once M09 answers for it: an assistant
    tool that asks a person (oaf-orchestrator#151). Only the call that asks: with ``action_id``
    the same tool makes the confirmed call, which never waits on a person, so its turn is always
    remembered. One predicate for the writer (``_write_marker``) and the size check before the
    ledger (``_unstorable``), so the two cannot disagree about which calls are marked."""
    return (
        tool.descriptor.package == ASSISTANT_PACKAGE
        and tool.pin.tool_id in ASKING_TOOLS
        and "action_id" not in given
    )


def _replays_outside_content(spec: EngineRunSpec, messages: Sequence[Message]) -> bool:
    """Whether a remembered conversation holds outside content the run must be marked for.

    **An assistant conversation** (M15) is judged by each replayed result's recorded verdict
    (``ToolResultPart.untrusted``, written by ``_result_part`` from the verdict the run acted on):
    a result recorded ``True`` **or not recorded at all** is outside content, so a turn written
    before the verdict existed marks the run exactly as every replayed result did before. Only a
    recorded ``False`` does not. Without this, the first resume of an assistant run (an approval
    wait is one) turned it untrusted on the strength of its own ``agents.get`` results, and the
    draft tools' approval settings, which keep ``safe_after_untrusted`` false, were spent after
    about two calls.

    **Any other binding is unchanged**: any replayed tool result marks the run. A thread's turns
    can carry outside text nothing records -- the input of a triggered start is a user turn -- and
    a tool result being present was the only replay signal there. Relaxing that is its own
    decision, not a side effect of this one.
    """
    results = [p for m in messages for p in m.parts if isinstance(p, ToolResultPart)]
    if spec.memory_binding.kind != "assistant_conversation":
        return bool(results)
    return any(part.maybe_outside for part in results)


def _binding_ref(spec: EngineRunSpec) -> str:
    binding = spec.memory_binding
    return binding.thread_id or binding.conversation_id or binding.kind


def _workspace_text(files: dict[str, str]) -> str | None:
    """A restored workspace as one block of text, or ``None`` when nothing was saved."""
    if not files:
        return None
    lines = ["Your workspace, as it was when this run paused:"]
    lines += [f"{path}: {text}" for path, text in sorted(files.items())]
    return "\n".join(lines)


def _plain(message: Message) -> str:
    """A user turn's text, for a knowledge query."""
    return "\n".join(part.text for part in message.parts if isinstance(part, TextPart))


def _broker_limit(failed: BaseException) -> LimitName | None:
    """The run limit the broker refused a model call for, or ``None`` when it was not one.

    Every code of M07's ``BROKER_LIMIT_CODES``, not only spend: ``broker.max_steps_reached`` is
    the broker holding the run to its ``max_steps`` when the engine's own count did not (a box
    that resumes with fewer steps known than the broker counted). It used to fall through to
    ``engine.llm_error``, so a run that hit its step limit read as a failed model call
    (OpenAgenticFramework#76: two assistant builds, each ended at its 201st call).
    """
    code = getattr(failed, "code", None)
    return BROKER_LIMIT_CODES.get(code) if isinstance(code, str) else None


def _rendered(messages: Sequence[Message]) -> str:
    """A request's messages as plain text: what the model was given, for the run's own tests."""
    lines: list[str] = []
    for message in messages:
        for part in message.parts:
            text = getattr(part, "text", None) or getattr(part, "content", None)
            if isinstance(text, str):
                lines.append(f"{message.role}: {text}")
    return "\n".join(lines)


def _text_of(response: ChatResponse) -> str:
    """The answer's text: every text part of the assistant turn, joined.

    Opaque and reasoning parts are not read: they are the provider's own, replayed only to the
    model that produced them (ADR 0001 rule 2), and a reasoning block is not an answer.
    """
    return "".join(part.text for part in response.message.parts if part.type == "text").strip()


#: The shortest answer that is looked at for a second copy: below it, a repeat ("no, no") is more
#: likely meant.
_SHORTEST_REPEATED = 40


def _said_once(response: ChatResponse) -> ChatResponse | None:
    """``response`` with one copy of its text when the text is one answer written twice, or
    ``None`` when it is not (oaf-engines#90).

    Only an exact copy, with nothing but white space between the two: anything else may be meant.
    A half that is itself a repeat is not one answer written twice (a line of dashes, a row
    repeated four times), so that text is kept whole. The parts that are not text stay as they
    are."""
    text = _text_of(response)  # stripped, so the white space between two copies is at the middle
    middle = len(text) // 2
    half = text[:middle].rstrip()
    if half != text[middle:].lstrip() or len(half) < _SHORTEST_REPEATED or _repeats(half):
        return None
    parts: list[Any] = []
    kept = False
    for part in response.message.parts:
        if part.type != "text":
            parts.append(part)
        elif not kept:
            parts.append(part.model_copy(update={"text": half}))
            kept = True
    message = response.message.model_copy(update={"parts": parts})
    return response.model_copy(update={"message": message})


def _repeats(text: str) -> bool:
    """Whether ``text``, white space aside, is a shorter piece repeated."""
    bare = "".join(text.split())
    return (bare + bare).find(bare, 1) < len(bare)


def _summed(usages: Sequence[dict[str, Any] | None]) -> dict[str, Any] | None:
    """The run's token trace over every model call: a field is summed only when every call reported
    it, because a sum over the calls that happened to report one is an undercount dressed as a
    count. ``None`` (``unknown``) when no field survives."""
    if not usages or any(u is None for u in usages):
        return None
    fields = ("input_tokens", "output_tokens", "cached_tokens")
    total: dict[str, Any] = {}
    for name in fields:
        values = [u.get(name) for u in usages if u is not None]
        total[name] = sum(values) if all(isinstance(v, int) for v in values) else None
    if all(total[name] is None for name in fields):
        return None
    return Usage.model_validate(total).model_dump(mode="json")
