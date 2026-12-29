# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The step gate: the one way a coding CLI reaches the run's provider route.

**CLI-agnostic.** Nothing here knows which CLI is on the other side of the loopback socket: the
gate speaks HTTP to whatever the CLI's base-URL setting points at it, and the rules it adds are the
harness's, not one CLI's. What varies between providers -- which path is a model call, which query
parameters go with it, where the body names the model, where the answer keeps its token counts --
is a ``GateProtocol`` (``coding.protocols``), so the gate serves every protocol listed there and
each engine's descriptor decides which of them its own runs may use.

The CLI makes its model calls itself, so the engine cannot count them by calling the model the way
the minimal engine does. It counts them here instead. The CLI's base-URL setting is this gate's
loopback address; the gate forwards each call — path, query, body and the CLI's own headers, its
credential swapped as below — to the run's provider broker route (``BoxRoute.base_url``) and
streams the answer back as it arrives. So every model call still reaches only the broker, with the
broker token (ADR 0019 rule 1, repo rule 1).

**The broker token stays in the gate.** The CLI is given a token of its own, random per box
(``cli_token``), as its API key; the gate accepts a request only with that token, drops it, and
sends the broker token in its place. So the broker token is in no environment the CLI or the
agent's shell commands can read, and a shell command that calls the broker directly holds nothing
the broker accepts. What remains is a same-user process reading the engine's memory through
``/proc`` (oaf-box#25, per-tool isolation inside a box).

What the gate adds is the harness's step rule, the same as the minimal engine's:

* **A step recorded before every model call** (``harness.record``). A ``POST /v1/messages`` is a
  model call: the step is taken and ``run.llm_call.started`` sent through ``on_step`` *before* the
  request is sent, so a call in flight when a box dies still counts on a restart.
* **No model call past ``max_steps``.** With no step left the gate answers the CLI itself with a
  non-retryable ``400 invalid_request_error`` and sends nothing; ``limit_hit`` tells the adapter
  to end the run with ``limit_reached(max_steps)``. A retry the CLI makes after a provider error is
  another model call, and so another step.
* **No silent model switch** (ADR 0001 rule 6, design 6.4). A call naming any model but the pinned
  one is refused locally and never forwarded. The adapter sets every model setting the CLI has to
  the pinned model, so a refusal here means the CLI tried to pick another one by itself.
* **One answer per step.** A step is one model call, so a call that asks the provider for several
  answers at once — ``n`` above 1 on the OpenAI chat protocol — is refused locally and never
  forwarded: it would generate (and bill) five answers against one step, and ``max_steps`` would
  stop counting what it is there to count. Where a protocol keeps that number, or whether it has
  one at all, is its ``GateProtocol``'s (``coding.protocols``); a call asking for exactly one, or
  naming no number, is forwarded as any other.

* **No call over the run's output cap.** A model call may ask for at most the run's output-token
  limit: the agent's own ``max_tokens`` when it declares one, and the CLI's ``output_ceiling`` when
  it does not (``coding.adapter.run_output_cap``). A call asking for more, or asking with a value
  that is not a whole number, is refused locally and never forwarded, and so is a call that names
  no cap at all -- the provider would then apply its own default, which is not the run's, so
  leaving the field out reaches the same unbounded answer as setting it high. ``max_spend`` is
  optional and defaults to ``None``, so without this an uncapped run has no token brake and no
  spending one either, and the step count is the only thing between a run and the provider's
  bill. The cap is
  enforced at **every** field the protocol declares (``output_cap_fields``), not at the one our CLI
  sends: the body is forwarded byte for byte, so a field the gate does not read still reaches the
  provider and may still be honoured: the chat protocol spells the cap ``max_tokens`` and
  ``max_completion_tokens``.

* **The cap reaches the provider under the name it takes.** Providers on one protocol differ:
  OpenAI's newer models refuse ``max_tokens`` and take only ``max_completion_tokens``, where
  OpenRouter and local servers take ``max_tokens`` (oaf-engines#74). The route names the provider's
  kind, and after every check above has passed the gate moves the cap to the field that kind takes
  (``GateProtocol.for_provider``). The value is one the gate already allowed; nothing else in the
  body changes. A route with no kind is forwarded as the CLI sent it.

* **Reasoning is turned off where the provider refuses it beside tools** (oaf-engines#74). OpenAI's
  chat API refuses function tools together with ``reasoning_effort`` on its newer models, and a
  coding CLI may set that field by itself. When the answer is that refusal, the gate sends the same
  call once more with reasoning off, inside the step already taken. Once a call sent that way was
  answered, the run's later tool calls go that way from the start. No agent setting is overridden:
  no coding engine declares ``reasoning_strategy``, so a run that asks for one is refused before it
  starts.

* **The broker's max-spend refusal ends the run at its limit** (oaf-runner#73). The broker answers
  a call over the run's ``max_spend`` ``403`` with the kernel error body
  ``broker.max_spend_reached``. The answer goes back to the CLI as it came; ``spend_hit`` tells the
  adapter to end the run with ``limit_reached(max_spend)``, and every later model call is refused
  here and never sent. The code is read from the body: a ``403`` alone is also a provider refusing
  its key.

The protocol's **free paths** are forwarded without a step: they count a prompt and generate
nothing (Anthropic's ``POST /v1/messages/count_tokens``). Paths are matched **exactly** after the
target is parsed with ``httpx.URL`` (``validated_target``); a target with a fragment, ``..``, ``;``
or an encoded ``.`` or ``/`` is refused, and the forwarded request is rebuilt from the validated
path and query, never from the raw target. Every other request is answered ``404`` and never
forwarded.

**HTTP/1.1, one request per connection.** The CLI sends a JSON body with a length; the answer goes
back chunked and the connection is closed after it, so no framing is ever guessed. Nothing here
logs a header or a body: the request carries the broker token.
"""

import asyncio
import dataclasses
import hmac
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any

import httpx
from pydantic import SecretStr

from oaf_engines.coding.protocols import ANTHROPIC_MESSAGES, GateProtocol
from oaf_engines.minimal.engine import SPEND_REFUSED
from oaf_engines.minimal.limits import StepBudget

__all__ = [
    "MAX_BODY_BYTES",
    "GateCall",
    "ModelGate",
    "UsageReader",
    "answer_usage",
    "validated_target",
]

#: Answer of ``_output_cap_refused`` when every cap asked for is allowed. A sentinel rather than
#: ``None``, because ``None`` is a value a body can carry and ``0`` is a cap a body can ask for:
#: either would make "allowed" indistinguishable from one of the things being refused.
_ALLOWED: Any = object()

#: The largest request body the gate reads. A model call with a long context is a few megabytes.
MAX_BODY_BYTES = 64 * 1024 * 1024
_MAX_HEADER_BYTES = 64 * 1024

#: How long the gate waits for the provider's first byte, and between bytes of a stream. Generous:
#: a long answer streams for minutes, and the run's own time limit is M09's to enforce.
_READ_TIMEOUT_S = 600.0

# Not forwarded in either direction: they describe one hop, or are rewritten by the gate. The
# answer is relayed decoded (``aiter_bytes``), so its ``content-encoding`` is dropped with it, and
# the request's ``accept-encoding`` so the provider has no reason to compress.
_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
        "accept-encoding",
        "content-encoding",
    }
)

# Never in a target the gate forwards, in any case: a parent segment, a path parameter, and the
# encoded forms of ``.`` and ``/`` that an upstream may decode into one.
_REFUSED_IN_TARGET = ("..", ";", "%2e", "%2f", "%5c", "\\")


def validated_target(
    target: str, protocol: GateProtocol = ANTHROPIC_MESSAGES
) -> tuple[str, str] | None:
    """``(path, query)`` for a target the gate may forward, or ``None``.

    Parsed with ``httpx.URL``, the library that sends the forwarded request, so the path the gate
    checks is the path it sends. Refused: a fragment, any of ``_REFUSED_IN_TARGET``, a path that is
    not exactly one of the protocol's ``allowed_paths``, and a query parameter outside its
    ``allowed_query``. The forwarded request is rebuilt from the validated parts, never from the
    raw target.
    """
    lowered = target.lower()
    if "#" in target or any(bad in lowered for bad in _REFUSED_IN_TARGET):
        return None
    try:
        url = httpx.URL(target)
    except (httpx.InvalidURL, ValueError):
        return None
    if url.fragment or url.host or url.scheme:
        return None
    path = url.path
    if path not in protocol.allowed_paths or url.raw_path.split(b"?", 1)[0].decode("ascii") != path:
        return None
    query = url.query.decode("ascii")
    if query:
        try:
            names = {pair.split("=", 1)[0] for pair in query.split("&")}
        except ValueError:
            return None
        if not names <= protocol.allowed_query:
            return None
    return path, query


@dataclass(frozen=True)
class GateCall:
    """One model call the gate forwarded: the model it named and whether the provider answered.
    Once a whole answer has passed through: how long it took and the token counts it carried
    (``None`` while unknown)."""

    model: str
    ok: bool
    status: int
    latency_ms: int | None = None
    usage: dict[str, Any] | None = None


#: The longest single stream line the usage reader holds while waiting for its end. The lines
#: that carry counts (``message_start``, ``message_delta``) are a few hundred bytes; a longer line
#: is a content delta, skipped to its end without being kept.
_LINE_BYTES = 64 * 1024
#: How much of a whole (not streamed) answer is kept to read its counts from. A whole answer cut
#: here does not parse, and its counts are reported unknown, never wrong.
_WHOLE_BYTES = 16 * 1024 * 1024


class UsageReader:
    """The token counts in a provider answer, read **as it passes**, chunk by chunk.

    A streamed answer is read line by line and only the latest counts are kept, so the last count
    the protocol sends (Anthropic's ``message_delta``) is found however long the answer is;
    nothing else of it is held. A whole answer is kept (up to ``_WHOLE_BYTES``) and parsed at the
    end. Where each protocol keeps its counts, and what it calls them, is the ``GateProtocol``'s
    (``coding.protocols``). Trace only: the broker's record is the usage of record (ADR 0001
    rule 7)."""

    def __init__(self, content_type: str, protocol: GateProtocol = ANTHROPIC_MESSAGES) -> None:
        self._protocol = protocol
        self._streamed = "text/event-stream" in content_type
        self._raw: dict[str, Any] = {}
        self._line = bytearray()
        self._skipping = False
        self._whole = bytearray()
        self._whole_cut = False

    def feed(self, chunk: bytes) -> None:
        if not self._streamed:
            room = _WHOLE_BYTES - len(self._whole)
            self._whole += chunk[:room]
            self._whole_cut = self._whole_cut or len(chunk) > room
            return
        while chunk:
            newline = chunk.find(b"\n")
            part, chunk = (chunk, b"") if newline < 0 else (chunk[:newline], chunk[newline + 1 :])
            if not self._skipping:
                self._line += part
                if len(self._line) > _LINE_BYTES:
                    self._line.clear()
                    self._skipping = True
            if newline >= 0:
                if not self._skipping:
                    self._take(bytes(self._line))
                self._line.clear()
                self._skipping = False

    def _take(self, line: bytes) -> None:
        if not line.startswith(b"data:"):
            return
        try:
            found = self._protocol.stream_usage(json.loads(line[5:]))
        except ValueError:
            return
        if found is not None:
            self._raw.update(found)

    def usage(self) -> dict[str, Any] | None:
        if self._streamed:
            if self._line and not self._skipping:
                self._take(bytes(self._line))
            return self._protocol.usage_of(self._raw)
        if self._whole_cut:
            return None
        try:
            whole = json.loads(bytes(self._whole))
        except ValueError:
            return None
        found = self._protocol.answer_usage(whole)
        return self._protocol.usage_of(found) if found is not None else None


class _RepeatedKey(ValueError):
    pass


def _no_repeated_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise _RepeatedKey(key)
        seen[key] = value
    return seen


def answer_usage(
    body: bytes, content_type: str, protocol: GateProtocol = ANTHROPIC_MESSAGES
) -> dict[str, Any] | None:
    """The token counts in a whole answer body (``UsageReader`` fed once)."""
    reader = UsageReader(content_type, protocol)
    reader.feed(body)
    return reader.usage()


class _BadRequest(Exception):
    pass


class ModelGate:
    """A loopback HTTP server between the CLI and the provider route. See the module docstring."""

    def __init__(
        self,
        *,
        upstream: str,
        model: str,
        budget: StepBudget,
        output_cap: int,
        on_step: Callable[[int], Awaitable[None]],
        cli_token: SecretStr,
        broker_token: SecretStr,
        protocol: GateProtocol = ANTHROPIC_MESSAGES,
        transport: httpx.AsyncBaseTransport | None = None,
        on_answered: Callable[[GateCall], Awaitable[None]] | None = None,
        provider_kind: str | None = None,
    ) -> None:
        self._upstream = upstream.rstrip("/")
        self._provider_kind = provider_kind
        self._cli_token = cli_token
        self._broker_token = broker_token
        self._protocol = protocol
        self._model = model
        self._budget = budget
        self._output_cap = output_cap
        self._on_step = on_step
        self._on_answered = on_answered
        self._http = httpx.AsyncClient(
            transport=transport,
            timeout=httpx.Timeout(30.0, read=_READ_TIMEOUT_S),
            follow_redirects=False,
            trust_env=False,
        )
        self._server: asyncio.Server | None = None
        #: Every model call forwarded, in order (count_tokens not included).
        self.calls: list[GateCall] = []
        #: Set once a model call was refused because no step was left.
        self.limit_hit = False
        #: Set once the broker refused a model call for the run's max spend.
        self.spend_hit = False
        #: Set once the provider refused tools beside reasoning and then answered the same call
        #: with it off: later tool calls go with it off from the start.
        self.reasoning_refused = False
        #: Models the CLI named that are not the pinned one (refused, never forwarded).
        self.refused_models: list[str] = []
        #: Output caps a call asked for that were over the run's own, or not a whole number at all
        #: (refused, never forwarded), as the body gave them.
        self.refused_output_caps: list[Any] = []
        #: Answer counts the CLI asked one call for that were not exactly one (refused, never
        #: forwarded), as the body gave them.
        self.refused_answers: list[Any] = []
        #: Why a call was refused under its protocol's own rules (``GateProtocol.refusal``).
        self.refused_bodies: list[str] = []
        self.url = ""

    @property
    def protocol(self) -> GateProtocol:
        """The provider protocol this gate serves (``coding.protocols``)."""
        return self._protocol

    def _step_allowed(self) -> bool:
        """Whether a model call may still be sent: **no model call past ``max_steps``**. The one
        place that rule is enforced, so a test can take it away and see its own check fail."""
        return self._budget.allows()

    def _model_allowed(self, named: Any) -> bool:
        """Whether a call may name this model: **no silent model switch** (ADR 0001 rule 6). The
        one place that rule is enforced, as ``_step_allowed`` is for the step budget."""
        return bool(named == self._model)

    def _output_cap_refused(self, asked: tuple[Any, ...]) -> Any:
        """The first cap this call may not have, or ``_ALLOWED``.

        Refused: a value over the run's cap, a non-positive value (``< 1``), and a value that is
        not a whole number at all -- ``None``, a string, a float, an object, or a ``bool``, which
        Python counts as an ``int`` and which no provider reads as a token count. The gate does not
        coerce one: a body it cannot read is forwarded byte for byte and read by the provider
        anyway, so "I could not tell what this asks for" has to refuse rather than pass.

        An empty ``asked`` is handled by the caller, not here: a call naming no cap FIELD at all is
        refused for a different reason and says so in different words. ``_output_cap_words`` turns
        whichever value this returns into those words, so the four reasons above are not all
        answered as though the call had asked for too much.
        """
        for value in asked:
            if isinstance(value, bool) or not isinstance(value, int):
                return value
            if value < 1 or value > self._output_cap:
                return value
        return _ALLOWED

    def _answers_allowed(self, asked: Any) -> bool:
        """Whether a call may ask for this many answers: **one answer per step**. The one place
        that rule is enforced, as ``_step_allowed`` is for the step budget.

        ``None`` is a call that asked for no number, which every provider answers once. Anything
        else must be the integer 1: a larger count is several answers for one step, and a count
        that is not a count (a string, a float, a boolean, a zero) is a call whose number of
        answers this gate cannot know, which is the same thing as not being able to count it."""
        if asked is None:
            return True
        return isinstance(asked, int) and not isinstance(asked, bool) and asked == 1

    def _carries_cli_token(self, headers: list[tuple[str, str]]) -> bool:
        """Whether the request carries this box's CLI token, as its key or a bearer token."""
        expected = self._cli_token.get_secret_value().encode()
        for name, value in headers:
            lowered = name.lower()
            offered = value.removeprefix("Bearer ") if lowered == "authorization" else value
            if lowered in _CREDENTIAL_HEADERS and hmac.compare_digest(offered.encode(), expected):
                return True
        return False

    async def start(self) -> str:
        """Listen on a free loopback port; answer the base URL the CLI is given."""
        self._server = await asyncio.start_server(
            self._serve, host="127.0.0.1", port=0, limit=_MAX_HEADER_BYTES
        )
        port = self._server.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        return self.url

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        await self._http.aclose()

    # --- one connection ----------------------------------------------------------------------

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            try:
                method, target, headers, body = await _read_request(reader)
            except _BadRequest as bad:
                await _answer_error(writer, 400, "invalid_request_error", str(bad))
                return
            await self._handle(writer, method, target, headers, body)
        except (ConnectionError, asyncio.IncompleteReadError):
            return
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass

    async def _handle(
        self,
        writer: asyncio.StreamWriter,
        method: str,
        target: str,
        headers: list[tuple[str, str]],
        body: bytes,
    ) -> None:
        if not self._carries_cli_token(headers):
            # Not the CLI of this box: nothing is forwarded and no step is taken.
            await _answer_error(writer, 401, "authentication_error", "not this box's coding agent")
            return
        valid = validated_target(target, self._protocol)
        if method != "POST" or valid is None:
            await _answer_error(writer, 404, "not_found_error", "not a model call")
            return
        path, query = valid
        is_call = path == self._protocol.call_path
        forwarded = path + (f"?{query}" if query else "")
        try:
            parsed = json.loads(body, object_pairs_hook=_no_repeated_keys)
        except _RepeatedKey:
            # The gate would check one of the two values and the provider might read the other,
            # so the checks below would hold for a body that is not the one sent.
            await _answer_error(writer, 400, "invalid_request_error", "the body repeats a key")
            return
        except (ValueError, RecursionError):
            parsed = None
        if not isinstance(parsed, dict):
            # A body that is not a JSON object names no model, which is a different fault from
            # naming the wrong one: it is refused here and never counted as a model switch.
            await _answer_error(writer, 400, "invalid_request_error", "the body is not JSON")
            return
        named = self._protocol.model_of(parsed)
        if not self._model_allowed(named):
            self.refused_models.append(str(named))
            await _answer_error(
                writer,
                400,
                "invalid_request_error",
                "this run is pinned to one model and the call named another",
            )
            return
        refused = self._protocol.refusal(parsed) if is_call else None
        if refused is not None:
            self.refused_bodies.append(refused)
            await _answer_error(writer, 400, "invalid_request_error", refused)
            return
        asked = self._protocol.answers_asked(parsed)
        if is_call and not self._answers_allowed(asked):
            self.refused_answers.append(asked)
            await _answer_error(
                writer,
                400,
                "invalid_request_error",
                "a model call takes one step and may ask for one answer; this one asked for "
                "another number",
            )
            return
        caps = self._protocol.output_caps_asked(parsed)
        if is_call and not caps:
            # Named no cap FIELD at all. An explicit ``null`` does not reach here -- it is a field
            # the body carries, so ``output_caps_asked`` keeps it and the refusal below answers it
            # by name. The provider then applies its OWN default, which is not the run's -- so
            # forwarding this is the same unbounded answer the over-cap refusal below exists to
            # prevent, reached by leaving the field out instead of setting it high. ``max_tokens``
            # is required by the messages API and optional on the chat one, so on that protocol
            # this is the whole of the hole. Recorded as ``None``: the body named no number.
            self.refused_output_caps.append(None)
            await _answer_error(
                writer,
                400,
                "invalid_request_error",
                "a model call must name the output tokens it wants, so it can be held to the "
                "run's limit; this one named none",
            )
            return
        over = self._output_cap_refused(caps)
        if is_call and over is not _ALLOWED:
            self.refused_output_caps.append(over)
            await _answer_error(writer, 400, "invalid_request_error", _output_cap_words(over))
            return
        if is_call and self.spend_hit:
            # The broker refused the run's spend: no further call is sent or takes a step.
            await _answer_error(
                writer, 400, "invalid_request_error", "the run reached its max_spend limit"
            )
            return
        without_reasoning: bytes | None = None
        if is_call:
            # ``_step_allowed`` and ``take`` with no await between them: two calls in flight at
            # once cannot both take the last step.
            if not self._step_allowed():
                self.limit_hit = True
                await _answer_error(
                    writer, 400, "invalid_request_error", "the run reached its max_steps limit"
                )
                return
            self._budget.take()
            await self._on_step(self._budget.used)
            adjusted = self._protocol.for_provider(parsed, self._provider_kind)
            if adjusted is not None:
                body = json.dumps(adjusted).encode()
            quiet = self._protocol.without_reasoning(adjusted or parsed)
            if quiet is not None:
                without_reasoning = json.dumps(quiet).encode()
                if self.reasoning_refused:
                    body, without_reasoning = without_reasoning, None
        await self._forward(writer, method, forwarded, headers, body, is_call, without_reasoning)

    async def _forward(
        self,
        writer: asyncio.StreamWriter,
        method: str,
        forwarded: str,
        headers: list[tuple[str, str]],
        body: bytes,
        is_call: bool,
        without_reasoning: bytes | None,
    ) -> None:
        """Send one request on and relay its answer. ``without_reasoning`` is the body to send
        instead if the provider refuses this one for reasoning beside tools, or ``None``."""
        # The CLI's own token stops here: every credential header it sent is dropped and the
        # broker token, which only the gate holds, is the one the broker gets.
        sent = [
            (name, value)
            for name, value in headers
            if name.lower() not in _HOP_BY_HOP and name.lower() not in _CREDENTIAL_HEADERS
        ]
        sent.append(("x-api-key", self._broker_token.get_secret_value()))
        url = f"{self._upstream}{forwarded}"
        request = self._http.build_request(method, url, headers=sent, content=body)
        started_at = time.monotonic()
        try:
            response = await self._http.send(request, stream=True)
            if without_reasoning is not None and response.status_code == 400:
                # Reading it whole closes it; ``aiter_bytes`` below still relays what was read.
                if self._protocol.refuses_reasoning(await response.aread()):
                    request = self._http.build_request(
                        method, url, headers=sent, content=without_reasoning
                    )
                    response = await self._http.send(request, stream=True)
                    if response.status_code < 400:
                        # Only an answer shows that off is what this provider takes.
                        self.reasoning_refused = True
        except httpx.HTTPError as failure:
            if is_call:
                self.calls.append(GateCall(self._model, ok=False, status=502))
            # The type only: an ``httpx`` exception renders its request, which holds the token.
            await _answer_error(
                writer,
                502,
                "api_error",
                f"the provider route did not answer: {type(failure).__name__}",
            )
            return
        try:
            index = len(self.calls)
            if is_call:
                self.calls.append(
                    GateCall(
                        self._model, ok=response.status_code < 400, status=response.status_code
                    )
                )
            head = [f"HTTP/1.1 {response.status_code} {_reason(response.status_code)}"]
            for name, value in response.headers.multi_items():
                if name.lower() not in _HOP_BY_HOP:
                    head.append(f"{name}: {value}")
            head += ["Transfer-Encoding: chunked", "Connection: close", "", ""]
            writer.write("\r\n".join(head).encode("latin-1"))
            counts = UsageReader(response.headers.get("content-type", ""), self._protocol)
            refused = is_call and response.status_code == 403
            error = bytearray()
            async for chunk in response.aiter_bytes():
                if chunk:
                    if is_call:
                        counts.feed(chunk)
                    if refused and len(error) < _MAX_ERROR_BYTES:
                        error += chunk[: _MAX_ERROR_BYTES - len(error)]
                    writer.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                    await writer.drain()
            writer.write(b"0\r\n\r\n")
            await writer.drain()
            if refused and _error_code(bytes(error)) == SPEND_REFUSED:
                self.spend_hit = True
            if is_call and response.status_code < 400:
                # The whole answer has passed through: the call completed.
                answered = dataclasses.replace(
                    self.calls[index],
                    latency_ms=int((time.monotonic() - started_at) * 1000),
                    usage=counts.usage(),
                )
                self.calls[index] = answered
                if self._on_answered is not None:
                    await self._on_answered(answered)
        except httpx.HTTPError:
            # The stream broke after the head was sent: closing the connection is the only honest
            # signal left, and the CLI reads it as a failed call.
            return
        finally:
            await response.aclose()


_CREDENTIAL_HEADERS = frozenset({"x-api-key", "authorization"})

#: How much of a refused call's answer is read for its error code. A kernel error body is a few
#: hundred bytes; anything longer is not one.
_MAX_ERROR_BYTES = 16 * 1024


def _error_code(body: bytes) -> str | None:
    """The kernel error code of a refusal body (``{"error": {"code": …}}``), or ``None``."""
    try:
        error = json.loads(body).get("error")
    except (ValueError, AttributeError):
        return None
    code = error.get("code") if isinstance(error, dict) else None
    return code if isinstance(code, str) else None


def _output_cap_words(value: Any) -> str:
    """Why ``_output_cap_refused`` refused this value, in the words the caller is answered with.

    Four things are refused and only one of them is asking for too much, so one message cannot
    describe them all. Answering ``{"max_tokens": null}`` or ``{"max_tokens": 0}`` with "this one
    asked for more" states the opposite of what the body did, and the client reading it is the
    party that has to act on it.

    The refused value itself is never quoted back: it is whatever the body carried, and a message
    is not the place to echo it.
    """
    if value is None:
        return (
            "a model call must name the output tokens it wants, so it can be held to the run's "
            "limit; this one named a cap as null"
        )
    if isinstance(value, bool) or not isinstance(value, int):
        return (
            "a model call must name the output tokens it wants as a whole number, so it can be "
            "held to the run's limit; this one named a cap that is not one"
        )
    if value < 1:
        return "a model call must ask for at least one output token; this one asked for fewer"
    return "a model call may ask for at most the run's output-token limit; this one asked for more"


def _reason(status: int) -> str:
    try:
        return HTTPStatus(status).phrase
    except ValueError:
        return "Unknown"


async def _answer_error(
    writer: asyncio.StreamWriter, status: int, error_type: str, message: str
) -> None:
    """An error in the provider's own shape, so the CLI reports it as it would the provider's."""
    body = json.dumps({"type": "error", "error": {"type": error_type, "message": message}}).encode()
    head = (
        f"HTTP/1.1 {status} {_reason(status)}\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n"
        "Connection: close\r\n\r\n"
    )
    writer.write(head.encode("latin-1") + body)
    await writer.drain()


async def _read_request(
    reader: asyncio.StreamReader,
) -> tuple[str, str, list[tuple[str, str]], bytes]:
    try:
        raw = await reader.readuntil(b"\r\n\r\n")
    except asyncio.LimitOverrunError:
        raise _BadRequest("the request head is too large") from None
    lines = raw.decode("latin-1").split("\r\n")
    try:
        method, target, _version = lines[0].split(" ", 2)
    except ValueError:
        raise _BadRequest("not an HTTP request") from None
    if not target.startswith("/"):
        raise _BadRequest("the target is not a path")
    headers: list[tuple[str, str]] = []
    for line in lines[1:]:
        if not line:
            continue
        name, sep, value = line.partition(":")
        if not sep:
            raise _BadRequest("a header line has no colon")
        headers.append((name.strip(), value.strip()))
    fields = {name.lower(): value for name, value in headers}
    if "chunked" in fields.get("transfer-encoding", "").lower():
        body = await _read_chunked(reader)
    else:
        try:
            length = int(fields.get("content-length", "0"))
        except ValueError:
            raise _BadRequest("the content length is not a number") from None
        if length < 0 or length > MAX_BODY_BYTES:
            raise _BadRequest("the body is too large")
        body = await reader.readexactly(length)
    return method, target, headers, body


async def _read_chunked(reader: asyncio.StreamReader) -> bytes:
    body = bytearray()
    while True:
        size_line = await reader.readuntil(b"\r\n")
        try:
            size = int(size_line.split(b";", 1)[0].strip(), 16)
        except ValueError:
            raise _BadRequest("a chunk size is not a number") from None
        if size == 0:
            # Trailers, if any, end with an empty line.
            while (await reader.readuntil(b"\r\n")) != b"\r\n":
                pass
            return bytes(body)
        if len(body) + size > MAX_BODY_BYTES:
            raise _BadRequest("the body is too large")
        body += await reader.readexactly(size)
        await reader.readexactly(2)
