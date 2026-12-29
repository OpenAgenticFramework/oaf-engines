# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The provider protocols the step gate can serve.

The gate's rules are the harness's and belong to no protocol: a step before every model call, no
call past ``max_steps``, no model but the pinned one, the broker's max-spend refusal ends the run
(``coding.gate``). What *is* protocol-shaped is only this:

* **which path is a model call**, and which path generates nothing and so takes no step
  (Anthropic's ``count_tokens``; the OpenAI protocol has no such path, so it has none);
* **which query parameters** the CLI may send with it (Anthropic marks beta requests
  ``?beta=true``);
* **where the body names the model**, which is what the no-silent-switch rule reads;
* **where the body asks for several answers in one call**, which is what the one-answer-per-step
  rule reads (OpenAI's ``n``; the Anthropic messages API has no such parameter, so it names none);
* **where the answer keeps its token counts** — in a stream event and in a whole answer — and what
  each provider calls them (``UsageNames``).

A ``GateProtocol`` is those answers and nothing else, so adding a protocol adds data, not a
branch in the gate. ``GATE_PROTOCOLS`` maps M04's protocol name to one, and an engine's descriptor
decides which of them its runs may use: the gate serving a protocol is not the same as an engine
declaring it. Each per-CLI engine declares the one its own CLI speaks, and a run on any other
protocol is refused before that CLI starts.

**Not here yet:** ``bedrock_converse`` (the broker cannot sign SigV4 until P3-5e, ruling S0-6) and
``gemini``, whose request names the model in the path rather than in the body, so it needs a path
pattern rather than an exact path — a change to the gate's matching, not another row.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from oaf_kernel.providers import ProviderProtocol

from oaf_engines.coding.stream import UsageNames, token_counts

__all__ = [
    "ANTHROPIC_MESSAGES",
    "GATE_PROTOCOLS",
    "OPENAI_CHAT",
    "OPENAI_RESPONSES",
    "GateProtocol",
]


@dataclass(frozen=True)
class GateProtocol:
    """One provider protocol as the step gate needs to read it. See the module docstring."""

    #: M04's name for it, the one a ``BoxRoute`` carries.
    name: ProviderProtocol
    #: The one path that is a model call: it takes a step and is reported before it is sent.
    call_path: str
    #: Paths forwarded without a step: they count a prompt and generate nothing.
    free_paths: frozenset[str]
    #: The only query parameters the gate forwards.
    allowed_query: frozenset[str]
    #: Where the request body names the model.
    model_field: tuple[str, ...]
    #: Where the request body asks for several answers to one call, or ``None`` when the protocol's
    #: API has no such parameter. A call asking for anything but one answer is refused
    #: (``ModelGate._answers_allowed``): the gate takes one step per call, so a call generating
    #: five answers would be five answers for one step.
    answers_field: tuple[str, ...] | None
    #: Every place this protocol's API lets a request cap the answer's output tokens. **All of
    #: them**, not the one our CLI happens to send: the gate forwards the request body byte for
    #: byte (``ModelGate._forward`` passes ``content=body``), so a field the gate does not read
    #: still reaches the provider and is still honoured. The chat protocol has two spellings, and
    #: a guard reading one of them is bypassed by sending the other.
    output_cap_fields: tuple[tuple[str, ...], ...]
    #: What this provider calls each token count.
    usage_names: UsageNames
    #: Where a streamed event keeps its usage object, by the event's ``type`` field. ``None`` as a
    #: key means "any event": the OpenAI protocol sends counts on an ordinary chunk.
    stream_usage_at: Mapping[str | None, tuple[str, ...]]
    #: Where a whole (not streamed) answer keeps its usage object.
    answer_usage_at: tuple[str, ...]
    #: The one output cap field a provider kind takes, where it takes only one of
    #: ``output_cap_fields``. OpenAI's newer models refuse ``max_tokens`` and take only
    #: ``max_completion_tokens``, where OpenRouter and local servers take ``max_tokens``
    #: (oaf-engines#74). A kind not named here gets the body as the CLI sent it.
    cap_field_by_kind: Mapping[str, str] = field(default_factory=dict)
    #: The body field that sets how much the model reasons, and the value that turns it off, or
    #: ``None`` when no provider on this protocol refuses tools beside it (``without_reasoning``).
    reasoning_off: tuple[str, str] | None = None
    #: Body fields refused outright: each makes the provider do more than answer one call the gate
    #: can see whole, or keep or reuse state on its side.
    refused_fields: frozenset[str] = frozenset()
    #: Body fields that must carry exactly this value.
    required_fields: Mapping[str, Any] = field(default_factory=dict)
    #: Whether every tool the body declares must be a function the CLI runs itself. A tool the
    #: provider runs (web search, code, a remote MCP server) reaches outside the box, which goes
    #: out only through broker routes, and runs model turns of its own inside one step.
    function_tools_only: bool = False
    #: Item ``type`` values and keys refused anywhere under ``nested_fields`` (the conversation, not
    #: the tool schemas, where a parameter may well be called ``file_id``): each points the provider
    #: at something it stored, or at an address for it to fetch.
    nested_fields: tuple[str, ...] = ()
    refused_nested_types: frozenset[str] = frozenset()
    refused_nested_keys: frozenset[str] = frozenset()
    #: Whether an ``image_url`` anywhere in the body must carry the image itself (a ``data:``
    #: address) rather than an address for the provider to fetch.
    inline_images_only: bool = False

    @property
    def allowed_paths(self) -> frozenset[str]:
        """Every path the gate forwards, matched exactly."""
        return frozenset({self.call_path, *self.free_paths})

    def refusal(self, body: Mapping[str, Any]) -> str | None:
        """Why the gate refuses this call body under this protocol's own rules, or ``None``."""
        for name in sorted(self.refused_fields):
            if name in body:
                return f"a model call may not set {name!r} here"
        for name, value in self.required_fields.items():
            sent = body.get(name, _MISSING)
            if type(sent) is not type(value) or sent != value:
                return f"a model call must set {name!r} to {json.dumps(value)}"
        if self.function_tools_only:
            tools = body.get("tools", [])
            if not isinstance(tools, list) or any(
                not isinstance(t, Mapping) or t.get("type") != "function" for t in tools
            ):
                return "a model call may declare function tools only"
            choice = body.get("tool_choice", "auto")
            if choice not in ("auto", "none", "required") and not (
                isinstance(choice, Mapping) and choice.get("type") == "function"
            ):
                return "a model call may choose a function tool only"
        if self.refused_nested_types or self.refused_nested_keys or self.inline_images_only:
            found = _nested(
                [body.get(name) for name in self.nested_fields],
                self.refused_nested_types,
                self.refused_nested_keys,
                inline_images=self.inline_images_only,
            )
            if found is not None:
                return f"a model call may not carry {found!r} here"
        return None

    def model_of(self, body: Any) -> Any:
        """The model this request names, as the body gives it (any type: the gate compares it with
        the pinned name and refuses anything else, including ``None``)."""
        return _at(body, self.model_field)

    def answers_asked(self, body: Any) -> Any:
        """How many answers this request asked for, as the body gives it (any type: the gate
        refuses anything that is not exactly one). ``None`` means it asked for no particular
        number — the field is absent, or this protocol has no such field at all, in which case
        nothing is read from the body and a field of that name means nothing here."""
        if self.answers_field is None:
            return None
        return _at(body, self.answers_field)

    def output_caps_asked(self, body: Any) -> tuple[Any, ...]:
        """Every output cap field this request carries, as the body gives them (any type, including
        an explicit ``None``: the gate refuses anything that is not a positive whole number at or
        under the run's own cap). Only a field the body does not carry is left out, so an empty
        tuple means it named no cap field at all and the provider's own default applies."""
        found = [_at(body, field, _MISSING) for field in self.output_cap_fields]
        return tuple(value for value in found if value is not _MISSING)

    def for_provider(self, body: Mapping[str, Any], kind: str | None) -> dict[str, Any] | None:
        """``body`` with its output cap under the one field ``kind`` takes, or ``None`` when it
        needs no change. Called only after the gate has checked every cap the body names, so the
        value kept is one the gate allowed: the smallest of them, which is the cap the provider
        would have applied had it honoured them all. A body naming no cap is left as it is."""
        target = self.cap_field_by_kind.get(kind) if kind is not None else None
        if target is None:
            return None
        names = [f[0] for f in self.output_cap_fields if len(f) == 1 and f[0] in body]
        if not names or names == [target]:
            return None
        changed = {k: v for k, v in body.items() if k not in names}
        changed[target] = min(body[name] for name in names)
        return changed

    def without_reasoning(self, body: Mapping[str, Any]) -> dict[str, Any] | None:
        """``body`` with the model's reasoning turned off, or ``None`` when that changes nothing
        a provider could have refused: the call carries no tools, or it is off already."""
        if self.reasoning_off is None or not body.get("tools"):
            return None
        name, off = self.reasoning_off
        return None if body.get(name) == off else {**body, name: off}

    def refuses_reasoning(self, answer: bytes) -> bool:
        """Whether a ``400`` body is the provider refusing tools beside reasoning: its message names
        function tools and the field. Each model words the rest its own way ("conflict with",
        "are not supported"), and only some name the value to send instead: gpt-5.4 said ``'none'``,
        gpt-6.2-sol says nothing (#87). A refusal of the effort value itself names the field but no
        tools, so it is not this."""
        if self.reasoning_off is None:
            return False
        try:
            message = _at(json.loads(answer), ("error", "message"))
        except ValueError:
            return False
        name, off = self.reasoning_off
        if not isinstance(message, str):
            return False
        return "function tools" in message.lower() and name in message

    def usage_of(self, raw: Any) -> dict[str, Any] | None:
        """``raw`` as M07's ``Usage`` fields, or ``None`` when it carries none."""
        return token_counts(raw, self.usage_names)

    def stream_usage(self, event: Any) -> Any:
        """The usage object one event of a streamed answer carries, or ``None``."""
        if not isinstance(event, Mapping):
            return None
        kind = event.get("type")
        path = self.stream_usage_at.get(kind) if isinstance(kind, str) else None
        if path is None:
            # No event type to key on (the OpenAI protocol): the protocol's one place, if it has
            # one. A protocol that keys on the type has no such entry, so an event it does not
            # name carries nothing.
            path = self.stream_usage_at.get(None)
        if path is None:
            return None
        found = _at(event, path)
        return found if isinstance(found, Mapping) else None

    def answer_usage(self, whole: Any) -> Any:
        """The usage object a whole answer carries, or ``None``."""
        found = _at(whole, self.answer_usage_at)
        return found if isinstance(found, Mapping) else None


_MISSING = object()
_MAX_DEPTH = 64


def _nested(
    body: Any, types: frozenset[str], keys: frozenset[str], *, inline_images: bool = False
) -> str | None:
    """The first refused ``type`` value or key anywhere in ``body``, or with ``inline_images`` an
    ``image_url`` that is not a ``data:`` address. Past ``_MAX_DEPTH`` levels the body is answered
    as refused, not walked: a body nested that deep is not a model call."""
    stack: list[tuple[Any, int]] = [(body, 0)]
    while stack:
        node, depth = stack.pop()
        if depth > _MAX_DEPTH:
            return "a body nested this deep"
        if isinstance(node, list):
            stack.extend((item, depth + 1) for item in node)
        elif isinstance(node, Mapping):
            for key, value in node.items():
                if key in keys:
                    return str(key)
                if inline_images and key == "image_url":
                    url = value.get("url") if isinstance(value, Mapping) else value
                    if not (isinstance(url, str) and url[:5].lower() == "data:"):
                        return "image_url"
                if key == "type" and isinstance(value, str) and value in types:
                    return value
                stack.append((value, depth + 1))
    return None


def _at(value: Any, path: tuple[str, ...], default: Any = None) -> Any:
    for name in path:
        if not isinstance(value, Mapping) or name not in value:
            return default
        value = value[name]
    return value


#: Anthropic's messages API: ``POST /v1/messages``, with ``count_tokens`` free of a step. The input
#: count arrives in ``message_start`` and the final output count in ``message_delta``, so the last
#: of each wins (``UsageReader`` keeps only the latest).
ANTHROPIC_MESSAGES = GateProtocol(
    name="anthropic_messages",
    call_path="/v1/messages",
    free_paths=frozenset({"/v1/messages/count_tokens"}),
    allowed_query=frozenset({"beta"}),
    model_field=("model",),
    # The messages API has no "give me several answers" parameter, so there is none to read.
    answers_field=None,
    # This API has one spelling and requires it on every request.
    output_cap_fields=(("max_tokens",),),
    usage_names=UsageNames(
        input_tokens=("input_tokens",),
        output_tokens=("output_tokens",),
        cached_tokens=("cache_read_input_tokens",),
    ),
    stream_usage_at={"message_start": ("message", "usage"), "message_delta": ("usage",)},
    answer_usage_at=("usage",),
)

#: The OpenAI chat-completions API: ``POST /chat/completions``, with no ``/v1``: a provider's
#: address for this protocol already ends in it, and the broker adds this path after that address.
#: There is no token-counting path,
#: so every forwarded request is a model call and takes a step. A streamed answer carries its
#: counts on a chunk of its own (``stream_options.include_usage``), with no event type to key on.
OPENAI_CHAT = GateProtocol(
    name="openai_chat",
    call_path="/chat/completions",
    free_paths=frozenset(),
    allowed_query=frozenset(),
    model_field=("model",),
    # ``n`` asks the provider for several answers to one request, billed and generated per answer.
    answers_field=("n",),
    # ``max_completion_tokens`` is this API's current name for the cap and ``max_tokens`` the
    # older one; a provider may honour either, so the gate reads both.
    output_cap_fields=(("max_tokens",), ("max_completion_tokens",)),
    # OpenAI itself refuses ``max_tokens`` on its newer models ("Use 'max_completion_tokens'
    # instead"), so a call to an ``openai`` provider carries the newer name only. Others on this
    # protocol (OpenRouter, Ollama, other compatible servers) keep the body as sent.
    cap_field_by_kind={"openai": "max_completion_tokens"},
    # OpenAI's chat API refuses function tools beside reasoning on its newer models and says to
    # send this instead. Older models refuse the field altogether, so it is never sent first.
    reasoning_off=("reasoning_effort", "none"),
    usage_names=UsageNames(
        input_tokens=("prompt_tokens",),
        output_tokens=("completion_tokens",),
        cached_tokens=("prompt_tokens_details", "cached_tokens"),
    ),
    stream_usage_at={None: ("usage",)},
    answer_usage_at=("usage",),
)

#: OpenAI's Responses API: ``POST /responses`` on the same ``openai_chat`` route, so M04, the broker
#: and the route are unchanged and only the path under it differs. The gate serves it in place of
#: the chat API when the route's provider is OpenAI itself and the CLI can speak it
#: (``CodingCli.speaks_openai_responses``): OpenAI's newer models take function tools only here
#: (oaf-engines#87; gpt-6.2-sol refuses them on chat whatever the reasoning effort). It has no
#: "several answers" parameter and one name for the cap, and takes tools beside reasoning, so
#: nothing is retried. A streamed answer carries its counts on its closing event.
OPENAI_RESPONSES = GateProtocol(
    name="openai_chat",
    call_path="/responses",
    free_paths=frozenset(),
    allowed_query=frozenset(),
    model_field=("model",),
    answers_field=None,
    output_cap_fields=(("max_output_tokens",),),
    # A background answer is generated after the call ends and fetched by a poll the gate refuses,
    # so its usage is never read; the others pull in a stored conversation, prompt or response,
    # and the hosted-tool call limit has nothing to limit once only functions are allowed.
    refused_fields=frozenset(
        {
            "background",
            "previous_response_id",
            "conversation",
            "prompt",
            "max_tool_calls",
            "context_management",
        }
    ),
    # OpenAI keeps a response unless told not to, and a run's prompts are not its to keep.
    required_fields={"store": False},
    function_tools_only=True,
    # An item OpenAI stored, and a file it holds or would fetch from an address.
    nested_fields=("input", "instructions"),
    refused_nested_types=frozenset({"item_reference"}),
    refused_nested_keys=frozenset({"file_id", "file_url"}),
    # An image by address is one more thing the provider fetches from outside the box.
    inline_images_only=True,
    usage_names=UsageNames(
        input_tokens=("input_tokens",),
        output_tokens=("output_tokens",),
        cached_tokens=("input_tokens_details", "cached_tokens"),
    ),
    stream_usage_at={
        "response.completed": ("response", "usage"),
        "response.incomplete": ("response", "usage"),
        "response.failed": ("response", "usage"),
    },
    answer_usage_at=("usage",),
)

#: Every protocol the gate can serve, by M04's name for it. ``OPENAI_RESPONSES`` is not here: it
#: shares the chat API's route name, and is chosen over it by provider kind, not by name.
GATE_PROTOCOLS: Mapping[ProviderProtocol, GateProtocol] = {
    protocol.name: protocol for protocol in (ANTHROPIC_MESSAGES, OPENAI_CHAT)
}
