# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Conversation memory through the run's binding (M07 rule 8; M06 6.6; phase 3 Task 5a).

Loaded once at start (and so on resume): the conversation continues from it. Each turn is appended
when it ends, **with its tool calls and their results** in ADR 0001's neutral format, so a later
run of the thread sees the agent's own tool work and not only what was said. Opaque provider parts
keep their provider and model tag and are replayed only to that model (the kernel adapter's
``replay_filter``, which leaves a trace note the engine reports).

A tool call is stored under the **tool id** (``files.list``), not the wire name the model was
offered (``files_list``): the wire name is an encoding for one request, and a stored conversation
must read the same whichever tools a later version pins. Replaying turns the ids back into wire
names.
"""

import hashlib
import re
from collections.abc import Mapping, Sequence

from oaf_kernel.providers import Message, Part, ToolCallPart, ToolResultPart

from oaf_engines.minimal.tools import ToolsUnavailable, wire_name

__all__ = [
    "for_replay",
    "for_storage",
    "is_provider_call_id",
    "legacy_stored_call_id",
    "provider_call_id",
    "stored_call_id",
]

#: The tool call ids every provider this engine speaks accepts. OpenAI refuses a ``call_id`` longer
#: than 64 characters (``string_above_max_length``) and Anthropic refuses anything outside this
#: alphabet, so an id this box makes up must fit both (oaf-engines#93).
_PROVIDER_CALL_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def is_provider_call_id(call_id: str) -> bool:
    """Whether ``call_id`` is one every provider accepts as a tool call id."""
    return _PROVIDER_CALL_ID.fullmatch(call_id) is not None


def _hashed(text: str) -> str:
    # ``st_`` and 40 hex characters: 43 in all, inside both providers' rules, and stable, so the
    # same input always names the same call -- the call and its result must carry one id.
    return "st_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:40]


def stored_call_id(key: str) -> str:
    """The id of a call this box shows from M9's ledger row ``key``, not from the model.

    It used to be ``stored:<key>``, and the key is ``<run id>:<step>:<item>`` -- 80 characters and
    more. OpenAI refused it on the first model call of every resumed box that had run an approved
    call: ``Invalid 'input[2].call_id': string too long. Expected a string with maximum length 64``
    (oaf-engines#93). Anthropic models through the same route accepted it, which is why it hid.
    """
    # Hashed from the legacy spelling on purpose: ``provider_call_id`` of a remembered
    # ``stored:<key>`` is then this same id, so an old turn and a new one name the call alike.
    return _hashed(legacy_stored_call_id(key))


def legacy_stored_call_id(key: str) -> str:
    """The id an earlier release gave the same call, still present in remembered conversations."""
    return f"stored:{key}"


def provider_call_id(call_id: str) -> str:
    """``call_id`` as it can be sent: unchanged when a provider accepts it, else a stable hash."""
    return call_id if is_provider_call_id(call_id) else _hashed(call_id)


def _renamed(messages: Sequence[Message], rename: Mapping[str, str] | None) -> list[Message]:
    out: list[Message] = []
    for message in messages:
        parts: list[Part] = []
        changed = False
        for part in message.parts:
            if isinstance(part, ToolCallPart):
                update: dict[str, str] = {}
                name = rename.get(part.name) if rename is not None else _wire(part.name)
                if name is not None and name != part.name:
                    update["name"] = name
                if rename is None and not is_provider_call_id(part.id):
                    update["id"] = provider_call_id(part.id)
                if update:
                    part = part.model_copy(update=update)
                    changed = True
            elif (
                isinstance(part, ToolResultPart)
                and rename is None
                and not is_provider_call_id(part.tool_call_id)
            ):
                # The result follows its call: both are rewritten by the same function.
                part = part.model_copy(update={"tool_call_id": provider_call_id(part.tool_call_id)})
                changed = True
            parts.append(part)
        out.append(message.model_copy(update={"parts": parts}) if changed else message)
    return out


def _wire(tool_id: str) -> str:
    try:
        return wire_name(tool_id)
    except ToolsUnavailable:
        return tool_id


def for_storage(messages: Sequence[Message], tool_ids: Mapping[str, str]) -> list[Message]:
    """A turn as stored: each tool call named by its tool id (``tool_ids``: wire name -> id)."""
    return _renamed(messages, tool_ids)


def for_replay(messages: Sequence[Message]) -> list[Message]:
    """Remembered messages as sent to a model: each tool call named by its wire name.

    A remembered call id no provider accepts -- an earlier release's ``stored:<key>`` -- is replaced
    by a stable hash, on the call and on its result alike, so a conversation that already holds
    one can still be continued with an OpenAI model (oaf-engines#93).
    """
    return _renamed(messages, None)
