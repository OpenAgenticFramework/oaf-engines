# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The coding CLI's structured output, one JSON line at a time, as what the engine reports.

The CLI runs with ``--output-format stream-json``: every line on its stdout is one JSON object with
a ``type``. This module turns each line into zero or more **items** and decides nothing about the
run; the adapter decides what each item becomes.

====================  ============================================================================
line                  item
====================  ============================================================================
``system`` / init     ``Init``: the session id, the model, where the API key came from, and the
                      state of each tool server the CLI started
``assistant``         a ``Log`` line per text block and per tool call, and one ``ModelTurn`` per
                      model answer (the CLI writes one line per content block, so a message id is
                      counted once)
``user``              a ``Log`` line for a tool result that is an error (a failed call goes back
                      to the agent inside the CLI; the run view still shows it)
``result``            ``Result``: whether the CLI finished, its final text, its token counts
anything else         nothing, or a ``Log`` line holding the text when the line is not JSON
====================  ============================================================================

**Bounded.** M09 caps an event payload at 64 KiB, and a log line is read by a person, so every line
is cut at ``MAX_LINE`` characters and says so. Nothing here masks: every line leaves the engine
through its masking filter, the same one the minimal engine uses.

**Usage is trace, not record.** The token counts come from the CLI's own report and go into the
run's events as the engine's trace; the broker's record is the usage of record (ADR 0001 rule 7).
A count the CLI did not report is ``None``, never a zero.
"""

import json
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "MAX_LINE",
    "Init",
    "Log",
    "ModelTurn",
    "Result",
    "StreamItem",
    "StreamMapper",
    "usage_of",
]

#: The longest log line the engine writes, in characters.
MAX_LINE = 4000

#: How much of a tool call's input or a tool error goes into its log line.
_DETAIL = 300


@dataclass(frozen=True)
class Init:
    """The CLI's first line: who it is talking to and with what."""

    session_id: str | None
    model: str | None
    api_key_source: str | None
    #: Tool server name -> the state the CLI reports for it (``connected``, ``failed``, ...).
    tool_servers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Log:
    line: str


@dataclass(frozen=True)
class ModelTurn:
    """One answer of the model, as the CLI received it."""

    model: str | None
    usage: dict[str, Any] | None


@dataclass(frozen=True)
class Result:
    """The CLI's last line: ``ok`` when it finished the task, with its final text."""

    ok: bool
    text: str
    subtype: str
    usage: dict[str, Any] | None
    session_id: str | None


StreamItem = Init | Log | ModelTurn | Result


def _cut(text: str, limit: int = MAX_LINE) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f" [cut at {limit} characters]"


def usage_of(raw: Any) -> dict[str, Any] | None:
    """The CLI's token counts as M07's ``Usage`` fields, or ``None`` when it reported none."""
    if not isinstance(raw, dict):
        return None

    def count(name: str) -> int | None:
        value = raw.get(name)
        return (
            value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
        )

    usage = {
        "input_tokens": count("input_tokens"),
        "output_tokens": count("output_tokens"),
        "cached_tokens": count("cache_read_input_tokens"),
    }
    if all(value is None for value in usage.values()):
        return None
    return usage


def _detail(value: Any) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        text = str(value)
    return _cut(text, _DETAIL)


def _tool_result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            str(part.get("text", "")) for part in content if isinstance(part, dict)
        ).strip()
    return ""


class StreamMapper:
    """Turns the CLI's lines into items. One mapper per CLI process: it remembers which model
    answers it has counted."""

    def __init__(self) -> None:
        self._seen_messages: set[str] = set()

    def feed(self, raw: str) -> list[StreamItem]:
        text = raw.strip()
        if not text:
            return []
        try:
            line = json.loads(text)
        except ValueError:
            return [Log(_cut(text))]
        if not isinstance(line, dict):
            return [Log(_cut(text))]
        kind = line.get("type")
        if kind == "system" and line.get("subtype") == "init":
            return [self._init(line)]
        if kind == "assistant":
            return self._assistant(line)
        if kind == "user":
            return self._tool_errors(line)
        if kind == "result":
            return [self._result(line)]
        return []

    @staticmethod
    def _init(line: dict[str, Any]) -> Init:
        servers: dict[str, str] = {}
        for server in line.get("mcp_servers") or ():
            if isinstance(server, dict) and isinstance(server.get("name"), str):
                servers[server["name"]] = str(server.get("status", "unknown"))
        session = line.get("session_id")
        model = line.get("model")
        source = line.get("apiKeySource")
        return Init(
            session_id=session if isinstance(session, str) else None,
            model=model if isinstance(model, str) else None,
            api_key_source=source if isinstance(source, str) else None,
            tool_servers=servers,
        )

    def _assistant(self, line: dict[str, Any]) -> list[StreamItem]:
        message = line.get("message")
        if not isinstance(message, dict):
            return []
        items: list[StreamItem] = []
        for block in message.get("content") or ():
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and isinstance(block.get("text"), str):
                if block["text"].strip():
                    items.append(Log(_cut(block["text"])))
            elif block.get("type") == "tool_use":
                name = block.get("name")
                items.append(Log(f"tool call: {name} {_detail(block.get('input'))}"))
        message_id = message.get("id")
        if isinstance(message_id, str) and message_id not in self._seen_messages:
            self._seen_messages.add(message_id)
            model = message.get("model")
            items.append(
                ModelTurn(
                    model=model if isinstance(model, str) else None,
                    usage=usage_of(message.get("usage")),
                )
            )
        return items

    @staticmethod
    def _tool_errors(line: dict[str, Any]) -> list[StreamItem]:
        message = line.get("message")
        if not isinstance(message, dict):
            return []
        items: list[StreamItem] = []
        for block in message.get("content") or ():
            if (
                isinstance(block, dict)
                and block.get("type") == "tool_result"
                and block.get("is_error") is True
            ):
                detail = _cut(_tool_result_text(block.get("content")), _DETAIL)
                items.append(Log(f"tool error: {detail}"))
        return items

    @staticmethod
    def _result(line: dict[str, Any]) -> Result:
        text = line.get("result")
        subtype = line.get("subtype")
        session = line.get("session_id")
        return Result(
            ok=line.get("is_error") is False and subtype == "success",
            text=text if isinstance(text, str) else "",
            subtype=subtype if isinstance(subtype, str) else "unknown",
            usage=usage_of(line.get("usage")),
            session_id=session if isinstance(session, str) else None,
        )
