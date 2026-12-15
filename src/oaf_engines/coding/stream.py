# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""What a coding CLI's output stream becomes, whichever CLI wrote it.

Every coding CLI prints its own stream in its own shape, so **reading that stream is the per-CLI
half** (``engine_a.stream_map`` for the first one). What the stream becomes is the same for all of
them: the four items below, which the base adapter (``coding.adapter``) turns into the run's
events. A per-CLI mapper is anything that answers ``feed(line) -> list[StreamItem]``
(``StreamSource``), and it decides nothing about the run.

**Bounded.** M09 caps an event payload at 64 KiB, and a log line is read by a person, so every
line is cut at ``MAX_LINE`` characters and says so. Nothing here masks: every line leaves the
engine through its masking filter, the same one the minimal engine uses.

**Usage is trace, not record.** Token counts come from the CLI's own report and go into the run's
events as the engine's trace; the broker's record is the usage of record (ADR 0001 rule 7). A count
the CLI did not report is ``None``, never a zero. ``UsageNames`` says where one protocol or CLI
keeps each count, so the mapping from a provider's names to M07's three fields is written once.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

__all__ = [
    "MAX_LINE",
    "Init",
    "Log",
    "ModelTurn",
    "Result",
    "StreamItem",
    "StreamSource",
    "UsageNames",
    "cut",
    "token_counts",
]

#: The longest log line the engine writes, in characters.
MAX_LINE = 4000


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
    """The CLI's last line: ``ok`` when it finished the task, with its final text.

    ``closing`` is false for a CLI that prints no closing line and reports its latest text instead.
    Such a text is the answer only if the process then exits cleanly: the base fails a run whose
    CLI stopped with another exit code after it."""

    ok: bool
    text: str
    subtype: str
    usage: dict[str, Any] | None
    session_id: str | None
    closing: bool = True


StreamItem = Init | Log | ModelTurn | Result


class StreamSource(Protocol):
    """One CLI process's output, line by line, as items. One source per process: it may remember
    what it has already counted."""

    def feed(self, raw: str) -> list[StreamItem]: ...


def cut(text: str, limit: int = MAX_LINE) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f" [cut at {limit} characters]"


@dataclass(frozen=True)
class UsageNames:
    """Where one protocol (or one CLI's report) keeps each of M07's three token counts. Each is a
    path into the usage object, so a count nested one level down (OpenAI's cached tokens) is named
    the same way as a top-level one."""

    input_tokens: tuple[str, ...]
    output_tokens: tuple[str, ...]
    cached_tokens: tuple[str, ...]


def _count(raw: Mapping[str, Any], path: tuple[str, ...]) -> int | None:
    """The count at ``path``, or ``None`` when it is missing or is not a count. A boolean is not a
    count, and neither is a negative number: both are reported unknown rather than as a zero."""
    value: Any = raw
    for name in path:
        if not isinstance(value, Mapping):
            return None
        value = value.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def token_counts(raw: Any, names: UsageNames) -> dict[str, Any] | None:
    """``raw`` as M07's ``Usage`` fields, or ``None`` when it carries none of them."""
    if not isinstance(raw, Mapping):
        return None
    usage = {
        "input_tokens": _count(raw, names.input_tokens),
        "output_tokens": _count(raw, names.output_tokens),
        "cached_tokens": _count(raw, names.cached_tokens),
    }
    if all(value is None for value in usage.values()):
        return None
    return usage
