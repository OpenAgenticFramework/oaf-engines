# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""**opencode's** structured output, one JSON line at a time, as what the engine reports.

Per-CLI, with ``engine_a.cli``: the items it produces are the base's (``coding.stream``), and the
base adapter decides what each one becomes, so the gate, the toolset and the adapter are untouched
by which CLI engine A runs -- this module and ``engine_a.cli`` are the whole of the difference.

The CLI runs with ``--format json``: every line on its stdout is one JSON object carrying a
``type``, a ``sessionID`` and the message **part** the type is about (opencode 1.19.6,
``packages/opencode/src/cli/cmd/run.ts``; the part shapes are
``packages/schema/src/v1/session.ts``).

====================  ============================================================================
line                  item
====================  ============================================================================
first line of any     ``Init``: the session id. **Nothing else**: this CLI's stream names neither
kind                  the model it is talking to nor where its credential came from, so both are
                      reported unknown rather than filled in from what the engine asked for
``text``              a ``Log`` line, and a ``Result`` holding that text: see below
``tool_use``          a ``Log`` line per finished tool call, and one per failed one
``step_finish``       one ``ModelTurn``, with the token counts of that step added to the run's
``error``             a ``Log`` line, and a ``Result`` that did not finish
``step_start``,       nothing. Reasoning is the model's private thinking and does not belong in a
``reasoning``         run's log
anything else         nothing, or a ``Log`` line holding the text when the line is not JSON
====================  ============================================================================

**The answer is the last text the CLI wrote.** This CLI prints no closing line: its loop ends when
the session goes idle, and the last thing on stdout is whatever part ended last. So a ``Result`` is
reported for **every** finished text part, and the base keeps the latest — which is the final
answer, with the run's token counts as they stood. An ``error`` line reports a ``Result`` that did
not finish, so an error after the last text is what the run ends on. A text is not a closing line
(``Result.closing`` is false), so the base takes it as the answer only when the process exits with
``0``: a CLI killed half way has said something and finished nothing. A process that printed no text
at all reports no ``Result`` and the base ends the run with ``engine.cli_exited``.

**Bounded.** M09 caps an event payload at 64 KiB, and a log line is read by a person, so every line
is cut at ``MAX_LINE`` characters and says so. Nothing here masks: every line leaves the engine
through its masking filter, the same one the minimal engine uses.

**Usage is trace, not record.** The counts come from the CLI's own report and go into the run's
events as the engine's trace; the broker's record is the usage of record (ADR 0001 rule 7). This
CLI reports them per step under its own names (``CLI_USAGE_NAMES``) and counts an input token
either as input or as a cache read, never both, which is a fact about the CLI and not about the
engine. A count it did not report is ``None``, never a zero.
"""

import json
from typing import Any

from oaf_engines.coding.stream import (
    MAX_LINE,
    Init,
    Log,
    ModelTurn,
    Result,
    StreamItem,
    UsageNames,
    cut,
    token_counts,
)

__all__ = [
    "CLI_USAGE_NAMES",
    "MAX_LINE",
    "Init",
    "Log",
    "ModelTurn",
    "Result",
    "StreamItem",
    "StreamMapper",
    "usage_of",
]

#: How much of a tool call's input or a tool error goes into its log line.
_DETAIL = 300

#: What this CLI calls each token count in the lines it prints. ``input`` is the part of the prompt
#: that was not served from the provider's cache, which the CLI reports beside it as ``cache.read``.
CLI_USAGE_NAMES = UsageNames(
    input_tokens=("input",),
    output_tokens=("output",),
    cached_tokens=("cache", "read"),
)

#: The three fields of M07's ``Usage``, in the order the engine reports them.
_FIELDS = ("input_tokens", "output_tokens", "cached_tokens")


def usage_of(raw: Any) -> dict[str, Any] | None:
    """One step's token counts as M07's ``Usage`` fields, or ``None`` when it reported none."""
    return token_counts(raw, CLI_USAGE_NAMES)


def _detail(value: Any) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        text = str(value)
    return cut(text, _DETAIL)


def _error_text(error: Any) -> str:
    """What one error line says, as briefly as a log line can carry it."""
    if isinstance(error, dict):
        name = error.get("name")
        data = error.get("data")
        message = data.get("message") if isinstance(data, dict) else None
        if isinstance(name, str) and isinstance(message, str):
            return cut(f"{name}: {message}", _DETAIL)
        if isinstance(name, str):
            return cut(name, _DETAIL)
    return _detail(error)


def _error_name(error: Any) -> str:
    if isinstance(error, dict) and isinstance(error.get("name"), str):
        return str(error["name"])
    return "error"


class StreamMapper:
    """Turns the CLI's lines into items. One mapper per CLI process: it remembers the session it
    saw, whether it has reported the first line, and the counts so far."""

    def __init__(self) -> None:
        self._session: str | None = None
        self._started = False
        self._totals: dict[str, int | None] = dict.fromkeys(_FIELDS)
        self._counted = False

    def feed(self, raw: str) -> list[StreamItem]:
        text = raw.strip()
        if not text:
            return []
        try:
            line = json.loads(text)
        except ValueError:
            return [Log(cut(text))]
        if not isinstance(line, dict):
            return [Log(cut(text))]
        session = line.get("sessionID")
        if isinstance(session, str):
            self._session = session
        items: list[StreamItem] = []
        if not self._started:
            self._started = True
            # Unknown, not guessed: this CLI's stream says neither (module docstring).
            items.append(
                Init(session_id=self._session, model=None, api_key_source=None, tool_servers={})
            )
        kind = line.get("type")
        part = line.get("part")
        part = part if isinstance(part, dict) else {}
        if kind == "text":
            items += self._text(part)
        elif kind == "tool_use":
            items += self._tool(part)
        elif kind == "step_finish":
            items.append(ModelTurn(model=None, usage=self._add(part.get("tokens"))))
        elif kind == "error":
            items += self._error(line.get("error"))
        return items

    # --- one line of each kind -------------------------------------------------------------------

    def _text(self, part: dict[str, Any]) -> list[StreamItem]:
        answer = part.get("text")
        if not isinstance(answer, str) or not answer.strip():
            return []
        if part.get("synthetic") is True or part.get("ignored") is True:
            # The CLI's own text, not the model's: never the run's answer.
            return []
        return [Log(cut(answer)), self._result(ok=True, text=answer, subtype="success")]

    @staticmethod
    def _tool(part: dict[str, Any]) -> list[StreamItem]:
        name = part.get("tool")
        state = part.get("state")
        state = state if isinstance(state, dict) else {}
        if state.get("status") == "error":
            failure = state.get("error")
            detail = failure.get("message") if isinstance(failure, dict) else failure
            return [Log(f"tool error: {name} {_detail(detail)}")]
        return [Log(f"tool call: {name} {_detail(state.get('input'))}")]

    def _error(self, error: Any) -> list[StreamItem]:
        return [
            Log(f"error: {_error_text(error)}"),
            self._result(ok=False, text="", subtype=_error_name(error)),
        ]

    # --- what the engine is told ------------------------------------------------------------------

    def _result(self, *, ok: bool, text: str, subtype: str) -> Result:
        return Result(
            ok=ok,
            text=text,
            subtype=subtype,
            usage=self._usage(),
            session_id=self._session,
            closing=False,
        )

    def _add(self, raw: Any) -> dict[str, Any] | None:
        """Add one step's counts to the run's, and answer that step's own."""
        step = usage_of(raw)
        if step is None:
            return None
        self._counted = True
        for field in _FIELDS:
            value = step.get(field)
            if value is None:
                continue
            self._totals[field] = (self._totals[field] or 0) + value
        return step

    def _usage(self) -> dict[str, Any] | None:
        """The run's counts so far, or ``None`` while the CLI has reported none."""
        return dict(self._totals) if self._counted else None
