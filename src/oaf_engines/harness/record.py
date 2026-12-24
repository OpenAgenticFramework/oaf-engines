# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""What a resumed box rebuilds from the platform's record: the steps spent and the writes made.

**Unforgeable by model output.** A marker is not a log line. It travels in its own payload field,
``oaf_marker``, of a ``run.log.appended`` event; the human-readable ``line`` beside it is never read
back. Model and tool text reach the log only as ``line`` (the engine's ``_log``), and the engine's
event writer refuses any other payload that carries the field, so text that looks like a marker
— an answer saying ``oaf.effect.done {...}`` — settles nothing and counts nothing. The field is not
one of M09's *data* fields, so a summary-only run keeps it.

**Written down before the effect.** Anything a later box must know is recorded *before* the thing
it is about happens, so a box that dies mid-way leaves a record that over-counts rather than one
that forgets:

* before every model call the engine sends **``run.llm_call.started``** (M07 section 2, amended
  2026-11-18 by oaf-kernel#176) and only then sends the request. A call in flight when the box died
  has its event and counts, completed or not. The event is always allowed and required of a
  resumable engine, its payload is a closed schema of the frozen definition's identifiers that M9
  checks, and it is not one of M09's *data* fields, so a summary-only run keeps it. Model text
  cannot make one: it is a run event type of its own, never a log line.
  **Transition:** boxes built before this wrote a **step marker** ``oaf.step {"n": <step>}`` in
  ``oaf_marker`` instead. A box writes one or the other for each call, never both, so the steps
  spent are the started events plus the old step markers, and a run whose earlier box was an older
  image is counted exactly. Writing ``oaf.step`` has stopped; reading it stays until no run that
  could still resume has one.
* after M09 answered ``beginOperation`` for a new write/act item, and **before** the tool is run,
  the engine writes a **write marker** ``oaf.write {"item", "key", "tool_id", "schema_version",
  "args_digest"}``. The ledger entry itself holds no args digest (M09 ``LedgerEntry``), so this is
  the record of *which* call an item is. A box that died between the answer and the marker never
  ran the tool, so nothing is lost.

* engine A's platform toolset writes outside M09's ledger (M07 *Depends on*: ``createPendingAction``
  for "ask the human" and M18 ``createFile`` + ``uploadFileContent`` for "save an artifact"), so
  each of those calls has its own pair: an **effect marker** ``oaf.effect {"item", "tool_id",
  "schema_version", "args_digest"}`` before the call is sent, and an **effect done marker**
  ``oaf.effect.done {"item", "ref"}`` once its outcome is known (``ref`` is the pending action or
  file it made, ``null`` when the platform refused it, so nothing was made). An effect of two
  calls (create, then upload) writes an **effect made marker** ``oaf.effect.made {"item", "ref"}``
  after its first call made something. An effect marker with no done marker is an effect whose
  outcome nobody knows, and it is never sent again.

* before a write/act call runs, and before a resumed box runs a call M9 stored for an approval
  (``MinimalEngine._finish_unanswered_calls``), the engine writes a **stored call marker**
  ``oaf.stored_call {"key", "tool_id", "schema_version", "input"}``: which row it is about to run,
  and the call as M9 served it. A box that runs it can be stopped before its turn reaches memory --
  the call itself may put the run back to ``waiting`` (an assistant tool that asks the person
  something), and a waiting run has its box stopped -- so the result would otherwise exist only in
  M9's ledger. The next box reads the marker, finds the row settled, and shows the model the result
  from the ledger, never running the call again (OpenAgenticFramework#76).

On resume ``recover_run`` reads the run's own stream (``listRunEvents``) for every marker, then
reads each marked item's entry from M09's ledger (``getOperation``) for its state. If either read
cannot be done, the box stops: "could not read" is never "nothing happened".
"""

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from oaf_box.agent.client import BoxClient
from oaf_box.agent.errors import BoxStop, Refused, Unreachable
from oaf_kernel.contracts.m07_engines import EngineRunSpec
from oaf_kernel.errors import ApiError

from oaf_engines.harness.ledger import LEDGER_UNREACHABLE, _as_api_error, _client_for

__all__ = [
    "CHILD_MARKER",
    "EFFECT_DONE_MARKER",
    "EFFECT_MADE_MARKER",
    "EFFECT_MARKER",
    "LLM_CALL_STARTED",
    "RECORD_UNREADABLE",
    "STEP_MARKER",
    "STORED_CALL_MARKER",
    "UNSETTLED_STATES",
    "WRITE_MARKER",
    "Content",
    "PriorChild",
    "PriorEffect",
    "PriorRead",
    "PriorStoredCall",
    "PriorWrite",
    "RunRecord",
    "MARKER_FIELD",
    "Marker",
    "effect_done_marker",
    "effect_made_marker",
    "effect_marker",
    "marker_payload",
    "read_answers",
    "read_child_calls",
    "read_effects",
    "read_inputs_done",
    "read_markers",
    "read_reads",
    "read_stored_calls",
    "recover_run",
    "step_marker",
    "stored_call_marker",
    "write_marker",
]

#: The run event a box sends before each model call: what the steps spent are counted from.
LLM_CALL_STARTED = "run.llm_call.started"
#: The step marker boxes wrote before ``run.llm_call.started`` existed: read, never written.
STEP_MARKER = "oaf.step"
WRITE_MARKER = "oaf.write"
EFFECT_MARKER = "oaf.effect"
EFFECT_DONE_MARKER = "oaf.effect.done"
EFFECT_MADE_MARKER = "oaf.effect.made"
#: An agent used as a tool, written before its child run is started: the call's index (which makes
#: the child's idempotency key) and what was asked, so a resumed box never reuses an index for a
#: different child and reaches the same child for the same call.
CHILD_MARKER = "oaf.child"
#: A call M9 stored for an approval, written before a resumed box runs it: the row's key and the
#: call as served, so a later box can show the model the result even when the box that ran it was
#: stopped before that turn was remembered.
STORED_CALL_MARKER = "oaf.stored_call"

#: Raised when the stream holds a marker that cannot be read: something other than the engine's
#: writer put it there, so nothing about the run can be counted from it.
RECORD_UNREADABLE = "run.record_unreadable"

#: Ledger states whose effect may or may not have happened: an intent recorded and never completed,
#: and an outcome nobody knows. An identical write in a later box must reuse their item.
UNSETTLED_STATES = frozenset({"intended", "outcome_unknown"})

#: A write/act call's content: tool id, schema version, args digest.
Content = tuple[str, int, str]

#: The ``run.log.appended`` payload field a marker travels in. Only the engine's marker writer sets
#: it (``MinimalEngine._mark``); the engine's ``_send`` refuses any other payload carrying it, and
#: model or tool text only ever reaches the log as ``line``. It is not one of M09's *data* fields,
#: so a summary-only run, which drops ``line``, still stores it.
MARKER_FIELD = "oaf_marker"

#: One marker: ``kind`` (one of the four below) and its fields.
Marker = dict[str, Any]


@dataclass(frozen=True)
class PriorWrite:
    """One write/act item an earlier box began, and its state in M09's ledger now."""

    item: int
    key: str
    content: Content
    state: str
    #: The input whose turn proposed it (``read_write_inputs``); ``0`` before any was accepted.
    input: int = 0


@dataclass(frozen=True)
class PriorStoredCall:
    """A call M9 stored for an approval that an earlier box of this run began to run: the ledger
    row's key, the tool, and the input as M9 served it."""

    key: str
    tool_id: str
    schema_version: int
    input: Mapping[str, Any]
    #: The input was too large for one event, so ``input`` is a shortened copy: shown, never run.
    cut: bool = False
    #: The run input whose turn made it: the newest accepted before its marker, ``0`` for none.
    asked_in: int = 0
    #: Where its first marker stands in the run's stream, to show calls in the order they were made.
    #: Not part of which call it is.
    at: int = field(default=0, compare=False)


@dataclass(frozen=True)
class PriorRead:
    """A call an earlier box made outside M9's ledger, whole, from its ``run.tool_call.completed``
    (oaf-engines#24). The ledger holds no result of a read, so the event is the only record."""

    tool_id: str
    schema_version: int
    input: Mapping[str, Any]
    output: Mapping[str, Any]
    error: Mapping[str, Any] | None
    untrusted: bool
    #: The record holds only part of the result: it counts as read and is never shown.
    cut: bool = False
    asked_in: int = 0
    at: int = 0


@dataclass(frozen=True)
class PriorChild:
    """An agent an earlier box asked: the index its key is made of, and what was asked.

    ``input`` is ``None`` when it was not recorded (a run that keeps no data, or a box from before
    it was). One whose digest is not ``content``'s is a shortened or masked copy: it is shown and
    never sent."""

    index: int
    content: Content
    input: Mapping[str, Any] | None
    asked_in: int = 0
    at: int = 0


@dataclass(frozen=True)
class PriorEffect:
    """One toolset effect an earlier box sent (engine A): its content, whether its outcome is
    known, and what it made (``None`` when it made nothing, or while nobody knows)."""

    item: int
    content: Content
    settled: bool
    ref: str | None


@dataclass(frozen=True)
class RunRecord:
    """What a resumed engine starts from."""

    steps: int = 0
    writes: tuple[PriorWrite, ...] = ()
    effects: tuple[PriorEffect, ...] = ()
    #: Child calls earlier boxes began: (index, (agent id, version, input digest)), by index.
    children: tuple[tuple[int, Content], ...] = ()
    #: A long-lived run's inputs that earlier boxes **answered**: every ``seq`` up to this one.
    #: A resumed box takes none of them again (``read_inputs_done``).
    inputs_done: int = 0
    #: The stored calls earlier boxes began to run, in the order they began (``read_stored_calls``).
    stored_calls: tuple[PriorStoredCall, ...] = ()
    #: oaf-runner#94: a long-lived run's current input (``0``: none yet) and the steps spent on it
    #: since the acceptance that started it (``read_input_steps``). ``max_steps`` is per input.
    current_input: int = 0
    input_steps: int = 0
    #: What earlier boxes answered to each finished input, by ``seq`` (``read_answers``): a run with
    #: no memory binding rebuilds the turns it skips from it (oaf-engines#28).
    answers: Mapping[int, str] = field(default_factory=dict)
    #: The reads earlier boxes finished, in order (``read_reads``).
    reads: tuple[PriorRead, ...] = ()
    #: The child calls of ``children`` with what was asked, in order (``read_child_calls``).
    child_calls: tuple[PriorChild, ...] = ()


def child_marker(index: int, content: Content, given: Mapping[str, Any] | None = None) -> Marker:
    agent, version, digest = content
    return {
        "kind": CHILD_MARKER,
        "index": index,
        "agent": agent,
        "version": version,
        "args_digest": digest,
        **({"input": dict(given)} if given is not None else {}),
    }


#: The event a long-lived run's box sends before it works on an input (M07 rule 2).
INPUT_ACCEPTED = "run.input.accepted"
#: M9's event for an input it queued for the run, in the transaction that queues it.
INPUT_RECEIVED = "run.input.received"
#: What a long-lived run's box sends when it has answered an input (M07 rule 2).
OUTPUT_PRODUCED = "run.output.produced"


def _seq_of(event: Mapping[str, Any]) -> int | None:
    payload = event.get("payload")
    seq = payload.get("seq") if isinstance(payload, Mapping) else None
    return seq if type(seq) is int and seq >= 1 else None


def read_input_steps(events: Iterable[Mapping[str, Any]]) -> tuple[int, int]:
    """A long-lived run's current input and the steps spent on it (M07 rule 2, M09 section 2 *A
    long-lived run's current input*; oaf-runner#94).

    An input **starts** at the first ``run.input.accepted`` of a ``seq`` after M9's own
    ``run.input.received`` for it, when that ``seq`` is greater than the current one's; an
    acceptance before the input was queued, a repeated one and a smaller one start nothing. The
    steps are the ``run.llm_call.started`` events after that start. ``(0, 0)`` before the first
    input: the caller then counts the run's steps, as a one-shot run does.
    """
    received: set[int] = set()
    started: set[int] = set()
    current, steps = 0, 0
    for event in events:
        kind = event.get("type")
        if kind == INPUT_RECEIVED:
            seq = _seq_of(event)
            if seq is not None:
                received.add(seq)
        elif kind == INPUT_ACCEPTED:
            seq = _seq_of(event)
            if seq is not None and seq in received and seq not in started:
                started.add(seq)
                if seq > current:
                    current, steps = seq, 0
        elif kind == LLM_CALL_STARTED and current:
            steps += 1
    return current, steps


def _output_of(event: Mapping[str, Any]) -> Mapping[str, Any]:
    payload = event.get("payload")
    return payload if isinstance(payload, Mapping) else {}


def read_answers(events: Iterable[Mapping[str, Any]]) -> dict[int, str]:
    """The answer of each input earlier boxes of a long-lived run **finished**, by ``seq``: the
    first ``run.output.produced`` after its acceptance (M07 rule 2, oaf-orchestrator#152). ``""``
    when the output carried no answer text. A ``seq`` that is not a positive int is unreadable."""
    current = 0
    answers: dict[int, str] = {}
    for event in events:
        kind = event.get("type")
        if kind == INPUT_ACCEPTED:
            seq = _output_of(event).get("seq")
            if type(seq) is not int or seq < 1:
                raise ApiError(RECORD_UNREADABLE, status=409)
            current = seq
        elif kind == OUTPUT_PRODUCED and current:
            said = _output_of(event).get("answer")
            answers.setdefault(current, said if isinstance(said, str) else "")
    return answers


def read_inputs_done(events: Iterable[Mapping[str, Any]]) -> int:
    """The highest input ``seq`` earlier boxes of a long-lived run **finished**, from its events.

    **Why a resumed box needs it.** ``listRunInputs`` answers the inputs after ``after_seq``, and
    a fresh box's source starts at 0, so every resume handed the box the whole conversation again
    and the engine answered each input a second time. Measured on OpenAgenticFramework#76: one
    assistant build resumed 41 times (once per approval), re-answered inputs 1 to 4 on every box,
    never reached input 5 of 59 the person had sent, and ran out of ``max_steps`` (200) at the
    same place it started.

    An engine takes inputs one at a time, in ``seq`` order (rule 2), so accepting an input means
    the one before it was answered. The **last** accepted input is answered only if its own
    ``run.output.produced`` followed. A pause proves nothing (oaf-engines#28): ``run.run.paused``
    is M9's event and can be written while an accepted input is still unanswered, and counting it
    lost that input. So the answer is the last accepted ``seq``, or the one before it.
    """
    events = list(events)
    answers = read_answers(events)
    last = max((_seq_of(e) or 0 for e in events if e.get("type") == INPUT_ACCEPTED), default=0)
    return last if last in answers else max(last - 1, 0)


def read_children(events: Iterable[Mapping[str, Any]]) -> list[tuple[int, Content]]:
    """The child calls earlier boxes began, by index, from a run's events."""
    found: dict[int, tuple[int, Content]] = {}
    for body in _markers(events):
        if body["kind"] != CHILD_MARKER:
            continue
        try:
            index = int(body["index"])
            content = (str(body["agent"]), int(body["version"]), str(body["args_digest"]))
        except (ValueError, KeyError, TypeError):
            raise ApiError(RECORD_UNREADABLE, status=409) from None
        found.setdefault(index, (index, content))
    return [found[i] for i in sorted(found)]


def read_child_calls(events: Iterable[Mapping[str, Any]]) -> list[PriorChild]:
    """The child calls earlier boxes began, once per index, in the order they began."""
    found: dict[int, PriorChild] = {}
    current = 0
    for at, event in enumerate(events):
        if event.get("type") == INPUT_ACCEPTED:
            current = max(current, _seq_of(event) or 0)
            continue
        for body in _markers([event]):
            if body["kind"] != CHILD_MARKER:
                continue
            [(index, content)] = read_children([event])
            given = body.get("input")
            if given is not None and not isinstance(given, Mapping):
                raise ApiError(RECORD_UNREADABLE, status=409)
            call = PriorChild(
                index,
                content,
                dict(given) if given is not None else None,
                asked_in=current,
                at=at,
            )
            found.setdefault(index, call)
    return list(found.values())


#: How ``harness.bounded`` ends a string it cut, and what it puts in place of a whole field.
_CUT_TEXT = re.compile(
    r"\n\[truncated: \d+ of \d+ bytes shown in this record\]\Z"
    r"|\Arecord over the event limit: \d+ bytes, not stored\Z"
)


def _was_cut(value: Any) -> bool:
    if isinstance(value, str):
        return _CUT_TEXT.search(value) is not None
    if isinstance(value, Mapping):
        return any(_was_cut(item) for item in value.values())
    return isinstance(value, list) and any(_was_cut(item) for item in value)


def read_reads(events: Iterable[Mapping[str, Any]]) -> list[PriorRead]:
    """The calls the run's boxes finished outside M9's ledger, in order, from their
    ``run.tool_call.completed`` events. A write names its ``ledger_key`` and is not one.

    **Only a whole result is shown.** An event is cut to fit M9's limit, and one whose result was
    cut is marked ``cut``: part of a page is never shown as the page. A shortened input says so in
    its own text. A run that keeps no data stores neither, and has none here."""
    found: list[PriorRead] = []
    current = 0
    for at, event in enumerate(events):
        if event.get("type") == INPUT_ACCEPTED:
            current = max(current, _seq_of(event) or 0)
        if event.get("type") != "run.tool_call.completed":
            continue
        body = _output_of(event)
        tool_id, version, given = body.get("tool_id"), body.get("schema_version"), body.get("input")
        output, error = body.get("output"), body.get("error")
        if (
            body.get("ledger_key")
            or not isinstance(tool_id, str)
            or type(version) is not int
            or not isinstance(given, Mapping)
            or (output is None and not isinstance(error, Mapping))
        ):
            continue
        found.append(
            PriorRead(
                tool_id,
                version,
                dict(given),
                dict(output) if isinstance(output, Mapping) else {},
                dict(error) if isinstance(error, Mapping) else None,
                untrusted=body.get("untrusted") is not False,  # unknown is never read as clean
                cut=_was_cut([output, error]),
                asked_in=current,
                at=at,
            )
        )
    return found


def read_stored_calls(events: Iterable[Mapping[str, Any]]) -> list[PriorStoredCall]:
    """The stored calls the run's boxes began to run, once per key, in the order they began.

    A key marked twice (a box stopped before the call, and the next box ran it) is one call: the
    first marker's arguments are kept, and M9 served the same call both times or the digest check
    refused it. It belongs to the last marker's run input, the one that settled it. A marker that
    cannot be read is the record unreadable, never a call skipped."""
    found: dict[str, PriorStoredCall] = {}
    current = 0
    marked: list[tuple[int, int, Mapping[str, Any]]] = []
    for at, event in enumerate(events):
        if event.get("type") == INPUT_ACCEPTED:
            current = max(current, _seq_of(event) or 0)
        else:
            marked.extend((at, current, body) for body in _markers([event]))
    for at, asked_in, body in marked:
        if body["kind"] != STORED_CALL_MARKER:
            continue
        try:
            key = body["key"]
            given = body["input"]
            schema_version = body["schema_version"]
            if not isinstance(key, str) or not key or not isinstance(given, Mapping):
                raise TypeError("stored call")
            if type(schema_version) is not int:
                raise TypeError("schema_version")
            call = PriorStoredCall(
                key,
                str(body["tool_id"]),
                schema_version,
                dict(given),
                cut=body.get("cut") is True,
                asked_in=asked_in,
                at=at,
            )
        except (KeyError, TypeError):
            raise ApiError(RECORD_UNREADABLE, status=409) from None
        first = found.get(key)
        found[key] = call if first is None else replace(first, asked_in=asked_in)
    return list(found.values())


def stored_call_marker(
    key: str, tool_id: str, schema_version: int, given: Mapping[str, Any], cut: bool = False
) -> Marker:
    return {
        "kind": STORED_CALL_MARKER,
        "key": key,
        "tool_id": tool_id,
        "schema_version": schema_version,
        "input": dict(given),
        **({"cut": True} if cut else {}),
    }


def step_marker(n: int) -> Marker:
    return {"kind": STEP_MARKER, "n": n}


def write_marker(item: int, key: str, content: Content) -> Marker:
    tool_id, schema_version, digest = content
    return {
        "kind": WRITE_MARKER,
        "item": item,
        "key": key,
        "tool_id": tool_id,
        "schema_version": schema_version,
        "args_digest": digest,
    }


def effect_marker(item: int, content: Content) -> Marker:
    tool_id, schema_version, digest = content
    return {
        "kind": EFFECT_MARKER,
        "item": item,
        "tool_id": tool_id,
        "schema_version": schema_version,
        "args_digest": digest,
    }


def effect_done_marker(item: int, ref: str | None) -> Marker:
    return {"kind": EFFECT_DONE_MARKER, "item": item, "ref": ref}


def effect_made_marker(item: int, ref: str) -> Marker:
    """An effect of two calls whose first call made ``ref``: from here on it is never "nothing
    made", and with no done marker after it, it is unsettled with that ref."""
    return {"kind": EFFECT_MADE_MARKER, "item": item, "ref": ref}


def marker_payload(marker: Marker) -> dict[str, Any]:
    """The ``run.log.appended`` payload that carries ``marker``: the marker in ``MARKER_FIELD``,
    which is what a later box reads, and a ``line`` for a person, which nothing reads back."""
    body = {k: v for k, v in marker.items() if k != "kind"}
    return {
        "line": f"{marker['kind']} {json.dumps(body, sort_keys=True)}",
        MARKER_FIELD: dict(marker),
    }


def _markers(events: Iterable[Mapping[str, Any]]) -> Iterable[Mapping[str, Any]]:
    """Every marker the engine wrote, in order: the ``MARKER_FIELD`` object of a
    ``run.log.appended`` payload, and nothing else. A log **line** is never read, whatever it
    says: model and tool text reach the log as lines, and a line that looks like a marker is text.
    A marker field that is not an object cannot have come from the engine's writer, so the record
    is unreadable rather than silently short."""
    for event in events:
        if event.get("type") != "run.log.appended":
            continue
        payload = event.get("payload")
        if not isinstance(payload, Mapping) or MARKER_FIELD not in payload:
            continue
        marker = payload[MARKER_FIELD]
        if not isinstance(marker, Mapping) or not isinstance(marker.get("kind"), str):
            raise ApiError(RECORD_UNREADABLE, status=409)
        yield marker


def read_effects(events: Iterable[Mapping[str, Any]]) -> list[PriorEffect]:
    """The toolset effects the run's boxes sent, in item order, each with its ``ref`` if a done
    marker followed it."""
    marked: dict[int, Content] = {}
    done: dict[int, str | None] = {}
    made: dict[int, str] = {}
    for body in _markers(events):
        kind = body["kind"]
        if kind not in (EFFECT_MARKER, EFFECT_DONE_MARKER, EFFECT_MADE_MARKER):
            continue
        try:
            item = int(body["item"])
            if kind == EFFECT_MARKER:
                content = (
                    str(body["tool_id"]),
                    int(body["schema_version"]),
                    str(body["args_digest"]),
                )
                marked.setdefault(item, content)
            elif kind == EFFECT_MADE_MARKER:
                made.setdefault(item, str(body["ref"]))
            else:
                ref = body["ref"]
                if ref is not None and not isinstance(ref, str):
                    raise TypeError("ref")
                done.setdefault(item, ref)
        except (ValueError, KeyError, TypeError):
            raise ApiError(RECORD_UNREADABLE, status=409) from None
    return [
        PriorEffect(item, marked[item], item in done, done.get(item, made.get(item)))
        for item in sorted(marked)
    ]


def read_markers(
    events: Iterable[Mapping[str, Any]],
) -> tuple[int, list[tuple[int, str, Content]]]:
    """The steps spent, and the write markers in order, from a run's events.

    A step is one ``run.llm_call.started`` event, or one old ``oaf.step`` marker (module docstring:
    a box wrote one or the other per call). Only the event's **type** is counted: its payload is
    M9's to check, and a log line saying the same words is text."""
    events = list(events)
    steps = sum(1 for event in events if event.get("type") == LLM_CALL_STARTED)
    writes: dict[int, tuple[int, str, Content]] = {}
    for body in _markers(events):
        kind = body["kind"]
        if kind == STEP_MARKER:
            steps += 1
        elif kind == WRITE_MARKER:
            try:
                item = int(body["item"])
                content = (
                    str(body["tool_id"]),
                    int(body["schema_version"]),
                    str(body["args_digest"]),
                )
                writes.setdefault(item, (item, str(body["key"]), content))
            except (ValueError, KeyError, TypeError):
                raise ApiError(RECORD_UNREADABLE, status=409) from None
    return steps, [writes[item] for item in sorted(writes)]


def read_write_inputs(events: Iterable[Mapping[str, Any]]) -> dict[int, int]:
    """Each marked write's input: the newest ``run.input.accepted`` ``seq`` before its last marker.
    Tells one request proposed twice from the same request made again later. The last, because a
    write left unsettled is marked again by the later input that proposes it again."""
    current = 0
    found: dict[int, int] = {}
    for event in events:
        if event.get("type") == INPUT_ACCEPTED:
            payload = event.get("payload")
            seq = payload.get("seq") if isinstance(payload, Mapping) else None
            if isinstance(seq, int):
                current = max(current, seq)
            continue
        for body in _markers([event]):
            if body["kind"] == WRITE_MARKER and isinstance(body.get("item"), int):
                found[body["item"]] = current
    return found


async def recover_run(spec: EngineRunSpec, client: BoxClient | None = None) -> RunRecord:
    """The default record reader: the run's stream for the markers, M09's ledger for each marked
    write's state. A write whose entry M09 does not hold (``run_operation.not_found``) never got
    past its intent and is left out."""
    client = client or _client_for(spec)
    try:
        events = await client.read_own_events()
        steps, marked = read_markers(events)
        effects = read_effects(events)
        children = read_children(events)
        stored_calls = read_stored_calls(events)
        current, input_steps = read_input_steps(events)
        proposed_in = read_write_inputs(events)
        writes: list[PriorWrite] = []
        for item, key, content in marked:
            try:
                entry = await client.get_operation(key)
            except Refused as refused:
                if refused.code == "run_operation.not_found":
                    continue
                raise
            state = entry.get("state")
            if not isinstance(state, str):
                raise ApiError(RECORD_UNREADABLE, status=409)
            writes.append(PriorWrite(item, key, content, state, proposed_in.get(item, 0)))
    except BoxStop as stop:
        raise _as_api_error(stop) from None
    except Unreachable:
        raise ApiError(LEDGER_UNREACHABLE, status=503) from None
    return RunRecord(
        steps=steps,
        writes=tuple(writes),
        effects=tuple(effects),
        children=tuple(children),
        inputs_done=read_inputs_done(events),
        stored_calls=tuple(stored_calls),
        current_input=current,
        input_steps=input_steps,
        answers=read_answers(events),
        reads=tuple(read_reads(events)),
        child_calls=tuple(read_child_calls(events)),
    )
