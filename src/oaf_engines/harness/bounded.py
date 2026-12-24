# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A tool-call event's payload, bounded to fit M09's event limit (OpenAgenticFramework#758).

M09 refuses an event whose payload is over **65,536 bytes**, measured as ``json.dumps(payload)``
with its defaults (``run.event_too_large``, 413; M09 section 4). Those defaults escape every
non-ASCII character, so one ``é`` costs six bytes and a page of accented text costs far more than
its length. A refused event ends the box: the sink raises, and an engine must not go on reporting
events it could not store.

``run.tool_call.started`` and ``.completed`` carry the call's ``input`` and ``output`` whole, and a
tool's result is the tool's to size, not M09's: ``web.fetch`` returns up to 200,000 characters of
page text and ``http.get`` up to 1 MiB of body. So a fetch of an ordinary large page made the
**record** of the call too large, and the run failed ``box_exited`` although the call itself had
succeeded (OpenAgenticFramework#758).

**Only the record is bounded.** The model is handed the tool's own result. A resumed box reads a
write's result from M09's ledger, and a read's from these events only when nothing was cut
(``harness.record.read_reads``), so nothing a model or a later box acts on changes. The record
says plainly where it was cut: each cut string ends with
``[truncated: N of M bytes shown in this record]``. The longest strings are cut first, so the call's
ids, its ``untrusted`` verdict and every short field stay exact. If cutting strings cannot bring the
payload under the limit (very many short values), ``output``, then ``input``, then every other
field that does not identify the call is replaced by one string saying so; the result is always
under the limit.

No field is added: ``run.tool_call.*`` payloads are open *data* in M09, and the marker inside the
strings is all a reader of the run view needs.
"""

import json
from typing import Any

__all__ = ["BOUNDED_EVENTS", "EVENT_LIMIT_BYTES", "RECORD_BUDGET_BYTES", "bound", "event_bytes"]

#: M09's limit on one event payload (``run.event_too_large``).
EVENT_LIMIT_BYTES = 65_536
#: What a bounded payload is cut to: under the limit by a margin, so a reader that measures with
#: other separators or a key M9 adds itself (``run_id``) cannot push it over.
RECORD_BUDGET_BYTES = 60_000
#: The events whose payload carries a tool's input or output.
BOUNDED_EVENTS: frozenset[str] = frozenset({"run.tool_call.started", "run.tool_call.completed"})
#: Strings this short are never cut: ids, codes, a tool's short fields.
_SHORTEST_CUT = 256
_MARKER = "\n[truncated: {kept} of {total} bytes shown in this record]"
_REPLACED = "record over the event limit: {total} bytes, not stored"
#: The fields that say which call a record is (M09 section 4): never replaced while short.
_IDENTIFYING = frozenset({"tool_id", "schema_version", "untrusted", "ledger_key", "step_id"})


def event_bytes(payload: Any) -> int:
    """The payload's size as M09 measures it: ``json.dumps`` with its defaults, UTF-8."""
    return len(json.dumps(payload).encode())


def bound(payload: dict[str, Any], budget: int = RECORD_BUDGET_BYTES) -> dict[str, Any]:
    """``payload`` itself when it fits ``budget``, else a copy cut to fit (module docstring).

    One pass, longest string first: each string's encoded cost is measured once and the running
    size is updated by the difference, so the work is linear in the payload rather than one full
    serialisation per cut string. Whether a string was cut is known from this pass, never read
    from its text, so a page that ends with something shaped like the marker is cut like any other.
    """
    size = event_bytes(payload)
    if size <= budget:
        return payload
    cut: Any = json.loads(json.dumps(payload))
    for cost, holder, key in sorted(_long_strings(cut), key=lambda found: -found[0]):
        if size <= budget:
            break
        value = _shortened(holder[key], cost - (size - budget))
        size -= cost - len(json.dumps(value))
        holder[key] = value
    size = event_bytes(cut)
    # Still over: whole fields go, ``output`` and ``input`` first, then every other field that
    # does not identify the call. An identifying field stays only while it is a short scalar, so
    # what is left is a handful of small values and always fits.
    others = [k for k in cut if k not in ("output", "input")]
    for field in ("output", "input", *others):
        if size <= budget:
            break
        if field in cut and not _identifying(field, cut[field]):
            cut[field] = _REPLACED.format(total=event_bytes(payload[field]))
            size = event_bytes(cut)
    if size > budget:  # pragma: no cover - the replacement above leaves only short scalars
        raise AssertionError(f"a bounded record is {size} bytes, over {budget}")
    return cut  # type: ignore[no-any-return]


def _identifying(field: str, value: Any) -> bool:
    """A field that says which call this was, kept whole: only while it is a short scalar."""
    if field not in _IDENTIFYING:
        return False
    if isinstance(value, str):
        return len(json.dumps(value)) <= _SHORTEST_CUT
    return value is None or isinstance(value, (bool, int, float))


def _long_strings(value: Any) -> list[tuple[int, Any, Any]]:
    """``(encoded cost, container, key)`` of every string in ``value`` over ``_SHORTEST_CUT``."""
    found: list[tuple[int, Any, Any]] = []
    stack = [value]
    while stack:
        node = stack.pop()
        items = node.items() if isinstance(node, dict) else enumerate(node)
        for key, item in items:
            if isinstance(item, str):
                cost = len(json.dumps(item))
                if cost > _SHORTEST_CUT:
                    found.append((cost, node, key))
            elif isinstance(item, (dict, list)):
                stack.append(item)
    return found


def _shortened(text: str, target: int) -> str:
    """``text`` cut so that it, with its marker, costs at most ``target`` encoded bytes."""
    total = _utf8_bytes(text)
    # Encoded, ``kept + marker`` costs (kept's cost - 2) + (marker's cost - 2) + 2 quotes.
    room = target - len(json.dumps(_MARKER.format(kept=total, total=total)))
    low, high = 0, len(text)
    while low < high:
        mid = (low + high + 1) // 2
        if len(json.dumps(text[:mid])) - 2 <= room:
            low = mid
        else:
            high = mid - 1
    kept = text[:low]
    return kept + _MARKER.format(kept=_utf8_bytes(kept), total=total)


def _utf8_bytes(text: str) -> int:
    """``text``'s UTF-8 length, never raising: an unpaired surrogate, which ``json.dumps`` writes
    as ``\\udXXX`` and M09 accepts, counts as the three bytes ``surrogatepass`` gives it."""
    return len(text.encode("utf-8", "surrogatepass"))
