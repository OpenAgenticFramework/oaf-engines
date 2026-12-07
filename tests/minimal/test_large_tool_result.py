# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A large tool result never ends the box (OpenAgenticFramework#758).

An agent's ``web.fetch`` of a ~1.45 MB page made ``run.tool_call.completed`` larger than M09's
65,536-byte event limit; M09 refused it (``run.event_too_large``, 413), the sink raised, and the run
failed ``box_exited``. The sink here refuses exactly as M09 does, measured exactly as M09 measures
(``json.dumps(payload)`` with its defaults, so every non-ASCII character costs six bytes), and the
page goes through oaf-box's own ``web.fetch``, so the result is the size the real tool returns.

Every id here is planted, and the page is generated.
"""

import json
from typing import Any

import pytest
from oaf_box.builtin import web
from oaf_box.builtin._route import Response
from oaf_kernel.contracts.m07_engines import EngineEvent
from oaf_kernel.errors import ApiError
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.providers.fake import FakeLLMProvider

from oaf_engines.harness import bounded
from oaf_engines.minimal import engine as minimal
from tests.minimal.conftest import NoInputs, RecordingSink, answer
from tests.minimal.planted import calls, descriptor, engine, spec_for

#: M09's own limit and measure (oaf-orchestrator ``append_events``).
M9_LIMIT = 65_536
URL = "https://en.wikipedia.test/wiki/Ivy_League"
WEB_FETCH = descriptor("web.fetch")
SAVE = descriptor("files.save_text")


def m9_bytes(payload: Any) -> int:
    return len(json.dumps(payload).encode())


class M9Sink(RecordingSink):
    """M07's ``EventSink`` refusing what M09 refuses: a payload over 65,536 bytes."""

    async def emit(self, event: EngineEvent) -> None:
        if m9_bytes(event.payload) > M9_LIMIT:
            self.attempts += 1
            raise ApiError("run.event_too_large", status=413, details={"limit": M9_LIMIT})
        await super().emit(event)


def two_mb_page() -> bytes:
    """About 2 MB of HTML whose text is accented, as a Wikipedia page's often is."""
    row = "<tr><td>Université {n}</td><td>Fundación {n}</td><td>São Paulo – Zürich</td></tr>\n"
    rows = "".join(row.format(n=n) for n in range(22_000))
    html = f"<html><head><title>Ivy League</title></head><body><table>{rows}</table></body></html>"
    raw = html.encode()
    assert 1_900_000 < len(raw) <= web.MAX_PAGE_BYTES
    return raw


@pytest.fixture
def fetched(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """oaf-box's ``web.fetch`` output for the 2 MB page, as the real tool builds it."""
    page = two_mb_page()

    def get_following(url: str, **_: Any) -> Response:
        return Response(status=200, headers={"content-type": "text/html; charset=utf-8"}, body=page)

    monkeypatch.setattr(web, "get_following", get_following)
    output = web.fetch({"url": URL})
    # The premise: the tool's own result is far over the limit once recorded.
    assert m9_bytes({"output": output}) > 3 * M9_LIMIT
    return output


async def _run(output: dict[str, Any], **tool_input: Any) -> tuple[Any, M9Sink, FakeLLMProvider]:
    runner = FakeToolRunner([])
    runner.add_tool(WEB_FETCH)
    runner.script_result("web.fetch", output=output)
    provider = FakeLLMProvider([calls("web.fetch", {"url": URL, **tool_input}), answer("the CSV")])
    built, _, _ = engine([provider], runner, [WEB_FETCH])
    spec = spec_for([WEB_FETCH])
    sink = M9Sink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))
    return outcome, sink, provider


def _tool_result_sent_to_model(provider: FakeLLMProvider) -> str:
    second = provider.requests[-1].chat
    assert second is not None
    parts = [p for m in second.messages for p in m.parts if hasattr(p, "tool_call_id")]
    assert len(parts) == 1
    return str(parts[0].content)


async def test_a_2mb_page_fetch_finishes_the_run_and_its_record_fits(fetched):
    outcome, sink, provider = await _run(fetched)

    assert outcome.outcome == "finished", outcome
    completed = sink.payload_of("run.tool_call.completed")
    assert m9_bytes(completed) <= M9_LIMIT
    # The call is still the call: its id, its verdict and its short fields are exact.
    assert completed["tool_id"] == "web.fetch"
    assert completed["input"] == {"url": URL}
    out = completed["output"]
    assert (out["url"], out["status"], out["title"]) == (URL, 200, "Ivy League")
    # And the record says plainly where it was cut, with the numbers.
    total = len(fetched["text"].encode())
    assert out["text"].endswith(f" of {total} bytes shown in this record]")
    kept = out["text"].rsplit("\n[truncated: ", 1)[0]
    assert fetched["text"].startswith(kept) and len(kept) > 10_000
    # The model got the tool's own result, not the record's cut.
    seen = json.loads(_tool_result_sent_to_model(provider))
    assert seen["text"] == fetched["text"]
    # And it is told plainly that it got part of the page (oaf-box#123, oaf/builtin 0.1.3).
    assert seen["truncated"] is True
    assert seen["text"].endswith("characters of the page's text; the rest was not returned]")


async def test_the_m9_sink_refuses_the_unbounded_record(fetched):
    """Negative control of the instrument: the sink above is what M09 does to this result."""
    spec = spec_for([WEB_FETCH])
    sink = M9Sink(spec)
    unbounded = {"tool_id": "web.fetch", "input": {"url": URL}, "output": fetched}
    with pytest.raises(ApiError) as refused:
        await sink.emit(EngineEvent(type="run.tool_call.completed", payload=unbounded))
    assert (refused.value.code, refused.value.status) == ("run.event_too_large", 413)


async def test_without_the_bound_the_same_run_fails_on_the_record(fetched, monkeypatch):
    """The first test passes because of the bound: switched off, the run ends on the 413."""
    monkeypatch.setattr(minimal, "bound_event", lambda payload: payload)
    with pytest.raises(ApiError) as refused:
        await _run(fetched)
    # What ended the box on the bench: the record's refusal, raised out of the engine.
    assert refused.value.code == "run.event_too_large"


async def test_a_large_input_is_bounded_too():
    """A tool that takes text in its input (as ``files.save_artifact@2`` does, here a planted
    ``files.save_text``) makes a big input the same fault as a big output."""
    runner = FakeToolRunner([])
    runner.add_tool(SAVE)
    runner.script_result("files.save_text", output={"file_id": "fil_planted"})
    big = "naïve café " * 20_000
    provider = FakeLLMProvider([calls("files.save_text", {"text": big}), answer("saved")])
    built, _, _ = engine([provider], runner, [SAVE])
    spec = spec_for([SAVE])
    sink = M9Sink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))

    assert outcome.outcome == "finished", outcome
    completed = sink.payload_of("run.tool_call.completed")
    assert m9_bytes(completed) <= M9_LIMIT
    assert completed["output"] == {"file_id": "fil_planted"}
    assert completed["input"]["text"].endswith(
        f" of {len(big.encode())} bytes shown in this record]"
    )


# --- the bound itself -----------------------------------------------------------------------------


def test_a_payload_that_fits_is_returned_untouched():
    payload = {"tool_id": "web.fetch", "output": {"text": "é" * 1000}}
    assert bounded.bound(payload) is payload


def test_non_ascii_is_counted_the_way_m9_counts_it():
    # 20,000 characters, 120,000 bytes to M09: a count by characters would let it through.
    payload = {"tool_id": "web.fetch", "output": {"text": "é" * 20_000}}
    cut = bounded.bound(payload)
    assert m9_bytes(cut) <= bounded.RECORD_BUDGET_BYTES
    assert cut["output"]["text"].endswith(f" of {20_000 * 2} bytes shown in this record]")


def test_the_longest_string_is_cut_first_and_the_short_ones_stay():
    payload = {
        "tool_id": "http.get",
        "untrusted": True,
        "output": {"status": 200, "headers": {"etag": "x" * 300}, "body": "b" * 200_000},
    }
    cut = bounded.bound(payload)
    assert m9_bytes(cut) <= bounded.RECORD_BUDGET_BYTES
    assert cut["output"]["headers"] == {"etag": "x" * 300}
    assert (cut["tool_id"], cut["untrusted"], cut["output"]["status"]) == ("http.get", True, 200)
    assert payload["output"]["body"] == "b" * 200_000  # the caller's payload is not changed


def test_very_many_short_values_replace_the_output_and_say_so():
    payload = {"tool_id": "rss.read", "output": {"items": [{"t": "x" * 40} for _ in range(5_000)]}}
    cut = bounded.bound(payload)
    assert m9_bytes(cut) <= bounded.RECORD_BUDGET_BYTES
    assert cut["tool_id"] == "rss.read"
    assert cut["output"] == (
        f"record over the event limit: {m9_bytes(payload['output'])} bytes, not stored"
    )


def test_thousands_of_short_values_anywhere_still_fit_and_keep_the_ids():
    """Round 2: short values outside ``input`` and ``output`` were never touched, so the record
    stayed over the limit. Every field but the identifying ones is now replaced if it must be."""
    many = [0.1] * 20_000
    payload = {
        "tool_id": "ext.many",
        "schema_version": 3,
        "untrusted": True,
        "ledger_key": "led_planted",
        "input": {"ids": list(range(10_000))},
        "output": {"rows": [["a", 1]] * 10_000},
        "error": {"code": "tool.failed", "details": many},
        "extra": many,
    }
    assert m9_bytes(payload) > 4 * M9_LIMIT
    cut = bounded.bound(payload)
    assert m9_bytes(cut) <= bounded.RECORD_BUDGET_BYTES
    assert {k: cut[k] for k in ("tool_id", "schema_version", "untrusted", "ledger_key")} == {
        "tool_id": "ext.many",
        "schema_version": 3,
        "untrusted": True,
        "ledger_key": "led_planted",
    }
    for field in ("input", "output", "error", "extra"):
        assert cut[field] == (
            f"record over the event limit: {m9_bytes(payload[field])} bytes, not stored"
        ), field


def test_many_long_strings_are_bounded_quickly():
    """One pass, not one serialisation per cut string: 4,000 strings of 300 bytes took 18.8 s."""
    import time

    payload = {"tool_id": "ext.list", "output": {"items": ["x" * 300 for _ in range(4_000)]}}
    started = time.monotonic()
    cut = bounded.bound(payload)
    assert time.monotonic() - started < 2.0
    assert m9_bytes(cut) <= bounded.RECORD_BUDGET_BYTES
    assert cut["tool_id"] == "ext.list"


def test_a_page_ending_like_the_marker_is_still_cut_not_blanked():
    """Whether a string was cut is never read from its text: a page can end with anything."""
    spoof = "a" * 200_000 + "\n[truncated: 1 of 2 bytes shown in this record]"
    payload = {"tool_id": "web.fetch", "output": {"url": URL, "status": 200, "text": spoof}}
    cut = bounded.bound(payload)
    assert m9_bytes(cut) <= bounded.RECORD_BUDGET_BYTES
    assert (cut["output"]["url"], cut["output"]["status"]) == (URL, 200)
    assert cut["output"]["text"].endswith(f" of {len(spoof)} bytes shown in this record]")


def test_a_lone_surrogate_in_a_large_output_is_cut_not_a_crash():
    """``json.dumps`` measures an unpaired surrogate (as ``\\ud800``) where ``str.encode`` raises,
    and a page decoded leniently, or a tool's own JSON, can carry one."""
    text = "a" * 100_000 + "\ud800" + "b" * 100_000
    payload = {"tool_id": "web.fetch", "output": {"url": URL, "text": text}}
    cut = bounded.bound(payload)
    assert m9_bytes(cut) <= bounded.RECORD_BUDGET_BYTES
    assert cut["output"]["url"] == URL
    assert cut["output"]["text"].startswith("a" * 10_000)
    assert "bytes shown in this record]" in cut["output"]["text"]
