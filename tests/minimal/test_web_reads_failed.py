# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A run whose every web read failed fails, naming the hosts; it never answers from nothing.

Measured: two feed hosts refused ``rss.read`` (HTTP 403 and 502), the agent answered with an empty
list, and the workflow ended ``succeeded`` with a file holding no items.
"""

from typing import Any

import pytest
from oaf_kernel.contracts.m05_tools import ToolCall, ToolError, ToolResult
from oaf_kernel.fakes.m05_tools import FakeToolRunner

from oaf_engines.minimal.engine import _nothing_read, _unread
from tests.minimal.conftest import NoInputs, RecordingSink, answer
from tests.minimal.planted import calls, descriptor, engine, spec_for

pytestmark = pytest.mark.anyio

BBC = "https://feeds.bbci.co.uk/news/rss.xml"
HN = "https://hnrss.org/frontpage"


def _refused(host: str, status: int) -> ToolResult:
    message = f"could not read the feed on {host} (HTTP {status})"
    return ToolResult(error=ToolError(code="platform.unavailable", message=message), untrusted=True)


FEED = ToolResult(output={"title": "News", "items": [{"title": "One"}]}, untrusted=True)


class Runner(FakeToolRunner):
    """Answers each ``rss.read`` by its URL."""

    def __init__(self, answers: dict[str, ToolResult]) -> None:
        super().__init__([])
        self.answers = answers

    async def execute(self, call: ToolCall) -> ToolResult:
        return self.answers[call.input["url"]]


class Script:
    def __init__(self, *entries: Any) -> None:
        self.entries = list(entries)

    async def chat(self, req: Any) -> Any:
        return self.entries.pop(0)


async def _run(answers: dict[str, ToolResult], *urls: str) -> tuple[Any, RecordingSink]:
    tools = [descriptor("rss.read")]
    script = Script(
        *(calls("rss.read", {"url": u}, n) for n, u in enumerate(urls)),
        answer('{"items": []}'),
    )
    built, _, _ = engine([script], Runner(answers), tools)
    spec = spec_for(tools)
    sink = RecordingSink(spec)
    return await built.start(spec, sink, NoInputs(spec)), sink


async def test_every_feed_refused_fails_the_run_naming_hosts_and_statuses() -> None:
    answers = {BBC: _refused("feeds.bbci.co.uk", 403), HN: _refused("hnrss.org", 502)}
    outcome, sink = await _run(answers, BBC, BBC, HN)
    assert (outcome.outcome, outcome.code) == ("failed", "engine.gave_up")
    assert "run.output.produced" not in sink.types
    failed = next(e for e in sink.events if e.type == "run.engine.failed")
    message = failed.payload["message"]
    assert message.startswith("every web read of this run failed")
    assert "feeds.bbci.co.uk: could not read the feed on feeds.bbci.co.uk (HTTP 403)" in message
    assert "hnrss.org: could not read the feed on hnrss.org (HTTP 502)" in message


async def test_one_feed_read_is_enough_to_answer() -> None:
    outcome, _ = await _run({BBC: _refused("feeds.bbci.co.uk", 403), HN: FEED}, BBC, HN)
    assert outcome.outcome == "finished"


async def test_a_run_that_read_nothing_from_the_web_is_unchanged() -> None:
    outcome, _ = await _run({})
    assert outcome.outcome == "finished"


def test_an_http_get_error_status_counts_as_read_nothing() -> None:
    """``http.get`` answers an HTTP error as a result with its status."""
    assert _unread(ToolResult(output={"status": 403, "body": "no"}, untrusted=True)) == "HTTP 403"
    assert _unread(ToolResult(output={"status": 200, "body": "ok"}, untrusted=True)) is None
    assert _nothing_read([("example.com", "HTTP 403")]) == (
        "every web read of this run failed, so it had nothing to answer from "
        "(example.com: HTTP 403)"
    )
    assert _nothing_read([("example.com", "HTTP 403"), ("example.com", None)]) is None
    assert _nothing_read([]) is None
