# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``StreamMapper``: opencode's ``--format json`` lines as items, from lines shaped like the real
CLI's (opencode 1.19.6: ``packages/opencode/src/cli/cmd/run.ts`` writes them,
``packages/schema/src/v1/session.ts`` holds the part shapes)."""

import json
from typing import Any

from oaf_engines.opencode.stream_map import (
    MAX_LINE,
    Init,
    Log,
    ModelTurn,
    Result,
    StreamMapper,
    usage_of,
)

SESSION = "ses_planted"


def _line(kind: str, **data: Any) -> str:
    return json.dumps({"type": kind, "timestamp": 1, "sessionID": SESSION, **data})


def _part(part_type: str, **fields: Any) -> dict[str, Any]:
    return {
        "part": {
            "id": "prt_1",
            "sessionID": SESSION,
            "messageID": "msg_1",
            "type": part_type,
            **fields,
        }
    }


def _text(text: str, **fields: Any) -> str:
    return _line("text", **_part("text", text=text, time={"start": 1, "end": 2}, **fields))


def _step_finish(tokens: dict[str, Any] | None) -> str:
    fields: dict[str, Any] = {"reason": "stop", "cost": 0.0}
    if tokens is not None:
        fields["tokens"] = tokens
    return _line("step_finish", **_part("step-finish", **fields))


def _tokens(**kw: int) -> dict[str, Any]:
    return {
        "input": kw.get("input", 0),
        "output": kw.get("output", 0),
        "reasoning": 0,
        "cache": {"read": kw.get("cache_read", 0), "write": 0},
    }


# --- the first line -----------------------------------------------------------------------------


def test_the_first_line_names_the_session_and_claims_nothing_else() -> None:
    """Whatever the first line is, it carries the session id. It does **not** carry the model or
    where the credential came from: this CLI's stream says neither, and an engine that filled
    those in from what it asked for would be reporting its own intention as the CLI's answer."""
    items = StreamMapper().feed(_line("step_start", **_part("step-start")))
    assert items == [Init(session_id=SESSION, model=None, api_key_source=None, tool_servers={})]


def test_the_session_is_named_once_however_many_lines_follow() -> None:
    mapper = StreamMapper()
    first = mapper.feed(_text("hello"))
    later = mapper.feed(_text("again"))
    assert len([i for i in first if isinstance(i, Init)]) == 1
    assert [i for i in later if isinstance(i, Init)] == []


# --- the answer ---------------------------------------------------------------------------------


def test_every_finished_text_is_a_log_line_and_a_result_so_the_last_one_is_the_answer() -> None:
    """This CLI prints no closing line, so the answer is the last text it wrote. Each finished
    text part reports a ``Result``, and the base keeps the latest."""
    mapper = StreamMapper()
    mapper.feed(_text("first I will look"))
    items = mapper.feed(_text("the answer is four"))
    assert [i.line for i in items if isinstance(i, Log)] == ["the answer is four"]
    [result] = [i for i in items if isinstance(i, Result)]
    assert result.ok is True and result.text == "the answer is four"
    assert result.subtype == "success" and result.session_id == SESSION


def test_the_clis_own_text_is_never_the_runs_answer() -> None:
    """A synthetic or ignored part is the CLI's own text rather than the model's."""
    mapper = StreamMapper()
    mapper.feed(_text("real"))
    assert mapper.feed(_text("filler", synthetic=True)) == []
    assert mapper.feed(_text("filler", ignored=True)) == []
    assert mapper.feed(_text("   ")) == []


def test_an_error_line_is_a_result_that_did_not_finish() -> None:
    mapper = StreamMapper()
    mapper.feed(_text("I got this far"))
    items = mapper.feed(
        _line(
            "error",
            error={
                "name": "APIError",
                "data": {"message": "502 from upstream", "isRetryable": False},
            },
        )
    )
    [log] = [i for i in items if isinstance(i, Log)]
    assert "APIError" in log.line and "502 from upstream" in log.line
    [result] = [i for i in items if isinstance(i, Result)]
    assert result.ok is False and result.subtype == "APIError" and result.text == ""


# --- tool calls ---------------------------------------------------------------------------------


def test_a_finished_tool_call_and_a_failed_one_are_each_one_log_line() -> None:
    mapper = StreamMapper()
    done = mapper.feed(
        _line(
            "tool_use",
            **_part(
                "tool",
                callID="call_1",
                tool="oaf_report_progress",
                state={"status": "completed", "input": {"message": "half way"}},
            ),
        )
    )
    failed = mapper.feed(
        _line(
            "tool_use",
            **_part(
                "tool",
                callID="call_2",
                tool="bash",
                state={
                    "status": "error",
                    "input": {"command": "false"},
                    "error": {"type": "unknown", "message": "exit 1"},
                },
            ),
        )
    )
    lines = [i.line for i in done + failed if isinstance(i, Log)]
    assert lines[0] == 'tool call: oaf_report_progress {"message": "half way"}'
    assert lines[1] == 'tool error: bash "exit 1"'
    assert not [i for i in done + failed if isinstance(i, Result)]


# --- the counts ---------------------------------------------------------------------------------


def test_each_step_is_one_model_turn_and_the_counts_add_up_over_the_run() -> None:
    mapper = StreamMapper()
    first = mapper.feed(_step_finish(_tokens(input=10, output=2, cache_read=4)))
    [turn] = [i for i in first if isinstance(i, ModelTurn)]
    assert turn == ModelTurn(
        model=None, usage={"input_tokens": 10, "output_tokens": 2, "cached_tokens": 4}
    )
    mapper.feed(_step_finish(_tokens(input=5, output=3, cache_read=1)))
    [result] = [i for i in mapper.feed(_text("done")) if isinstance(i, Result)]
    assert result.usage == {"input_tokens": 15, "output_tokens": 5, "cached_tokens": 5}


def test_a_count_the_cli_did_not_report_is_unknown_and_never_a_zero() -> None:
    mapper = StreamMapper()
    [result] = [i for i in mapper.feed(_text("done")) if isinstance(i, Result)]
    assert result.usage is None, "no step reported counts, so the run has none"
    assert usage_of(None) is None and usage_of({}) is None
    assert usage_of({"input": 4}) == {
        "input_tokens": 4,
        "output_tokens": None,
        "cached_tokens": None,
    }
    # A step that reported nothing leaves the run's counts as they were.
    again = StreamMapper()
    again.feed(_step_finish(_tokens(input=7, output=1)))
    [turn] = [i for i in again.feed(_step_finish(None)) if isinstance(i, ModelTurn)]
    assert turn.usage is None
    [result] = [i for i in again.feed(_text("done")) if isinstance(i, Result)]
    assert result.usage == {"input_tokens": 7, "output_tokens": 1, "cached_tokens": 0}


# --- lines it is not told about -----------------------------------------------------------------


def test_reasoning_and_unknown_lines_say_nothing_and_a_non_json_line_is_a_log() -> None:
    """The model's private thinking does not belong in a run's log, and a line this CLI learns to
    print tomorrow must not become one either. A line that is not JSON at all is kept as text,
    which is how a crash message reaches the run."""
    mapper = StreamMapper()
    mapper.feed(_text("started"))
    assert mapper.feed(_line("reasoning", **_part("reasoning", text="hmm"))) == []
    assert mapper.feed(_line("something_new", **_part("new"))) == []
    assert mapper.feed(_line("step_start", **_part("step-start"))) == []
    assert mapper.feed("") == []
    assert mapper.feed("Segmentation fault") == [Log("Segmentation fault")]
    assert mapper.feed("[1, 2]") == [Log("[1, 2]")]


def test_a_long_line_is_cut_and_says_so() -> None:
    mapper = StreamMapper()
    [log, result] = mapper.feed(_text("x" * (MAX_LINE + 50)))[-2:]
    assert isinstance(log, Log) and isinstance(result, Result)
    assert log.line.endswith(f"[cut at {MAX_LINE} characters]")
    assert len(log.line) <= MAX_LINE + 40
    # The answer itself is not cut: it is the run's output, which M09 bounds on its own terms.
    assert len(result.text) == MAX_LINE + 50
