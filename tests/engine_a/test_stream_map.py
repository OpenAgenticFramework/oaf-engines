# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``StreamMapper``: the CLI's ``stream-json`` lines as items, from lines shaped like the real
CLI's."""

import json

from oaf_engines.engine_a.stream_map import (
    MAX_LINE,
    Init,
    Log,
    ModelTurn,
    Result,
    StreamMapper,
    usage_of,
)


def _line(value: object) -> str:
    return json.dumps(value)


def test_init_names_the_session_the_model_the_key_source_and_the_tool_servers() -> None:
    items = StreamMapper().feed(
        _line(
            {
                "type": "system",
                "subtype": "init",
                "session_id": "s-1",
                "model": "fixture-engine-chat",
                "apiKeySource": "ANTHROPIC_API_KEY",
                "mcp_servers": [{"name": "oaf", "status": "connected"}],
            }
        )
    )
    assert items == [
        Init(
            session_id="s-1",
            model="fixture-engine-chat",
            api_key_source="ANTHROPIC_API_KEY",
            tool_servers={"oaf": "connected"},
        )
    ]


def test_an_answer_is_one_model_turn_however_many_lines_it_is_written_as() -> None:
    mapper = StreamMapper()
    first = {
        "type": "assistant",
        "message": {
            "id": "msg_1",
            "model": "m",
            "content": [{"type": "text", "text": "looking"}],
            "usage": {"input_tokens": 10, "output_tokens": 2, "cache_read_input_tokens": 4},
        },
    }
    second = {
        "type": "assistant",
        "message": {
            "id": "msg_1",
            "model": "m",
            "content": [{"type": "tool_use", "id": "t", "name": "Edit", "input": {"f": "a"}}],
        },
    }
    items = mapper.feed(_line(first)) + mapper.feed(_line(second))
    assert [i for i in items if isinstance(i, ModelTurn)] == [
        ModelTurn(model="m", usage={"input_tokens": 10, "output_tokens": 2, "cached_tokens": 4})
    ]
    assert [i.line for i in items if isinstance(i, Log)] == [
        "looking",
        'tool call: Edit {"f": "a"}',
    ]


def test_a_failed_tool_result_is_logged_and_a_good_one_is_not() -> None:
    line = {
        "type": "user",
        "message": {
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "a",
                    "content": "no such file",
                    "is_error": True,
                },
                {"type": "tool_result", "tool_use_id": "b", "content": "fine", "is_error": False},
            ]
        },
    }
    assert StreamMapper().feed(_line(line)) == [Log("tool error: no such file")]


def test_the_result_is_ok_only_for_a_success_that_is_not_an_error() -> None:
    mapper = StreamMapper()
    ok = mapper.feed(
        _line(
            {
                "type": "result",
                "subtype": "success",
                "is_error": False,
                "result": "done",
                "session_id": "s",
                "usage": {"input_tokens": 5, "output_tokens": 1},
            }
        )
    )
    assert ok == [
        Result(
            ok=True,
            text="done",
            subtype="success",
            usage={"input_tokens": 5, "output_tokens": 1, "cached_tokens": None},
            session_id="s",
        )
    ]
    failed = mapper.feed(
        _line({"type": "result", "subtype": "success", "is_error": True, "result": "API Error"})
    )
    assert isinstance(failed[0], Result) and not failed[0].ok
    turns = mapper.feed(_line({"type": "result", "subtype": "error_max_turns", "is_error": False}))
    assert isinstance(turns[0], Result) and not turns[0].ok


def test_a_line_that_is_not_json_is_logged_and_cut() -> None:
    long = "x" * (MAX_LINE + 50)
    [item] = StreamMapper().feed(long)
    assert isinstance(item, Log)
    assert item.line.startswith("x" * MAX_LINE) and "cut at" in item.line
    assert StreamMapper().feed("   ") == []
    assert StreamMapper().feed(_line({"type": "stream_event"})) == []


def test_usage_is_none_when_no_count_was_reported_never_a_zero() -> None:
    assert usage_of({}) is None
    assert usage_of(None) is None
    assert usage_of({"input_tokens": True, "output_tokens": -1}) is None
    assert usage_of({"output_tokens": 0}) == {
        "input_tokens": None,
        "output_tokens": 0,
        "cached_tokens": None,
    }
