"""The assistant's tools are told the conversation's mode (OpenAgenticFramework#68): oaf-box lets a
workflow conversation publish a helper agent before its test, and no other."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from oaf_engines.minimal import tools
from tests.assistant_tools.test_workflow_tools import assistant_spec


@pytest.mark.parametrize(
    ("task_input", "mode"),
    [
        ({"message": "hi", "mode": "build_agent"}, "build_agent"),
        ({"message": "hi", "mode": "build_workflow"}, "build_workflow"),
        ({"message": "hi"}, None),
        ({"message": "hi", "mode": {"kind": "build_workflow"}}, None),
    ],
)
def test_the_runs_mode_reaches_the_assistants_tools(
    monkeypatch: pytest.MonkeyPatch, task_input: dict[str, Any], mode: str | None
) -> None:
    given: dict[str, Any] = {}

    def build(client: Any, **kwargs: Any) -> Any:
        given.update(kwargs)
        return SimpleNamespace(descriptors=())

    monkeypatch.setattr(tools, "assistant_tool_runner", build)
    monkeypatch.setattr("oaf_engines.harness.ledger._client_for", lambda spec: None)
    spec = assistant_spec(message="hi").model_copy(update={"task_input": task_input})
    tools.assistant_runner(spec, None)  # type: ignore[arg-type]
    assert given["mode"] == mode
