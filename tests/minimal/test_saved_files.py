# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Files an agent saves with ``files.save_artifact`` are the run's output files (M07 *Engine
events*: ``run.output.produced`` carries ``file_ids[]``).

Measured on a clean install of v0.7.4: the agent saved ``page-title.csv`` (the tool answered its
``file_id``) and answered in text, and the run's output was ``{"answer": ..., "file_ids": []}``. The
run page and ``runs.get`` then showed no file, and the builder assistant told the person the test
run saved nothing. These drive the engine's own runner (``box_runner``) against the pinned oaf-box
``files.save_artifact`` descriptor; only the package signature check and the HTTP peer are stood in
for, so the tool's result has the shape the box really answers.
"""

import json
from collections.abc import Iterator, Sequence
from typing import Any

import httpx
import pytest
from oaf_box.library.runner import _PackageTool
from oaf_kernel.contracts.m05_tools import ToolDescriptor
from oaf_kernel.contracts.m06_agents import PinnedAgentTool
from oaf_kernel.contracts.m09_orchestrator import ToolPin
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.fakes.m07_engines import FakeInputSource
from oaf_kernel.providers.fake import FakeLLMProvider

from oaf_engines.harness import ledger
from oaf_engines.minimal import MinimalEngine
from tests.fixtures import frozen_agent, run_spec
from tests.minimal.conftest import (
    NoInputs,
    ProceedingLedger,
    ProviderFactory,
    RecordingSink,
    answer,
)
from tests.minimal.planted import calls, spec_for
from tests.minimal.planted import descriptor as planted_descriptor
from tests.minimal.planted import engine as planted_engine
from tests.minimal.test_box_runner import _save_artifact_descriptor

CSV = "url,title\nhttps://example.com,Example Domain\n"


def _fid(n: int) -> str:
    return "fil_" + f"{n:x}" * 32


def _store(monkeypatch: pytest.MonkeyPatch, answers: Sequence[int | str]) -> list[str]:
    """M18 over HTTP: each ``createFile`` answers the next id of ``answers`` (an int is an id, a
    string an error code refused with 403). Returns the names it was asked to store."""
    queue: Iterator[int | str] = iter(answers)
    names: list[str] = []

    def http(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/files":
            names.append(json.loads(request.content)["name"])
            nxt = next(queue)
            if isinstance(nxt, str):
                return httpx.Response(403, json={"error": {"code": nxt, "message": "no"}})
            fid = _fid(nxt)
            return httpx.Response(
                201, json={"file": {"id": fid}, "upload": {"url": f"/v1/files/{fid}/content"}}
            )
        if request.method == "PUT":
            return httpx.Response(204)
        return httpx.Response(404, json={"error": {"code": "platform.not_found"}})

    monkeypatch.setattr(
        ledger, "new_http_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(http))
    )
    return names


def _engine(provider: FakeLLMProvider) -> tuple[MinimalEngine, Any]:
    save = _save_artifact_descriptor()

    async def register(runner: Any, pins: Sequence[ToolPin]) -> Sequence[ToolDescriptor]:
        runner._tools[(save.tool_id, save.schema_version)] = _PackageTool(save, None)  # type: ignore[arg-type]
        return (save,)

    engine = MinimalEngine(
        provider_factory=ProviderFactory(providers=[provider]),
        protocol_for=lambda spec: "openai_chat",
        prepare_packages=register,
        ledger_factory=lambda spec: ProceedingLedger(),
    )
    pinned = ToolPin(
        package=save.package,
        package_version=save.package_version,
        tool_id=save.tool_id,
        schema_version=save.schema_version,
        identity_digest=save.identity_digest,
    )
    return engine, run_spec(definition=frozen_agent(tools=(PinnedAgentTool(pin=pinned),)))


def _save(name: str = "page-title.csv") -> dict[str, Any]:
    return {"name": name, "content": CSV, "content_type": "text/csv"}


def _outputs(sink: RecordingSink) -> list[dict[str, Any]]:
    return [e.payload for e in sink.events if e.type == "run.output.produced"]


async def test_a_saved_csv_is_in_the_run_output_file_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    """The measured run: one save, then an answer in text that does not name the id."""
    _store(monkeypatch, [1])
    provider = FakeLLMProvider(
        [
            calls("files.save_artifact", _save()),
            answer('Saved page-title.csv with the page title "Example Domain".'),
        ]
    )
    engine, spec = _engine(provider)
    sink = RecordingSink(spec)
    outcome = await engine.start(spec, sink, NoInputs(spec))

    assert outcome.outcome == "finished", outcome
    completed = sink.payload_of("run.tool_call.completed")
    assert completed["output"] == {
        "name": "page-title.csv",
        "size": len(CSV.encode()),
        "file_id": _fid(1),
        "content_type": "text/csv",
    }
    assert _outputs(sink) == [
        {
            "answer": 'Saved page-title.csv with the page title "Example Domain".',
            "file_ids": [_fid(1)],
        }
    ]
    assert outcome.files == (_fid(1),)
    assert "file_ids" not in outcome.output


async def test_saved_files_are_listed_once_each_in_save_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Three saves, the third answered with the first one's id: two ids, in the order saved. A
    save the platform refused stores nothing and is not listed."""
    names = _store(monkeypatch, [2, "auth.forbidden", 1, 2])
    provider = FakeLLMProvider(
        [
            calls("files.save_artifact", _save("b.csv")),
            calls("files.save_artifact", _save("refused.csv")),
            calls("files.save_artifact", _save("a.csv")),
            calls("files.save_artifact", _save("b.csv")),
            answer("done"),
        ]
    )
    engine, spec = _engine(provider)
    sink = RecordingSink(spec)
    outcome = await engine.start(spec, sink, NoInputs(spec))

    assert outcome.outcome == "finished", outcome
    assert names == ["b.csv", "refused.csv", "a.csv", "b.csv"]
    errors = [e.payload.get("error") for e in sink.events if e.type == "run.tool_call.completed"]
    assert errors[1] is not None and errors[0] is errors[2] is errors[3] is None
    assert _outputs(sink)[-1]["file_ids"] == [_fid(2), _fid(1)]
    assert outcome.files == (_fid(2), _fid(1))


async def test_a_file_id_from_another_package_is_not_a_saved_file() -> None:
    """Only the platform's ``files.save_artifact`` stores a file of this run. A tool of the same
    name from another package, answering a ``file_id``, is just output."""
    other = planted_descriptor("files.save_artifact")
    runner = FakeToolRunner([other])
    runner.script_result("files.save_artifact", {"file_id": _fid(3)})
    built, _, _ = planted_engine(
        [FakeLLMProvider([calls("files.save_artifact", {}), answer("looked")])], runner, [other]
    )
    spec = spec_for([other])
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))

    assert outcome.outcome == "finished", outcome
    assert sink.payload_of("run.tool_call.completed")["output"] == {"file_id": _fid(3)}
    assert _outputs(sink) == [{"answer": "looked", "file_ids": []}]


async def test_each_input_of_a_long_lived_run_names_the_files_it_saved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rule 2: each input's answer carries that input's ``file_ids``; the closing report, the run's
    output, names every file the run saved."""
    _store(monkeypatch, [1, 2])
    provider = FakeLLMProvider(
        [
            calls("files.save_artifact", _save("one.csv")),
            answer("saved one"),
            answer("nothing to save"),
            calls("files.save_artifact", _save("two.csv")),
            answer("saved two"),
        ]
    )
    engine, spec = _engine(provider)
    spec = spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"long_lived": True})}
    )
    sink = RecordingSink(spec)
    inputs = FakeInputSource(spec.fencing, [{"message": f"input {n}"} for n in (1, 2, 3)])
    outcome = await engine.start(spec, sink, inputs)

    assert outcome.outcome == "finished", outcome
    produced = _outputs(sink)
    assert [(o.get("answer"), o["file_ids"]) for o in produced] == [
        ("saved one", [_fid(1)]),
        ("nothing to save", []),
        ("saved two", [_fid(2)]),
        ("saved two", [_fid(1), _fid(2)]),
    ]
    assert outcome.files == (_fid(1), _fid(2))
