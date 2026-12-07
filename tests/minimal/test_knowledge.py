# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Knowledge for the minimal engine (ADR 0005; P3-5a): each user turn searches the pinned set,
the chunks go in front of the turn, a text-only search is reported once with its reason, and
retrieved knowledge marks the run as having read outside content."""

import pytest
from oaf_kernel.contracts.m06_agents import SearchResult
from oaf_kernel.errors import ApiError
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.fakes.m07_engines import FakeInputSource
from oaf_kernel.providers.fake import FakeLLMProvider

from oaf_engines.minimal.knowledge import TEXT_ONLY_LINE
from tests.minimal.conftest import NoInputs, RecordingSink, answer
from tests.minimal.planted import engine, spec_for
from tests.minimal.services import KSET, Services, chunk


def _with_set(spec, **definition):
    update = {"knowledge_set_id": KSET, "knowledge_mode": "indexed", **definition}
    return spec.model_copy(update={"definition": spec.definition.model_copy(update=update)})


async def _run(services, provider, spec, inputs=None):
    built, _, _ = engine([provider], FakeToolRunner([]), [])
    built._build_services = lambda spec: services
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, inputs or NoInputs(spec))
    return sink, outcome


def _lines(sink):
    return [e.payload["line"] for e in sink.events if e.type == "run.log.appended"]


async def test_chunks_go_in_front_of_the_turn_and_mark_the_run_untrusted_once():
    found = SearchResult(chunks=(chunk(),), text_only=False)
    services = Services(searches=[found, found])
    provider = FakeLLMProvider([answer("14 days"), answer("yes")])
    spec = _with_set(spec_for([]), long_lived=True)
    inputs = FakeInputSource(spec.fencing, [{"message": "refunds?"}, {"message": "sure?"}])
    sink, outcome = await _run(services, provider, spec, inputs)
    assert outcome.outcome == "finished"
    assert services.queries[0].endswith("refunds?") and services.queries[1] == "sure?"
    first_turn = provider.requests[0].chat.messages[-1]
    assert "[handbook.md] Refunds are paid within 14 days." in first_turn.parts[0].text
    marked = [e.payload for e in sink.events if e.type == "run.input.marked_untrusted"]
    assert marked == [{"source": "knowledge_file", "ref": chunk().source_id}]
    assert not [line for line in _lines(sink) if "text only" in line]


async def test_text_only_search_is_reported_once_with_its_reason():
    text_only = SearchResult(text_only=True, reason="embedding_model_unavailable")
    services = Services(searches=[text_only, text_only])
    spec = _with_set(spec_for([]), long_lived=True)
    inputs = FakeInputSource(spec.fencing, [{"message": "a"}, {"message": "b"}])
    sink, _ = await _run(services, FakeLLMProvider([answer("x"), answer("y")]), spec, inputs)
    assert _lines(sink) == [TEXT_ONLY_LINE.format(reason="embedding_model_unavailable")]
    assert "run.input.marked_untrusted" not in sink.types  # nothing was retrieved


async def test_a_refused_search_fails_the_run_and_an_unreachable_one_stops_the_box():
    refused = Services(searches=[ApiError("knowledge.set_not_found", status=404)])
    sink, outcome = await _run(refused, FakeLLMProvider([]), _with_set(spec_for([])))
    assert outcome.outcome == "failed" and outcome.code == "engine.setting_unsupported"
    assert "knowledge.set_not_found" in sink.payload_of("run.engine.failed")["message"]

    unreachable = Services(searches=[ApiError("run.ledger_unreachable", status=503)])
    with pytest.raises(ApiError):
        await _run(unreachable, FakeLLMProvider([]), _with_set(spec_for([])))


async def test_an_agent_with_no_set_searches_nothing():
    services = Services()
    await _run(services, FakeLLMProvider([answer("x")]), spec_for([]))
    assert services.queries == []
