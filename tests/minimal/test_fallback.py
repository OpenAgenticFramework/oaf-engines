# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""No silent model switch (rule 5; P3-5a): a fallback only when the definition lists one, as a
separate recorded call, on its own provider's route."""

from oaf_kernel.contracts.m06_agents import ModelChoice, ModelSettings
from oaf_kernel.contracts.m07_engines import BoxRoute
from oaf_kernel.errors import ApiError
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.providers.fake import FakeLLMProvider

from tests.minimal.conftest import NoInputs, RaisingProvider, RecordingSink, answer
from tests.minimal.planted import engine, spec_for

OTHER = "prv_0190c0de00007000800000000000000b"


def _with_fallback(provider_id: str | None = None, *, route: bool = True):
    spec = spec_for([])
    model = spec.definition.model
    pid = provider_id or model.model.provider_id
    settings = ModelSettings(
        model=model.model,
        fallback=(ModelChoice(provider_id=pid, model_name="fixture-fallback"),),
        provider_ids=model.provider_ids | {pid},
    )
    routes = spec.routes
    if pid != model.model.provider_id and route:
        routes = (
            *routes,
            BoxRoute(
                route="r-other",
                base_url="http://broker.test/r-other",
                provider_id=pid,
                protocol="anthropic_messages",
            ),
        )
    definition = spec.definition.model_copy(update={"model": settings})
    return spec.model_copy(update={"definition": definition, "routes": routes})


async def test_fallback_on_another_provider_uses_its_own_route_and_protocol():
    pinned = RaisingProvider(ApiError("llm.unavailable", status=503))
    fallback = FakeLLMProvider([answer("from the fallback")])
    built, factory, _ = engine([pinned, fallback], FakeToolRunner([]), [])
    spec = _with_fallback(OTHER)
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))

    assert outcome.outcome == "finished"
    assert [(b.protocol, b.base_url) for b in factory.builds][1] == (
        "anthropic_messages",
        "http://broker.test/r-other",
    )
    assert factory.builds[1].credential == spec.broker_token
    started = [e.payload for e in sink.events if e.type == "run.llm_call.started"]
    assert started[1]["provider"] == OTHER and started[1]["fallback_of"] == "fixture-engine-chat"
    pinned_name = spec.definition.model.model.model_name
    assert [(c.model, c.fallback_of, c.ok) for c in built.llm_calls] == [
        (pinned_name, None, False),
        ("fixture-fallback", pinned_name, True),
    ]


async def test_a_fallback_without_a_route_is_not_called_and_the_pinned_failure_stands():
    pinned = RaisingProvider(ApiError("llm.unavailable", status=503))
    built, factory, _ = engine([pinned], FakeToolRunner([]), [])
    spec = _with_fallback(OTHER, route=False)
    outcome = await built.start(spec, RecordingSink(spec), NoInputs(spec))
    assert outcome.outcome == "failed" and outcome.code == "engine.llm_error"
    assert len(factory.builds) == 1 and pinned.calls == 1


async def test_a_spend_refusal_is_never_followed_by_a_fallback():
    pinned = RaisingProvider(ApiError("broker.max_spend_reached", status=403))
    built, _, _ = engine([pinned], FakeToolRunner([]), [])
    spec = _with_fallback()
    sink = RecordingSink(spec)
    outcome = await built.start(spec, sink, NoInputs(spec))
    assert outcome.outcome == "limit_reached"
    assert len(built.llm_calls) == 1
