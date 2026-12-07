# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``protocol_from_spec``: the provider's wire protocol, read from the run's broker route (G10)."""

import pytest
from oaf_kernel.contracts.m07_engines import BoxRoute, Failed, Finished

from oaf_engines.minimal import MinimalEngine
from oaf_engines.minimal.provider import ProtocolUnresolved, protocol_from_spec, route_for
from tests.fixtures import BROKER_BASE_URL, OTHER_PROVIDER, PROVIDER, run_spec
from tests.minimal.conftest import NoInputs, ProviderFactory, RecordingSink, answer, scripted

OTHER_URL = "http://broker.test:8080/c/r-other"


def _routes(protocol: str | None) -> tuple[BoxRoute, ...]:
    """The pinned provider's route *second*, behind another provider's route with a different
    protocol, so reading the first route instead of the matching one is a wrong answer."""
    return (
        BoxRoute(
            route="r-other", base_url=OTHER_URL, provider_id=OTHER_PROVIDER, protocol="gemini"
        ),
        BoxRoute(
            route="r-provider",
            base_url=BROKER_BASE_URL,
            provider_id=PROVIDER,
            protocol=protocol,  # type: ignore[arg-type]
        ),
    )


@pytest.mark.parametrize("protocol", ["openai_chat", "anthropic_messages", "gemini"])
def test_the_protocol_comes_from_the_pinned_providers_route(protocol: str) -> None:
    spec = run_spec(routes=_routes(protocol))
    assert protocol_from_spec(spec) == protocol
    route = route_for(spec)
    assert route is not None and route.base_url == BROKER_BASE_URL


def test_a_route_with_no_protocol_is_unresolved_not_guessed() -> None:
    with pytest.raises(ProtocolUnresolved, match="carries no wire protocol"):
        protocol_from_spec(run_spec(routes=_routes(None)))


def test_no_route_for_the_provider_is_unresolved() -> None:
    only_other = _routes("openai_chat")[:1]
    with pytest.raises(ProtocolUnresolved, match="no broker route"):
        protocol_from_spec(run_spec(routes=only_other))


async def test_the_engine_by_default_builds_the_adapter_the_route_names() -> None:
    """No injected ``protocol_for``: the engine's default is the production resolver."""
    factory = ProviderFactory(providers=[scripted(answer("4"))])
    engine = MinimalEngine(
        descriptor=MinimalEngine.default_descriptor(),
        provider_factory=factory,  # type: ignore[arg-type]
    )
    spec = run_spec(routes=_routes("anthropic_messages"))
    outcome = await engine.start(spec, RecordingSink(spec), NoInputs(spec))
    assert isinstance(outcome, Finished)
    assert [(b.protocol, b.base_url) for b in factory.builds] == [
        ("anthropic_messages", BROKER_BASE_URL)
    ]


@pytest.mark.parametrize("protocol", [None, "bedrock_converse"])
async def test_an_absent_or_unsupported_protocol_fails_the_run_without_building(
    protocol: str | None,
) -> None:
    factory = ProviderFactory(providers=[])
    engine = MinimalEngine(
        descriptor=MinimalEngine.default_descriptor(),
        provider_factory=factory,  # type: ignore[arg-type]
    )
    spec = run_spec(routes=_routes(protocol))
    sink = RecordingSink(spec)
    outcome = await engine.start(spec, sink, NoInputs(spec))
    assert isinstance(outcome, Failed)
    assert outcome.code == "engine.provider_unsupported"
    assert sink.payload_of("run.engine.failed")["code"] == "engine.provider_unsupported"
    assert factory.builds == []
