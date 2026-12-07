# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Which broker route the run's model goes through, and which wire protocol its provider speaks.

``MinimalEngine`` needs a protocol to pick a kernel adapter (``adapter_for``). The box cannot work
it out for itself: ``FrozenAgent.model`` is a provider id and a model name, and M04's
``getProvider`` takes a session or an API key, not a run credential. So M9 carries it in, as
``BoxRoute.protocol`` (oaf-kernel v0.5.0, oaf-engines#10): copied from M04's
``ProviderRoute.protocol`` for each provider route before the box starts, which is the same value
the broker's route table is built from. It names a body shape and carries no secret.

This module reads it and does not guess. A route that carries no protocol — a spec built before
the field existed, or an M9 that did not fill it — raises ``ProtocolUnresolved``, and the engine
turns that into ``engine.provider_unsupported`` on the run. A guess is the dangerous answer: an
OpenAI-shaped body sent to an Anthropic route is a wrong-protocol request made with the broker's
real provider key. Whether this engine *speaks* the protocol it found is the engine's question,
answered against its descriptor, not this module's.
"""

from oaf_kernel.contracts.m07_engines import BoxRoute, EngineRunSpec
from oaf_kernel.providers import ProviderProtocol

__all__ = ["ProtocolUnresolved", "protocol_from_spec", "route_for"]


class ProtocolUnresolved(LookupError):
    """Nothing in the box says which wire protocol the run's provider speaks."""


def route_for(spec: EngineRunSpec) -> BoxRoute | None:
    """The broker route for the pinned model's provider, or ``None`` when the spec has none.

    The first route naming that provider. One function for both the protocol and the base URL, so
    the two can never be read from different routes.
    """
    provider_id = spec.definition.model.model.provider_id
    return next((r for r in spec.routes if r.provider_id == provider_id), None)


def protocol_from_spec(spec: EngineRunSpec) -> ProviderProtocol:
    """The wire protocol of the pinned model's provider, from its broker route.

    Raises ``ProtocolUnresolved`` when there is no route for that provider or the route carries
    no protocol. The message names the provider id and nothing else from the spec.
    """
    route = route_for(spec)
    provider_id = spec.definition.model.model.provider_id
    if route is None:
        raise ProtocolUnresolved(f"the run spec has no broker route for provider {provider_id}")
    if route.protocol is None:
        raise ProtocolUnresolved(
            f"the broker route for provider {provider_id} carries no wire protocol"
        )
    return route.protocol
