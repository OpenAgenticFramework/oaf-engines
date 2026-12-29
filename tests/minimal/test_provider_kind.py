# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The route's provider kind reaches the kernel adapter (oaf-engines#87): on a route to OpenAI
itself, a call chat completions refuses for its tools goes to the Responses API there."""

import pytest
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.providers.fake import FakeLLMProvider

from oaf_engines.minimal.engine import _kind_option
from tests.minimal.conftest import NoInputs, RecordingSink, answer
from tests.minimal.planted import engine, spec_for


@pytest.mark.parametrize(
    ("protocol", "kind", "options"),
    [
        ("openai_chat", "openai", {"provider_kind": "openai"}),
        ("openai_chat", "openrouter", {"provider_kind": "openrouter"}),
        ("openai_chat", None, {}),
    ],
)
async def test_the_routes_kind_is_said_to_the_openai_adapter_only(
    protocol: str, kind: str | None, options: dict[str, str]
) -> None:
    built, factory, _ = engine([FakeLLMProvider([answer("ok")])], FakeToolRunner([]), [])
    spec = spec_for([])
    route = spec.routes[0].model_copy(update={"protocol": protocol, "provider_kind": kind})
    spec = spec.model_copy(update={"routes": (route,)})
    outcome = await built.start(spec, RecordingSink(spec), NoInputs(spec))
    assert outcome.outcome == "finished", outcome
    assert [b.options for b in factory.builds] == [options]


def test_another_protocols_adapter_is_told_nothing() -> None:
    route = spec_for([]).routes[0].model_copy(update={"provider_kind": "anthropic"})
    assert _kind_option(route, "anthropic_messages") == {}
    assert _kind_option(route, "openai_chat") == {"provider_kind": "anthropic"}
