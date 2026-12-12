# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The CLI-agnostic engine itself: a second provider protocol end to end, a protocol the gate
cannot serve, and the seam holding.

``tests/engine_a`` drives this base through the first CLI; what is here is about the base being a
base — that a run on another protocol works through it with no change to a per-CLI module, that a
protocol nobody has taught the gate is refused rather than forwarded with the wrong rules, and that
nothing in ``oaf_engines.coding`` knows which CLI is on the other side.
"""

from pathlib import Path
from typing import Any

import pytest
from oaf_kernel.contracts.m07_engines import BoxRoute, EngineDescriptor, EngineRunSpec
from oaf_kernel.fakes.m07_engines import FakeInputSource
from oaf_kernel.providers import ProviderProtocol

from oaf_engines.coding.protocols import GATE_PROTOCOLS, OPENAI_CHAT
from oaf_engines.engine_a.adapter import SUPPLIED_OPTIONAL_EVENTS
from oaf_engines.minimal.engine import IMAGE_DIGEST_UNSET
from tests.engine_a.conftest import build_engine, engine_a_spec
from tests.engine_a.fake_cli import FakeCli, Finish, Model
from tests.fixtures import BROKER_BASE_URL, PROVIDER
from tests.minimal.conftest import RecordingSink

_SRC = Path(__file__).resolve().parents[2] / "src" / "oaf_engines"
#: Every source file of the CLI-agnostic half.
BASE_SOURCES = sorted((_SRC / "coding").glob("*.py"))


def _descriptor(protocol: ProviderProtocol) -> EngineDescriptor:
    return EngineDescriptor(
        engine_id="engine_a.claude_code",
        version="0.1.0-test",
        image_digest=IMAGE_DIGEST_UNSET,
        optional_events=SUPPLIED_OPTIONAL_EVENTS,
        can_resume=False,
        supported_settings=frozenset(),
        supported_provider_protocols=frozenset({protocol}),
        needs_workspace=True,
    )


def _on(protocol: ProviderProtocol, workspace: Path, **kw: Any) -> EngineRunSpec:
    spec = engine_a_spec(workspace, **kw)
    return spec.model_copy(
        update={
            "routes": (
                BoxRoute(
                    route="r-provider",
                    base_url=BROKER_BASE_URL,
                    provider_id=PROVIDER,
                    protocol=protocol,
                ),
            )
        }
    )


async def _run(engine: Any, spec: EngineRunSpec) -> tuple[Any, RecordingSink]:
    sink = RecordingSink(spec)
    return await engine.start(spec, sink, FakeInputSource(spec.fencing, ())), sink


async def test_the_base_runs_a_whole_turn_on_a_second_provider_protocol(tmp_path: Path) -> None:
    """A run whose route speaks the OpenAI protocol: the CLI posts to that protocol's path, the
    gate takes a step for it and forwards it to the broker route, and the run finishes. The only
    thing that changed is the route — no per-CLI module and no gate code knows about it."""
    seen: list[dict[str, Any]] = []
    cli = FakeCli([Model(), Finish("done")], call_path=OPENAI_CHAT.call_path)
    engine = build_engine(cli, seen=seen, descriptor=_descriptor("openai_chat"))
    outcome, sink = await _run(engine, _on("openai_chat", tmp_path))
    assert outcome.outcome == "finished" and outcome.output == {"answer": "done"}
    assert [s["url"] for s in seen] == [f"{BROKER_BASE_URL}{OPENAI_CHAT.call_path}"]
    assert sink.types.count("run.llm_call.started") == 1
    # The counts of the answer it relayed, read in the OpenAI protocol's own names.
    [completed] = [e.payload for e in sink.events if e.type == "run.llm_call.completed"]
    assert completed["usage"]["input_tokens"] == 3 and completed["usage"]["output_tokens"] == 1


async def test_a_cli_that_posts_another_protocols_path_reaches_no_provider(tmp_path: Path) -> None:
    """The control for the test above: the same run with a CLI that posts the Anthropic path is
    answered 404 by the gate, so the run fails without a single call reaching the broker. The
    protocol the gate serves is the run's, not the CLI's habit."""
    seen: list[dict[str, Any]] = []
    cli = FakeCli([Model(), Finish("done")])
    engine = build_engine(cli, seen=seen, descriptor=_descriptor("openai_chat"))
    outcome, _ = await _run(engine, _on("openai_chat", tmp_path))
    assert outcome.outcome == "failed" and seen == []


@pytest.mark.parametrize("protocol", ["gemini", "bedrock_converse"])
async def test_a_protocol_the_gate_cannot_serve_is_refused_before_the_cli_starts(
    tmp_path: Path, protocol: ProviderProtocol
) -> None:
    """A descriptor may declare a protocol the gate has no rules for — a mistake in the
    descriptor, not in the run. It is refused with ``engine.provider_unsupported`` before the CLI
    starts, never forwarded on another protocol's rules."""
    assert protocol not in GATE_PROTOCOLS
    cli = FakeCli([Model(), Finish("x")])
    engine = build_engine(cli, descriptor=_descriptor(protocol))
    outcome, sink = await _run(engine, _on(protocol, tmp_path))
    assert outcome.outcome == "failed" and outcome.code == "engine.provider_unsupported"
    assert cli.invocations == [] and "run.llm_call.started" not in sink.types


def test_the_base_half_names_no_cli() -> None:
    """The seam, as source: nothing under ``oaf_engines.coding`` names the vendor's CLI, its
    settings or its output format, and nothing there imports a per-CLI module. (A *protocol* name
    such as ``anthropic_messages`` is M04's vocabulary for a provider API, not a CLI, and is
    allowed — ``coding.protocols`` is where it belongs.)"""
    assert len(BASE_SOURCES) >= 7, BASE_SOURCES
    forbidden = ("claude", "ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "stream-json", "--bare")
    for source in BASE_SOURCES:
        text = source.read_text("utf-8")
        for token in forbidden:
            assert token.lower() not in text.lower(), f"{source}: {token}"
        assert "oaf_engines.engine_a" not in text, f"{source} imports a per-CLI module"


def test_the_per_cli_half_is_two_modules_and_a_class() -> None:
    """What a second coding CLI has to write: an invocation module, a stream mapper, and a
    subclass naming its slug and descriptor. The base is reached from them, never the other way
    round."""
    from oaf_engines.coding.adapter import CodingCliEngine
    from oaf_engines.coding.cli import CodingCli
    from oaf_engines.engine_a.adapter import EngineA
    from oaf_engines.engine_a.cli import ClaudeCodeCli

    assert issubclass(EngineA, CodingCliEngine)
    assert isinstance(ClaudeCodeCli(), CodingCli)
    per_cli = sorted(p.name for p in (_SRC / "engine_a").glob("*.py"))
    assert per_cli == ["__init__.py", "adapter.py", "cli.py", "stream_map.py"]
