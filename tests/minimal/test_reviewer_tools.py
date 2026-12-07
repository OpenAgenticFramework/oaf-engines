# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The reviewer's two tools (S34; M05 *Slices 3 and 4 additions*, M07 *The minimal engine in
slices 3 and 4*): ``github.get_pull_request_files`` and ``github.post_pull_request_review``.

The engine registers them in ``minimal/tools.py`` and offers them only to an agent that pins them.
A review is marked with the run's own id, so the engine builds the tool library's ``GitBinding``
with the spec's ``run_id``; without it the library answers ``tool.not_found``. The review test runs
oaf-box's real ``BuiltinToolRunner`` against the kernel's ``FakeGitHub`` behind the fake broker
(``tests/forge.py``).

Every token and id here is planted.
"""

from pathlib import Path

from oaf_kernel.contracts.m05_tools import UNTRUSTED_RESULT_TOOLS, ToolCall, review_marker
from oaf_kernel.contracts.m06_agents import AgentLimits
from oaf_kernel.contracts.m07_engines import Checkout, EngineRunSpec
from oaf_kernel.fakes.m05_tools import FakeToolRunner
from oaf_kernel.providers.fake import FakeLLMProvider

from oaf_engines.minimal import MinimalEngine
from oaf_engines.minimal.tools import (
    BUILTIN_TOOLS,
    REGISTERED_TOOL_IDS,
    REGISTERED_TOOLS,
    builtin_runner,
)
from tests.fixtures import SLICE_TOOL_IDS, frozen_agent, pinned, run_spec
from tests.forge import REPOSITORY, Forge, forge
from tests.minimal.conftest import NoInputs, ProviderFactory, RecordingSink, answer

REVIEWER_TOOL_IDS = ("github.get_pull_request_files", "github.post_pull_request_review")
REVIEWER_WIRE_NAMES = {"github_get_pull_request_files", "github_post_pull_request_review"}


def _spec(*tool_ids: str) -> EngineRunSpec:
    return run_spec(
        definition=frozen_agent(
            engine_version="0.3.0",
            tools=pinned(*tool_ids),
            limits=AgentLimits(max_steps=4, max_run_time_s=600),
        ),
        workspace_path="/w",
        checkout=Checkout(
            path="/w/repo",
            remote="http://broker.test/c/x.github_git/acme/demo.git",
            ref="main",
            branch="oaf/run-0000001b",
        ),
    )


async def _offered(spec: EngineRunSpec) -> set[str]:
    """The tool names the model was offered, with the engine's default (registered) library."""
    provider = FakeLLMProvider([answer("done")])

    async def no_checkout(spec: EngineRunSpec) -> None:
        return None

    async def no_head(spec: EngineRunSpec) -> str | None:
        return None

    engine = MinimalEngine(
        descriptor=MinimalEngine.default_descriptor(),
        provider_factory=ProviderFactory(providers=[provider]),  # type: ignore[list-item]
        protocol_for=lambda spec: "openai_chat",
        tool_runner_factory=lambda spec: FakeToolRunner(BUILTIN_TOOLS),
        checkout=no_checkout,
        head_sha_of=no_head,
    )
    outcome = await engine.start(spec, RecordingSink(spec), NoInputs(spec))
    assert outcome.outcome == "finished", outcome
    return {tool.name for tool in provider.requests[0].chat.tools}


def test_the_engine_registers_the_slice_2_four_and_the_reviewer_two() -> None:
    assert REGISTERED_TOOL_IDS == {*SLICE_TOOL_IDS, *REVIEWER_TOOL_IDS}
    assert {d.tool_id for d in REGISTERED_TOOLS} == REGISTERED_TOOL_IDS
    # Both read outside content the run did not write, so their results are always untrusted.
    assert set(REVIEWER_TOOL_IDS) <= UNTRUSTED_RESULT_TOOLS


async def test_the_reviewer_tools_are_offered_when_pinned() -> None:
    offered = await _offered(_spec("files.read", *REVIEWER_TOOL_IDS))
    assert offered == {"files_read", *REVIEWER_WIRE_NAMES}


async def test_the_reviewer_tools_are_not_offered_when_not_pinned() -> None:
    """The control for the test above: the same engine and library, an agent pinning only the
    slice 2 tools, and neither reviewer tool reaches the model."""
    offered = await _offered(_spec(*SLICE_TOOL_IDS))
    assert offered == {"files_list", "files_read", "files_write", "git_open_pull_request"}
    assert not offered & REVIEWER_WIRE_NAMES


def _review_spec(f: Forge) -> EngineRunSpec:
    return run_spec(
        run_id=f.run_id,
        definition=frozen_agent(engine_version="0.3.0", tools=pinned(*REVIEWER_TOOL_IDS)),
        routes=f.box_routes(),
        broker_token=f.broker_token.get_secret_value(),
        workspace_path=str(f.workspace),
        checkout=f.checkout(),
    )


async def test_a_review_posted_through_the_engines_runner_carries_the_run_id(
    tmp_path: Path,
) -> None:
    """``builtin_runner`` binds the spec's ``run_id``: the review lands on the forge marked with
    this run's id, through the broker, and the tool answers with the posted verdict."""
    with forge(tmp_path) as f:
        number = f.github.add_pull_request(REPOSITORY, author="someone-else")
        spec = _review_spec(f)
        Path(spec.checkout.path).mkdir(parents=True)  # type: ignore[union-attr]
        runner = builtin_runner(spec)

        result = await runner.execute(
            ToolCall(
                tool_id="github.post_pull_request_review",
                schema_version=1,
                input={"number": number, "verdict": "comment", "body": "Looks fine."},
            )
        )

        assert result.error is None, result.error
        assert result.output is not None and result.output["verdict"] == "comment"
        assert result.untrusted is True
        reviews = f.github.reviews(REPOSITORY, number)
        assert len(reviews) == 1
        assert review_marker(spec.run_id) in reviews[0]["body"]
