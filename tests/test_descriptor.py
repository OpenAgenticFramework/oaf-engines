# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``descriptors/engines.json``: the static data file this release ships (M07 section 1).

The descriptor is a contract (repo rule 10): changing ``can_resume``, the optional events or the
supported settings needs a measurement or a new engine version, because published agents pin engine
versions. So it is asserted field by field against what S7 and S10-4 say, and against the engine
itself. The file holds five versions of the minimal engine: ``0.5.0`` (oaf-engines#34, this
package's version), and ``0.4.0``, ``0.3.0``, ``0.2.0`` and ``0.1.0``, which stay for the agents
that pin them (rules.md 10).
"""

import json
from pathlib import Path

import pytest
from oaf_kernel.contracts.m07_engines import (
    OPTIONAL_EVENTS,
    EngineDescriptor,
    EngineDescriptorFile,
    get_engine,
    list_engines,
)
from oaf_kernel.errors import ApiError

from oaf_engines import (
    DESCRIPTOR_ENV,
    __version__,
    descriptor_path,
    packaged_descriptor_path,
)
from oaf_engines.minimal import MinimalEngine
from oaf_engines.minimal.engine import (
    IMAGE_DIGEST_UNSET,
    SUPPLIED_OPTIONAL_EVENTS,
    SUPPORTED_PROTOCOLS,
)


def _current() -> EngineDescriptor:
    return get_engine(list_engines(descriptor_path()), "minimal", __version__)


def test_the_shipped_descriptor_file_is_valid_and_holds_every_engine_this_release_has() -> None:
    descriptors = list_engines(descriptor_path())
    assert [(d.engine_id, d.version) for d in descriptors] == [
        ("minimal", "0.1.0"),
        ("minimal", "0.2.0"),
        ("minimal", "0.3.0"),
        ("minimal", "0.4.0"),
        ("minimal", "0.5.0"),
        ("engine_a.opencode", "0.1.0"),
    ]
    assert __version__ == "0.5.0"


def test_the_descriptor_says_what_m07_phase_3_says_it_says() -> None:
    """``minimal@0.5.0``: M07 *The minimal engine (phase 3)* "supplies every optional event", so
    all four are declared; ``supported_settings`` is ``["git", "memory.conversation",
    "reasoning_strategy"]``; ``needs_workspace`` and ``needs_git_checkout`` true ("may use"),
    ``can_resume`` true."""
    minimal = _current()
    assert minimal.optional_events == OPTIONAL_EVENTS
    assert minimal.optional_events == frozenset(
        {
            "run.llm_call.completed",
            "run.progress.reported",
            "run.tool_call.started",
            "run.tool_call.completed",
        }
    )
    assert minimal.optional_events <= OPTIONAL_EVENTS
    assert minimal.can_resume is True
    assert minimal.supported_settings == frozenset(
        {"git", "memory.conversation", "reasoning_strategy"}
    )
    assert minimal.supported_provider_protocols == frozenset(
        {"openai_chat", "anthropic_messages", "gemini"}
    )
    assert minimal.needs_workspace is True
    assert minimal.needs_git_checkout is True


def test_minimal_0_1_0_is_kept_unchanged_for_the_agents_that_pin_it() -> None:
    """Rule 10: published agents pin engine versions, so S7's descriptor is not edited in place."""
    old = get_engine(list_engines(descriptor_path()), "minimal", "0.1.0")
    assert old.optional_events == frozenset({"run.llm_call.completed"})
    assert old.supported_settings == frozenset()
    assert old.needs_workspace is False
    assert old.needs_git_checkout is False


def test_minimal_0_2_0_is_kept_unchanged_for_the_agents_that_pin_it() -> None:
    """Rule 10, and M07: conversation memory is admitted only on ``0.3.0`` and later, so the
    slice 2 descriptor keeps ``["git"]`` and nothing else changes in it."""
    old = get_engine(list_engines(descriptor_path()), "minimal", "0.2.0")
    assert old.supported_settings == frozenset({"git"})
    assert old.optional_events == frozenset({"run.llm_call.completed", "run.tool_call.completed"})
    assert old.needs_workspace is True
    assert old.needs_git_checkout is True
    later = get_engine(list_engines(descriptor_path()), "minimal", "0.3.0")
    assert old.model_dump(exclude={"version", "supported_settings", "image_digest"}) == (
        later.model_dump(exclude={"version", "supported_settings", "image_digest"})
    )


def test_minimal_0_3_0_is_kept_unchanged_for_the_agents_that_pin_it() -> None:
    """Rule 10: ``0.4.0`` changes the optional events, so it is a new version, and S34's
    descriptor stays as it was; the two differ in the optional events and nothing else."""
    old = get_engine(list_engines(descriptor_path()), "minimal", "0.3.0")
    assert old.optional_events == frozenset({"run.llm_call.completed", "run.tool_call.completed"})
    assert old.supported_settings == frozenset({"git", "memory.conversation"})
    later = get_engine(list_engines(descriptor_path()), "minimal", "0.4.0")
    assert old.model_dump(exclude={"version", "optional_events", "image_digest"}) == (
        later.model_dump(exclude={"version", "optional_events", "image_digest"})
    )


def test_minimal_0_4_0_is_kept_unchanged_for_the_agents_that_pin_it() -> None:
    """Rule 10: ``0.5.0`` adds ``reasoning_strategy`` to the supported settings, so it is a new
    version, and ``0.4.0`` keeps the two it declared; the two differ in that and nothing else."""
    old = get_engine(list_engines(descriptor_path()), "minimal", "0.4.0")
    assert old.supported_settings == frozenset({"git", "memory.conversation"})
    current = _current()
    assert current.version == "0.5.0"
    assert current.supported_settings == old.supported_settings | {"reasoning_strategy"}
    assert old.model_dump(exclude={"version", "supported_settings", "image_digest"}) == (
        current.model_dump(exclude={"version", "supported_settings", "image_digest"})
    )


def test_the_descriptor_does_not_declare_bedrock_or_anything_the_engine_cannot_speak() -> None:
    """Ruling S0-6: ``bedrock_converse`` waits for P3-5e's SigV4. An engine declaring a protocol
    it cannot speak lets an agent publish onto it and fail in a box instead of at publish."""
    minimal = _current()
    assert "bedrock_converse" not in minimal.supported_provider_protocols
    assert minimal.supported_provider_protocols <= SUPPORTED_PROTOCOLS


def test_the_shipped_descriptor_and_the_engines_own_are_the_same_but_for_the_digest() -> None:
    """Two places state this engine's contract, and they must not drift: one ships to readers and
    one is what the engine runs with."""
    shipped = _current()
    built = MinimalEngine.default_descriptor(version=shipped.version)
    assert built.model_dump(exclude={"image_digest"}) == shipped.model_dump(
        exclude={"image_digest"}
    )


def test_the_image_digest_is_either_a_real_digest_or_unmistakably_unset() -> None:
    """The images workflow writes the built image's digest in. Until it has, the field says so in
    a value no registry could resolve: a plausible 64 hex zeroes would be pulled, fail far from
    here, and read as a registry problem."""
    for descriptor in list_engines(descriptor_path()):
        digest = descriptor.image_digest
        if digest == IMAGE_DIGEST_UNSET:
            assert "unset" in digest
            continue
        algorithm, _, hex_digits = digest.partition(":")
        assert algorithm == "sha256"
        assert len(hex_digits) == 64 and all(c in "0123456789abcdef" for c in hex_digits)


def test_get_engine_finds_the_minimal_engine_and_refuses_an_unknown_one() -> None:
    descriptors = list_engines(descriptor_path())
    assert get_engine(descriptors, "minimal", __version__).engine_id == "minimal"
    with pytest.raises(ApiError) as raised:
        get_engine(descriptors, "engine_a.some_cli", "1")
    assert raised.value.code == "engine.not_found"


def test_the_descriptor_env_var_points_a_reader_outside_a_box_at_another_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ruling S0-7: the orchestrator reads the release's file from ``OAF_ENGINES_DESCRIPTOR``."""
    elsewhere = tmp_path / "release" / "engines.json"
    elsewhere.parent.mkdir()
    elsewhere.write_text(
        json.dumps(
            {
                "engines": [
                    {
                        "engine_id": "minimal",
                        "version": "9.9.9",
                        "image_digest": "sha256:" + "ab" * 32,
                    }
                ]
            }
        ),
        "utf-8",
    )
    monkeypatch.setenv(DESCRIPTOR_ENV, str(elsewhere))
    assert descriptor_path() == elsewhere
    assert descriptor_path({DESCRIPTOR_ENV: str(elsewhere)}) == elsewhere
    assert list_engines(descriptor_path())[0].version == "9.9.9"
    # And the box is not moved by it: a box runs the engine in its own image, so an environment
    # it merely inherited cannot change which descriptor it reads.
    assert packaged_descriptor_path() != elsewhere
    assert __version__ in {d.version for d in list_engines(packaged_descriptor_path())}


def test_the_file_on_disk_is_the_shape_the_kernel_validates() -> None:
    """Read as bytes and validated, so a hand-edit that is valid JSON but not a descriptor file —
    a duplicate id and version, an optional event that is not optional — fails here."""
    raw = descriptor_path().read_text("utf-8")
    assert EngineDescriptorFile.model_validate(json.loads(raw)).engines


def test_the_descriptor_declares_only_optional_events_the_engine_can_supply() -> None:
    """A descriptor may declare less than the engine can send, and the engine honours the
    descriptor. It must not declare *more*: an optional event an engine cannot produce is a
    promise to the run page that nothing will keep."""
    for shipped in list_engines(descriptor_path()):
        assert shipped.optional_events <= SUPPLIED_OPTIONAL_EVENTS
    assert SUPPLIED_OPTIONAL_EVENTS <= OPTIONAL_EVENTS


def test_engine_a_opencode_0_1_0_declares_only_what_a_test_drives() -> None:
    """``engine_a.opencode@0.1.0`` (oaf-engines#21): a new engine id with its own entry, the four
    optional events the CLI-agnostic half supplies (all four driven in one run of this engine by
    ``tests/conformance/test_engine_a_conformance.py``),
    ``can_resume`` false (the CLI's session is under ``HOME``, outside the workspace M10
    snapshots), a workspace and no git checkout (phase 6), no agent settings, and **one** provider
    protocol: the CLI reaches the model through the step gate as an OpenAI-compatible provider, and
    ``tests/engine_a/test_adapter.py`` drives a whole run on it. It matches the engine's own
    descriptor."""
    from oaf_engines.engine_a import ENGINE_ID, ENGINE_VERSION, EngineA

    shipped = get_engine(list_engines(descriptor_path()), ENGINE_ID, ENGINE_VERSION)
    assert shipped.optional_events == frozenset(
        {
            "run.llm_call.completed",
            "run.progress.reported",
            "run.tool_call.started",
            "run.tool_call.completed",
        }
    )
    assert shipped.can_resume is False
    assert shipped.supported_settings == frozenset()
    assert shipped.supported_provider_protocols == frozenset({"openai_chat"})
    assert shipped.needs_workspace is True and shipped.needs_git_checkout is False
    assert shipped.image_digest == IMAGE_DIGEST_UNSET
    assert shipped == EngineA.default_descriptor()


def test_retiring_the_vendor_cli_engine_changed_no_other_engine_that_was_shipped() -> None:
    """oaf-engines#21, 14 Dec 2026: ``engine_a.claude_code`` is retired and replaced, and that is
    the **only** contract this change breaks. Every other entry this release already had keeps the
    contract it pinned, so each is asserted whole, field by field, against the values recorded
    before the swap — a one-line edit in the wrong JSON object would otherwise change an engine
    nobody meant to touch, and no run would notice until a box started.

    The retirement itself is asserted rather than assumed: the id must be absent. A test that only
    checked the surviving rows would pass just as happily with both ids shipped, which is the
    design this change replaced."""
    shipped = {(d.engine_id, d.version): d for d in list_engines(descriptor_path())}
    before: dict[tuple[str, str], tuple[frozenset[str], bool, frozenset[str], bool, bool]] = {
        ("minimal", "0.1.0"): (
            frozenset({"run.llm_call.completed"}),
            True,
            frozenset(),
            False,
            False,
        ),
        ("minimal", "0.2.0"): (
            frozenset({"run.llm_call.completed", "run.tool_call.completed"}),
            True,
            frozenset({"git"}),
            True,
            True,
        ),
        ("minimal", "0.3.0"): (
            frozenset({"run.llm_call.completed", "run.tool_call.completed"}),
            True,
            frozenset({"git", "memory.conversation"}),
            True,
            True,
        ),
        ("minimal", "0.4.0"): (
            OPTIONAL_EVENTS,
            True,
            frozenset({"git", "memory.conversation"}),
            True,
            True,
        ),
        ("minimal", "0.5.0"): (
            OPTIONAL_EVENTS,
            True,
            frozenset({"git", "memory.conversation", "reasoning_strategy"}),
            True,
            True,
        ),
        ("engine_a.opencode", "0.1.0"): (OPTIONAL_EVENTS, False, frozenset(), True, False),
    }
    assert ("engine_a.claude_code", "0.1.0") not in shipped
    assert not [key for key in shipped if key[0] == "engine_a.claude_code"]
    for key, (events, resumes, settings, workspace, checkout) in before.items():
        descriptor = shipped[key]
        assert descriptor.optional_events == events, key
        assert descriptor.can_resume is resumes, key
        assert descriptor.supported_settings == settings, key
        assert descriptor.needs_workspace is workspace, key
        assert descriptor.needs_git_checkout is checkout, key
    assert shipped[("minimal", "0.5.0")].supported_provider_protocols == frozenset(
        {"openai_chat", "anthropic_messages", "gemini"}
    )
    assert shipped[("engine_a.opencode", "0.1.0")].supported_provider_protocols == frozenset(
        {"openai_chat"}
    )
    # And the default engine is still the minimal one: the coding engine is an id of its own, never
    # a version of an engine something already points at.
    assert __version__ == "0.5.0" and ("minimal", __version__) in shipped


def test_every_engine_this_image_ships_reads_the_kernels_spec_revision() -> None:
    """oaf-orchestrator#52: M9 writes a run's spec at the revision its engine's descriptor names,
    so a descriptor that says less than the image reads would cost it fields it needs (the route's
    provider kind), and one that says more would hand an older image fields it refuses. Every
    entry of this file names this image, which is built on this kernel."""
    from oaf_kernel.contracts.m07_engines import ENGINE_SPEC_VERSION

    from oaf_engines.acp.settings import installed_tool

    shipped = list(list_engines(descriptor_path()))
    assert shipped
    assert {d.spec_version for d in shipped} == {ENGINE_SPEC_VERSION}
    assert MinimalEngine.default_descriptor().spec_version == ENGINE_SPEC_VERSION
    tool = installed_tool()
    if tool is not None:
        assert tool.descriptor().spec_version == ENGINE_SPEC_VERSION
