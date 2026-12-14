# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``EngineA``: the open coding engine of design 6.6, in the box and pointed at the broker.

**This module is the thin half, and the point of the exercise.** Everything a coding-CLI engine
does that is not about *this* CLI lives in ``oaf_engines.coding`` — the step gate, the platform
toolset, the toolset's stdio server and the adapter itself
(``coding.adapter.CodingCliEngine``, whose docstring is the one that describes a run). What is
particular to this CLI is in two modules, and nothing else:

======================  ======================================================================
``engine_a.cli``        the command, its arguments, the one configuration document it is given
                        (``OPENCODE_CONFIG_CONTENT``), the login state it must never see, and
                        its tool server (``OpencodeCli`` is the object the base engine is given)
``engine_a.stream_map`` its ``--format json`` lines as the base's stream items
======================  ======================================================================

What stays here is what makes this engine *this* engine: the slug, the version, the provider
protocols its runs may use, the optional events it supplies, and the descriptor
``descriptors/engines.json`` ships. No gate, no toolset and no adapter were copied to add it.

**This id replaces ``engine_a.claude_code``, which is retired** (oaf-engines#21, decision of
14 Dec 2026). Engine A ships one coding CLI in one image and that CLI is now opencode, so the
retired id resolves to no engine and an agent published against it no longer starts. That is a
deliberate break and the only one in this change: an earlier design kept both ids and shipped two
images, and shipping the vendor CLI is what it was written around. ``minimal`` stays the default
engine, so nothing that did not name a coding engine is affected.

**Its runs speak ``openai_chat`` and only that.** The CLI reaches the model through the step gate as
an OpenAI-compatible provider, so the gate serves it on that protocol's path
(``/v1/chat/completions``) with that protocol's rules, and the descriptor declares the one protocol
a test drives end to end (``tests/engine_a/test_adapter.py``, and the whole M07 suite in
``tests/conformance/test_engine_a_conformance.py``). A run routed to a provider speaking anything
else is ``engine.provider_unsupported`` before the CLI starts.

``can_resume`` is ``false``, for the reason the retired CLI's was: the CLI keeps its session
under ``HOME``, outside the workspace M10 snapshots, so a fresh box has nothing to continue. A
waiting run keeps its box (M09 *Waiting*).
"""

import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
from oaf_kernel.contracts.m07_engines import EngineDescriptor
from oaf_kernel.providers import ProviderProtocol

from oaf_engines.coding.adapter import (
    MAX_ARTIFACT_BYTES,
    CodingCliEngine,
    WorkdirFactory,
    new_workdir,
)
from oaf_engines.coding.cli import CliLauncher
from oaf_engines.coding.toolset import PlatformFactory, box_platform
from oaf_engines.engine_a.cli import EXPECTED_KEY_SOURCE, OpencodeCli, launch
from oaf_engines.minimal.engine import IMAGE_DIGEST_UNSET

__all__ = [
    "ENGINE_ID",
    "ENGINE_VERSION",
    "EXPECTED_KEY_SOURCE",
    "MAX_ARTIFACT_BYTES",
    "SUPPLIED_OPTIONAL_EVENTS",
    "SUPPORTED_PROTOCOLS",
    "EngineA",
]

#: The slug of the first open coding CLI of design 6.6 (M07 section 1: ``engine_a.<cli>``).
ENGINE_ID = "engine_a.opencode"
ENGINE_VERSION = "0.1.0"

#: Provider API keys over the OpenAI chat protocol, which is what this CLI speaks to the gate as an
#: OpenAI-compatible provider, and the only protocol a test exercises for it (oaf-engines#21). The
#: gate can serve more than one (``coding.protocols``); declaring one the engine's own runs never
#: drive would let an agent publish onto it and fail in a box instead of at publish.
SUPPORTED_PROTOCOLS: frozenset[ProviderProtocol] = frozenset({"openai_chat"})

#: What the engine supplies. All four come from the CLI-agnostic half, and all four are driven in
#: one run of **this** engine, by ``test_this_engine_supplies_every_optional_event_its_descriptor``
#: ``_declares`` in ``tests/conformance/test_engine_a_conformance.py``:
#: ``run.llm_call.completed`` for every model call whose answer passed through the step gate,
#: ``run.progress.reported`` from the toolset's ``report_progress``, and ``run.tool_call.*`` for the
#: agent's pinned tools, which run through the toolset into M09's ledger. The CLI's own tools
#: (shell, file edits) have no platform tool id or schema version, which those events carry, so
#: they stay log lines.
SUPPLIED_OPTIONAL_EVENTS: frozenset[str] = frozenset(
    {
        "run.llm_call.completed",
        "run.progress.reported",
        "run.tool_call.started",
        "run.tool_call.completed",
    }
)


def _new_workdir() -> Path:
    """This engine's scratch directory, named after it, so a box holding one of each engine's
    leftovers says which is which."""
    return new_workdir("oaf-opencode-")


class EngineA(CodingCliEngine):
    """M07's ``Engine`` for opencode: ``CodingCliEngine`` with this CLI's half of the seam
    (``OpencodeCli``) and this engine's descriptor. See the module docstring."""

    def __init__(
        self,
        *,
        descriptor: EngineDescriptor | None = None,
        launcher: CliLauncher = launch,
        platform_factory: PlatformFactory = box_platform,
        gate_transport: httpx.AsyncBaseTransport | None = None,
        workdir_factory: WorkdirFactory = _new_workdir,
        box_env: Mapping[str, str] | None = None,
        python: str = sys.executable,
        **minimal: Any,
    ) -> None:
        super().__init__(
            cli=OpencodeCli(launcher=launcher, python=python),
            descriptor=descriptor or self.default_descriptor(),
            platform_factory=platform_factory,
            gate_transport=gate_transport,
            workdir_factory=workdir_factory,
            box_env=box_env,
            **minimal,
        )

    # --- the descriptor -------------------------------------------------------------------------

    @classmethod
    def default_descriptor(
        cls,
        *,
        version: str = ENGINE_VERSION,
        image_digest: str = IMAGE_DIGEST_UNSET,
        optional_events: frozenset[str] | None = None,
        can_resume: bool = False,
    ) -> EngineDescriptor:
        """What ``descriptors/engines.json`` ships for ``engine_a.opencode@0.1.0``: the four
        optional events the engine supplies and ``can_resume: false`` (module docstring); a
        workspace and no git checkout (git workspaces are phase 6); no agent settings."""
        return EngineDescriptor(
            engine_id=ENGINE_ID,
            version=version,
            image_digest=image_digest,
            optional_events=(
                SUPPLIED_OPTIONAL_EVENTS if optional_events is None else optional_events
            ),
            can_resume=can_resume,
            supported_settings=frozenset(),
            supported_provider_protocols=SUPPORTED_PROTOCOLS,
            needs_workspace=True,
            needs_git_checkout=False,
        )
