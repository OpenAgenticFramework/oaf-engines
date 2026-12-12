# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``EngineA``: the first coding-agent CLI of design 6.6, run in the box and pointed at the broker.

**This module is the thin half.** Everything a coding-CLI engine does that is not about *this* CLI
lives in ``oaf_engines.coding`` — the step gate, the platform toolset, the toolset's stdio server
and the adapter itself (``coding.adapter.CodingCliEngine``, whose docstring is the one that
describes a run). What is particular to this CLI is in two modules, and nothing else:

======================  ======================================================================
``engine_a.cli``        the command, its arguments and settings, the login settings it must
                        never see, its tool-server file, and where it must say its key came
                        from (``ClaudeCodeCli`` is the object the base engine is given)
``engine_a.stream_map`` its ``stream-json`` lines as the base's stream items
======================  ======================================================================

What stays here is what makes this engine *this* engine: the slug, the version, the provider
protocols its runs may use, the optional events P3-6a measured it supplying, and the descriptor
``descriptors/engines.json`` ships. A second coding CLI is a module pair like the two above and a
class like this one; it copies no gate, no toolset and no adapter.

**Measured by P3-6a** (M07 OQ 1, ``measurements/``). The descriptor declares the optional events the
engine supplies (``SUPPLIED_OPTIONAL_EVENTS``) and ``can_resume: false``: the CLI keeps its session
under ``HOME``, outside the workspace M10 snapshots, so a fresh box has nothing to continue, and
the CLI does not refuse a damaged or edited transcript, so carrying one would need a check the
engine holds outside the box. A waiting run keeps its box (M09 *Waiting*).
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
from oaf_engines.engine_a.cli import EXPECTED_KEY_SOURCE, ClaudeCodeCli, launch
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

#: The slug of the first CLI of design 6.6, fixed here (M07 section 1: ``engine_a.<cli>``).
ENGINE_ID = "engine_a.claude_code"
ENGINE_VERSION = "0.1.0"

#: Provider API keys over the provider's own protocol. The step gate can serve more than one
#: protocol (``coding.protocols``), but this CLI speaks the Anthropic one and is pinned to it:
#: Bedrock is an API credential too, but the broker cannot sign SigV4 until P3-5e (ruling S0-6,
#: the same reason the minimal engine leaves it out); Vertex has no injection kind (phase 3
#: Gaps 6). A run on either is refused with ``engine.provider_unsupported`` at publish and again
#: in the adapter.
SUPPORTED_PROTOCOLS: frozenset[ProviderProtocol] = frozenset({"anthropic_messages"})

#: What the engine supplies, measured by P3-6a (M07 OQ 1; ``measurements/engine_a_events.py``):
#: ``run.llm_call.completed`` for every model call whose answer passed through the step gate,
#: ``run.progress.reported`` from the toolset's ``report_progress``, and ``run.tool_call.*`` for the
#: agent's pinned tools, which run through the toolset. The CLI's own tools (shell, file edits)
#: have no platform tool id or schema version, which those events carry, so they stay log lines.
SUPPLIED_OPTIONAL_EVENTS: frozenset[str] = frozenset(
    {
        "run.llm_call.completed",
        "run.progress.reported",
        "run.tool_call.started",
        "run.tool_call.completed",
    }
)


def _new_workdir() -> Path:
    """This engine's scratch directory, named after it: the phase 3 exit test and the live test
    look for ``/tmp/oaf-engine-a-*``."""
    return new_workdir("oaf-engine-a-")


class EngineA(CodingCliEngine):
    """M07's ``Engine`` for the first coding CLI: ``CodingCliEngine`` with this CLI's half of the
    seam (``ClaudeCodeCli``) and this engine's descriptor. See the module docstring."""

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
            cli=ClaudeCodeCli(launcher=launcher, python=python),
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
        """What ``descriptors/engines.json`` ships for ``engine_a.claude_code@0.1.0``: the optional
        events and ``can_resume: false`` as P3-6a measured them (module docstring); a workspace and
        no git checkout (git workspaces are phase 6); no agent settings."""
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
