# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``AcpEngine``: the base coding engine (``coding.adapter.CodingCliEngine``) running the ACP tool
its image carries.

Nothing here is about a run: the step gate, the toolset, the refusals, the outcome and the repair
turn are the base's, unchanged. What this adds is the seam (``acp.cli.AcpCli``) and a descriptor
read from the tool's settings file: engine id ``engine_a.<tool>``, the tool's pinned version, the
one protocol the file names, and the same four optional events and ``can_resume: false`` as
``engine_a.opencode``, for the same reasons (its module docstring).
"""

import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import httpx
from oaf_kernel.contracts.m07_engines import EngineDescriptor

from oaf_engines.acp.cli import AcpCli
from oaf_engines.acp.client import open_acp
from oaf_engines.acp.settings import AcpTool, installed_tool
from oaf_engines.coding.adapter import CodingCliEngine, WorkdirFactory, new_workdir
from oaf_engines.coding.toolset import PlatformFactory, box_platform
from oaf_engines.minimal.engine import IMAGE_DIGEST_UNSET

__all__ = ["NO_TOOL", "AcpEngine"]

NO_TOOL = "no coding tool is installed in this image"


class AcpEngine(CodingCliEngine):
    """M07's ``Engine`` for the ACP tool ``tool`` (default: the one installed in this image)."""

    def __init__(
        self,
        *,
        tool: AcpTool | None = None,
        descriptor: EngineDescriptor | None = None,
        opener: Callable[..., Any] = open_acp,
        platform_factory: PlatformFactory = box_platform,
        gate_transport: httpx.AsyncBaseTransport | None = None,
        workdir_factory: WorkdirFactory | None = None,
        box_env: Mapping[str, str] | None = None,
        python: str = sys.executable,
        **minimal: Any,
    ) -> None:
        tool = tool if tool is not None else installed_tool()
        if tool is None:
            raise ValueError(NO_TOOL)
        self.tool = tool
        prefix = f"oaf-{tool.name}-"

        def _new_workdir() -> Path:
            return new_workdir(prefix)

        super().__init__(
            cli=AcpCli(tool, python=python, opener=opener),
            descriptor=descriptor or self.default_descriptor(tool=tool),
            platform_factory=platform_factory,
            gate_transport=gate_transport,
            workdir_factory=workdir_factory or _new_workdir,
            box_env=box_env,
            **minimal,
        )

    @classmethod
    def default_descriptor(
        cls,
        *,
        tool: AcpTool | None = None,
        version: str | None = None,
        image_digest: str = IMAGE_DIGEST_UNSET,
        optional_events: frozenset[str] | None = None,
        can_resume: bool = False,
    ) -> EngineDescriptor:
        """What an image carrying ``tool`` (default: the installed one) declares
        (``AcpTool.descriptor``), with any of the base's fields overridden."""
        tool = tool if tool is not None else installed_tool()
        if tool is None:
            raise ValueError(NO_TOOL)
        update: dict[str, Any] = {"image_digest": image_digest, "can_resume": can_resume}
        if version is not None:
            update["version"] = version
        if optional_events is not None:
            update["optional_events"] = optional_events
        return tool.descriptor().model_copy(update=update)
