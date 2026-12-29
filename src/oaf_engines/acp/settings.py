# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The settings file of one ACP coding tool, and the tool installed in this image.

A tool is data, not code: its package and pinned version, the command that starts it in ACP mode,
the environment and ``HOME`` files that point it at the step gate, the permission kinds it may be
granted, the workspace paths that would let a repository reconfigure it (refused), and the login
files that must never be in its image.

**Placeholders.** ``env`` values and ``home_files`` contents may name ``{gate_url}``, ``{token}``,
``{model}``, ``{max_tokens}`` and ``{home}``, filled per session from the ``CliSession``.
``{max_tokens}`` is the most the gate lets one call ask for: the agent's own cap, or the file's
``output_ceiling`` when it declares none. A tool
whose ACP adapter does not pass on the tool servers it is handed names the platform toolset in its
own config with ``{toolset_command}`` and ``{toolset_args}``; both are filled as JSON (a string and
a list), so they are written without quotes. Any other ``{name}`` is refused when the file is
loaded, so a typo cannot reach a tool as a literal.

**The engine id** is ``engine_a.<name>`` with ``-`` as ``_``, and its version is the tool's pinned
version, so an image is named by the tool it carries.
"""

import json
import os
import re
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import yaml
from oaf_kernel.contracts.m07_engines import ENGINE_SPEC_VERSION, EngineDescriptor
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from oaf_engines.coding.cli import DEFAULT_OUTPUT_CEILING, CliSession

__all__ = [
    "PLACEHOLDERS",
    "TOOL_ENV",
    "AcpTool",
    "CheckWrite",
    "installed_tool",
    "known_tool_path",
    "known_tools",
    "load_tool",
]

#: The path of the settings file of the tool installed in this image. Unset: no tool.
TOOL_ENV = "OAF_CODING_TOOL"

#: The names a value may use, filled from the session.
PLACEHOLDERS: frozenset[str] = frozenset(
    {"gate_url", "token", "model", "max_tokens", "home", "toolset_command", "toolset_args"}
)

_PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_TOOLS_DIR = Path(__file__).parent / "tools"


def _unknown_placeholders(text: str) -> set[str]:
    return {name for name in _PLACEHOLDER.findall(text) if name not in PLACEHOLDERS}


class CheckWrite(BaseModel):
    """How the tool writes a file, for ``--check-coding-tool``: its write tool's name and the
    arguments that take the path and the content."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tool: str = Field(min_length=1)
    path_arg: str = Field(min_length=1)
    content_arg: str = Field(min_length=1)


class AcpTool(BaseModel):
    """One ACP coding tool, as its settings file describes it. See the module docstring."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z][a-z0-9-]{1,40}$")
    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    package: str = Field(min_length=1)
    platform_package: str | None = None
    command: tuple[str, ...] = Field(min_length=1)
    version_command: tuple[str, ...] = Field(min_length=1)
    protocol: Literal["openai_chat", "anthropic_messages"]
    env: dict[str, str]
    home_files: dict[str, str] = Field(default_factory=dict)
    allow_kinds: frozenset[str]
    refuse_paths: tuple[str, ...] = ()
    login_paths: tuple[str, ...] = ()
    #: Where under HOME the tool keeps its sessions: kept for the repair turn, which loads the
    #: session in a new process. A tool naming none cannot be repaired.
    session_paths: tuple[str, ...] = ()
    licence: str = Field(min_length=1)
    #: What the gate bounds one call to when the agent declares no cap of its own. A tool whose
    #: own ceiling is lower states it here; the default is the platform's
    #: (``coding.cli.DEFAULT_OUTPUT_CEILING``), not a reading of any tool's internals.
    output_ceiling: int = Field(default=DEFAULT_OUTPUT_CEILING, gt=0)
    #: How the tool writes a file; ``--check-coding-tool`` needs it.
    check_write: CheckWrite | None = None

    @field_validator("env")
    @classmethod
    def _env_placeholders(cls, value: dict[str, str]) -> dict[str, str]:
        for key, text in value.items():
            unknown = _unknown_placeholders(text)
            if unknown:
                raise ValueError(f"{key} names unknown placeholders: {', '.join(sorted(unknown))}")
        return value

    @field_validator("home_files")
    @classmethod
    def _home_files(cls, value: dict[str, str]) -> dict[str, str]:
        for path, text in value.items():
            _relative(path)
            unknown = _unknown_placeholders(text)
            if unknown:
                raise ValueError(f"{path} names unknown placeholders: {', '.join(sorted(unknown))}")
        return value

    @field_validator("refuse_paths", "login_paths", "session_paths")
    @classmethod
    def _paths(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for path in value:
            _relative(path)
        return value

    @property
    def engine_id(self) -> str:
        return "engine_a." + self.name.replace("-", "_")

    def descriptor(self, *, image_digest: str | None = None) -> EngineDescriptor:
        """What an image carrying this tool declares: ``EngineA``'s four optional events, no
        resume, no settings, the one protocol this file names, a workspace and no git checkout."""
        from oaf_engines.engine_a.adapter import SUPPLIED_OPTIONAL_EVENTS
        from oaf_engines.minimal.engine import IMAGE_DIGEST_UNSET

        return EngineDescriptor(
            engine_id=self.engine_id,
            version=self.version,
            image_digest=image_digest or IMAGE_DIGEST_UNSET,
            optional_events=SUPPLIED_OPTIONAL_EVENTS,
            can_resume=False,
            supported_settings=frozenset(),
            supported_provider_protocols=frozenset({self.protocol}),
            needs_workspace=True,
            needs_git_checkout=False,
            # oaf-orchestrator#52: the spec revision this image reads, which is its kernel's.
            spec_version=ENGINE_SPEC_VERSION,
        )

    def render(
        self, session: CliSession, toolset: Mapping[str, Any] | None = None
    ) -> tuple[dict[str, str], dict[str, str]]:
        """``env`` and ``home_files`` with the session's values in place of the placeholders.
        ``toolset`` is the platform toolset's tool server; ``ValueError`` when the file names it
        and there is none, because the tool would run without a way to save its work."""
        values = {
            "gate_url": session.gate_url,
            "token": session.cli_token.get_secret_value(),
            "model": session.model,
            "max_tokens": str(
                self.output_ceiling if session.max_tokens is None else session.max_tokens
            ),
            "home": str(session.home),
        }
        if toolset is not None:
            values["toolset_command"] = json.dumps(toolset["command"])
            values["toolset_args"] = json.dumps(toolset["args"])

        def value(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in values:
                raise ValueError(f"{self.name} needs the platform toolset, and there is none")
            return values[name]

        def fill(text: str) -> str:
            return _PLACEHOLDER.sub(value, text)

        return (
            {key: fill(text) for key, text in self.env.items()},
            {path: fill(text) for path, text in self.home_files.items()},
        )


def _relative(path: str) -> None:
    pure = PurePosixPath(path)
    if not path or pure.is_absolute() or ".." in pure.parts:
        raise ValueError(f"{path!r} must be a relative path inside the directory")


def load_tool(path: Path) -> AcpTool:
    """The tool a settings file describes. ``ValueError`` names the field that is wrong."""
    try:
        data = yaml.safe_load(path.read_text("utf-8"))
    except (OSError, yaml.YAMLError) as err:
        raise ValueError(f"cannot read the coding tool settings {path}: {err}") from err
    if not isinstance(data, dict):
        raise ValueError(f"the coding tool settings {path} are not a mapping")
    try:
        return AcpTool.model_validate(data)
    except ValidationError as err:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in err.errors()
        )
        raise ValueError(f"the coding tool settings {path} are not valid: {problems}") from err


def known_tools() -> list[str]:
    """The tools this package carries a settings file for, by name."""
    return sorted(p.stem for p in _TOOLS_DIR.glob("*.yaml"))


def known_tool_path(name: str) -> Path:
    """The settings file of a known tool. ``KeyError`` for a name this package does not know."""
    if name not in known_tools():
        raise KeyError(name)
    return _TOOLS_DIR / f"{name}.yaml"


def installed_tool() -> AcpTool | None:
    """The tool installed in this image (``TOOL_ENV``), or ``None`` when there is none."""
    path = os.environ.get(TOOL_ENV)
    if not path:
        return None
    return load_tool(Path(path))
