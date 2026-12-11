# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``oaf_engines``: M7's engine plug-ins and the box harness that runs them."""

import os
from collections.abc import Mapping
from functools import cache
from pathlib import Path

__all__ = [
    "DESCRIPTOR_ENV",
    "__version__",
    "descriptor_path",
    "packaged_descriptor_path",
]


@cache
def _version() -> str:
    from importlib import metadata

    try:
        return metadata.version("oaf-engines")
    except metadata.PackageNotFoundError:  # pragma: no cover - a source tree with nothing installed
        return "0.0.0"


def __getattr__(name: str) -> str:
    # ``__version__`` is looked up when first asked for: reading the installed metadata costs a
    # box's PID 1 and its reaper tens of milliseconds each, and neither of them uses it.
    if name == "__version__":
        return _version()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


#: Where a reader is told to find this release's descriptor file (ruling S0-7). The orchestrator
#: reads it from here, set by the compose generator; the box's own harness falls back to the copy
#: shipped in this package.
DESCRIPTOR_ENV = "OAF_ENGINES_DESCRIPTOR"


def packaged_descriptor_path() -> Path:
    """This release's own descriptor file, as shipped in the package.

    The file is **package data** (``oaf_engines/descriptors/engines.json``) rather than a path at
    the repository root, so that it is importable without engine code in every install form — a
    wheel, the box image and an editable checkout alike. M07 section 1 asks for exactly that, and a
    root-level data file is in none of the three.

    **This is what the box reads**, and it deliberately ignores ``OAF_ENGINES_DESCRIPTOR``: a box
    runs the engine that is in its own image, so a path from the environment can only make the
    answer wrong. The compose generator sets that variable for the orchestrator (ruling S0-7), and
    an environment is inherited more widely than it is aimed.
    """
    from importlib import resources

    return Path(str(resources.files("oaf_engines").joinpath("descriptors", "engines.json")))


def descriptor_path(env: Mapping[str, str] | None = None) -> Path:
    """The release's descriptor file for a reader **outside** a box.

    ``OAF_ENGINES_DESCRIPTOR`` if it is set, else this release's packaged copy. Ruling S0-7: the
    orchestrator is given the path in that variable by the compose generator. ``env`` is an
    argument so a caller names the environment it means rather than reaching for the process's.
    """
    named = (env if env is not None else os.environ).get(DESCRIPTOR_ENV)
    return Path(named) if named else packaged_descriptor_path()
