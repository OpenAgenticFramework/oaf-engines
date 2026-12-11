# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The box side of the M07 interface: the run spec, the event sink, the input source, ``main()``.

The names below are imported when first used, not with the package: PID 1 and the reaper import
``oaf_engines.harness.entry`` and ``oaf_engines.harness.reaper``, which import this package first,
and loading the kernel contracts there cost seconds on every box start on a one-CPU box.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from oaf_engines.harness.inputs import HarnessInputSource
    from oaf_engines.harness.sink import HarnessEventSink, OneShotInputSource
    from oaf_engines.harness.spec import SpecUnavailable, load_spec

__all__ = [
    "HarnessEventSink",
    "HarnessInputSource",
    "OneShotInputSource",
    "SpecUnavailable",
    "load_spec",
]

_HOMES = {
    "HarnessEventSink": "oaf_engines.harness.sink",
    "HarnessInputSource": "oaf_engines.harness.inputs",
    "OneShotInputSource": "oaf_engines.harness.sink",
    "SpecUnavailable": "oaf_engines.harness.spec",
    "load_spec": "oaf_engines.harness.spec",
}


def __getattr__(name: str) -> Any:
    home = _HOMES.get(name)
    if home is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(home), name)
