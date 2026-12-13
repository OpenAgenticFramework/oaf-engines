# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Engine A: the first coding-agent CLI of design 6.6, run in the box and pointed at the broker.

The CLI-agnostic half of it is ``oaf_engines.coding``; this package is the per-CLI half
(``engine_a.adapter`` names the seam).
"""

from oaf_engines.engine_a.adapter import ENGINE_ID, ENGINE_VERSION, EngineA

__all__ = ["ENGINE_ID", "ENGINE_VERSION", "EngineA"]
