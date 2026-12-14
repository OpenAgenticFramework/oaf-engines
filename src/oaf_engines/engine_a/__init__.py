# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``engine_a.opencode``: the open coding engine of design 6.6, pointed at the broker.

The CLI-agnostic half of it is ``oaf_engines.coding``; this package is the per-CLI half
(``engine_a.adapter`` names the seam). The CLI is MIT-licensed, so engine A's image is public and
anyone who installs the platform can run it with their own provider key.

This package held the vendor CLI until 14 Dec 2026. Engine A ships **one** coding CLI, and it is
now opencode (oaf-engines#21); the split into a shared and a per-CLI half is what made the swap two
modules and a class rather than a second engine.
"""

from oaf_engines.engine_a.adapter import ENGINE_ID, ENGINE_VERSION, EngineA

__all__ = ["ENGINE_ID", "ENGINE_VERSION", "EngineA"]
