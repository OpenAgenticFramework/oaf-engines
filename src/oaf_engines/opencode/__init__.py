# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``engine_a.opencode``: the open coding engine of design 6.6, pointed at the broker.

The CLI-agnostic half of it is ``oaf_engines.coding``, shared with the first coding engine; this
package is the per-CLI half (``opencode.adapter`` names the seam). The CLI is MIT-licensed, so its
box image is public and anyone who installs the platform can run it with their own provider key.
"""

from oaf_engines.opencode.adapter import ENGINE_ID, ENGINE_VERSION, EngineOpencode

__all__ = ["ENGINE_ID", "ENGINE_VERSION", "EngineOpencode"]
