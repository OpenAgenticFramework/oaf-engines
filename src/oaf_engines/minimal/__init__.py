# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The minimal engine: the platform's own loop over any configured provider."""

from oaf_engines.minimal.engine import ENGINE_ID, MinimalEngine
from oaf_engines.minimal.provider import ProtocolUnresolved

__all__ = ["ENGINE_ID", "MinimalEngine", "ProtocolUnresolved"]
