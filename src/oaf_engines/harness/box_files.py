# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Where the box's three files are, and nothing else.

A module of its own so the reaper (PID 1) can name the files without importing the run spec's
model: ``seal`` needs ``BOX_FILES`` and must stay light (``harness.entry``).
"""

from pathlib import Path

__all__ = ["BOX_FILES", "FENCING_FILE", "RUN_DIR", "RUN_TOKEN_FILE", "SPEC_FILE"]

#: The tmpfs directory M10 writes the box's three files into (P2-G4, S0-1).
RUN_DIR = Path("/run/oaf")
SPEC_FILE = "spec.json"
RUN_TOKEN_FILE = "run_token"
FENCING_FILE = "fencing"
#: The three files M10 writes, in the order it writes them.
BOX_FILES = (RUN_TOKEN_FILE, FENCING_FILE, SPEC_FILE)
