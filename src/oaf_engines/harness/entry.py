# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The ``oaf-engine`` command, light enough for PID 1.

A box starts with no arguments, and then PID 1 does only one thing: start the harness as its
child and become the reaper (``seal.supervise``). It used to import all of ``harness.main`` first,
the kernel contracts and both engines, only to call ``supervise``; the worker then imported the
same tree again. On a one-CPU box that first import was seconds of every run's start. So this
module imports ``seal`` alone on that path, and hands any other command line to ``harness.main``,
which behaves exactly as before.
"""

import sys
from collections.abc import Sequence

__all__ = ["WORKER", "main"]

#: The harness, as the entry point's child; ``supervise`` appends the release pipe's flag.
WORKER = ("-m", "oaf_engines.harness.main", "--worker")


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        from oaf_engines.harness import seal

        # Does not return: PID 1 becomes the reaper, which holds no credential.
        seal.supervise([sys.executable, *WORKER])
    from oaf_engines.harness import main as harness

    return harness.main(args)


if __name__ == "__main__":  # pragma: no cover - the image runs the ``oaf-engine`` script
    raise SystemExit(main())
