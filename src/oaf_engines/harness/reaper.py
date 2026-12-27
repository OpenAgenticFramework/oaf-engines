# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""PID 1 of an engine box once the harness has started: wait, pass on signals, exit with its status.

``oaf_engines.harness.seal.supervise`` starts the harness and then ``execve``s this module, with an
environment holding only ``seal.REAPER_ENV``. So PID 1 holds no credential, in its memory or in
``/proc/1/environ``, and stays dumpable for the workspace snapshot, which reads ``/proc/1/root/w``.

As PID 1 it also inherits every orphan in the box, so it reaps whatever exits, and only the
harness's own exit decides the box's status: its exit code, or 128 plus the signal that ended it.
``SIGTERM``, ``SIGINT``, ``SIGHUP`` and ``SIGQUIT`` are passed to the harness, which is how
``docker stop`` reaches it.
"""

import os
import signal
import sys
from collections.abc import Sequence
from types import FrameType

from oaf_engines.harness.seal import release

__all__ = ["FORWARDED", "reap"]

#: The signals passed on to the harness.
FORWARDED: tuple[signal.Signals, ...] = (
    signal.SIGTERM,
    signal.SIGINT,
    signal.SIGHUP,
    signal.SIGQUIT,
)


def _status(raw: int) -> int:
    code = os.waitstatus_to_exitcode(raw)
    return 128 - code if code < 0 else code


def reap(child: int, release_fd: int | None = None) -> int:
    """Wait for ``child``, reaping every other process that exits meanwhile; return its status.

    ``release_fd`` is the write end of the pipe the harness waits on (``seal.supervise``): it is
    written once the signal handlers are in place, so the harness starts only after PID 1 holds no
    token and passes on ``SIGTERM``."""

    def forward(signum: int, _: FrameType | None) -> None:
        try:
            os.kill(child, signum)
        except ProcessLookupError:
            pass

    for signum in FORWARDED:
        signal.signal(signum, forward)
    if release_fd is not None:
        try:
            release(release_fd)
        except OSError:
            # The harness is already gone; its status is still waited for below.
            pass
    while True:
        try:
            pid, raw = os.wait()
        except ChildProcessError:
            # No child left and the harness was never seen to exit: not this process's child.
            return 70
        if pid == child:
            return _status(raw)


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) not in (1, 2) or not all(arg.isdigit() for arg in args):
        print("oaf-engines: the reaper takes the harness's process id", file=sys.stderr)
        return 70
    return reap(int(args[0]), int(args[1]) if len(args) == 2 else None)


if __name__ == "__main__":  # pragma: no cover - started by seal.supervise
    raise SystemExit(main())
