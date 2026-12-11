# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``wait_for_spec()``: a bounded wait for the box's files before ``load_spec`` reads them.

M10 creates the container, starts it, and only then writes ``/run/oaf/{run_token, fencing,
spec.json}``: a tmpfs exists only once the container is running, so an archive put before the start
would land under the mount point and be hidden by it. The entry point therefore starts before its
files can exist, and reading them at once turned an ordinary start into ``EXIT_SOFTWARE`` whenever
the box won the race (oaf-engines#10, OpenAgenticFramework#246 G9). The runner also orders its own
side, so this is the half that makes the box correct whichever side is first.

What it waits for, and what it does not:

* **The broker token is asked first and never waited for.** The environment is fixed when the
  container starts; a box without ``OAF_BROKER_TOKEN`` will never have one.
* **The three files are waited for until each exists and is not empty**, polled every
  ``poll_s`` up to ``deadline_s``. If the deadline passes with any still missing, the wait raises
  ``SpecNotReady`` naming them, and the entry point exits ``EXIT_UNAVAILABLE`` — a runner that never
  delivered, which is a different fault from a spec that arrived broken.
* **Files are read only once they have been quiet.** A half-written token or fencing can still
  *validate* (four bytes of a token pass the length check; ``12`` read as ``1`` is a generation).
  So the three files' sizes and modification times must stay the same for ``quiet_s`` before they
  are read, and again just after the read: a read the files moved under, successful or not, is
  thrown away. This is a heuristic about a writer that stalls inside a file, and it is backed by
  the runner's own order: oaf-runner's ``_write_box_files`` writes each file to ``<name>.part``
  and renames it into place, ``spec.json`` last, and no prefix of a JSON object parses, so a spec
  that loads was written after the two token files were complete. Because that runner never shows
  a partial file, ``quiet_s`` is one poll (two looks that agree), not the half second it was when
  the runner extracted an archive into the directory: the half second was on every box's start.
* **A spec that was quiet and does not load is retried only while it changes again.** The refusal
  is final once the files have stayed the same for ``settle_s`` more: a malformed spec is reported
  in about that long, not after the whole deadline, and as what it is (``SpecUnavailable``,
  ``EXIT_SOFTWARE``).
* **Every path ends.** Files still missing at ``deadline_s`` raise ``SpecNotReady``. Files that
  are all present get until ``deadline_s + settle_s`` to be quiet and load; files that never stop
  changing are a delivery that never completed, and raise ``SpecNotReady`` too. Files that arrive
  whole just before the deadline are still read: the deadline bounds the waiting, not a complete
  delivery.

Every message names a file, a directory or a number of seconds, never a value read from a file.
"""

import asyncio
import os
import time
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path

from oaf_kernel.contracts.m07_engines import EngineRunSpec

from oaf_engines.harness.spec import (
    BOX_FILES,
    RUN_DIR,
    SpecUnavailable,
    broker_token_from,
    load_spec,
)

__all__ = [
    "READY_DEADLINE_S",
    "READY_POLL_S",
    "READY_QUIET_S",
    "READY_SETTLE_S",
    "SpecNotReady",
    "wait_for_spec",
]

#: How long the box waits for M10 to write its files. Generous against a busy daemon, and still
#: well under anything a person would read as a hung run.
READY_DEADLINE_S = 30.0
#: How often it looks.
READY_POLL_S = 0.1
#: How long the files must stay the same before they are read: one poll, so two looks agree.
READY_QUIET_S = READY_POLL_S
#: How long a spec that does not load must stay the same before the refusal is final.
READY_SETTLE_S = 2.0

#: A file's size and modification time, or ``None`` while it is missing or empty.
_Stamp = tuple[int, int] | None


class SpecNotReady(SpecUnavailable):
    """The box's files did not all appear, or never stopped changing, before the deadline."""


def _stamp(path: Path) -> _Stamp:
    try:
        stat = path.stat()
    except OSError:
        return None
    if stat.st_size == 0:
        return None
    return (stat.st_size, stat.st_mtime_ns)


def _stamps(run_dir: Path) -> tuple[_Stamp, ...]:
    return tuple(_stamp(run_dir / name) for name in BOX_FILES)


async def wait_for_spec(
    *,
    run_dir: Path = RUN_DIR,
    env: Mapping[str, str] | None = None,
    deadline_s: float = READY_DEADLINE_S,
    poll_s: float = READY_POLL_S,
    quiet_s: float = READY_QUIET_S,
    settle_s: float = READY_SETTLE_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
) -> EngineRunSpec:
    """The run spec, once the runner has written it; see this module's docstring.

    ``clock`` and ``sleep`` are arguments so a test can drive the wait without real time.
    """
    if env is None:
        env = os.environ
    broker_token_from(env)

    started = clock()
    hard_stop = deadline_s + settle_s
    previous: tuple[_Stamp, ...] | None = None
    quiet_since = started
    refused: tuple[_Stamp, ...] | None = None
    refused_since = started
    while True:
        stamps = _stamps(run_dir)
        now = clock()
        if stamps != previous:
            previous, quiet_since = stamps, now
        missing = [name for name, stamp in zip(BOX_FILES, stamps, strict=True) if stamp is None]
        if missing:
            if now - started >= deadline_s:
                raise SpecNotReady(
                    f"the box files {', '.join(missing)} did not appear in {run_dir} "
                    f"within {deadline_s:g}s"
                )
        elif now - quiet_since >= quiet_s:
            try:
                spec = load_spec(run_dir=run_dir, env=env)
            except SpecUnavailable:
                # Only a refusal of files that did not move during the read counts: one the
                # files moved under says nothing about what the runner meant to write.
                if _stamps(run_dir) == stamps:
                    if stamps != refused:
                        refused, refused_since = stamps, now
                    if now - refused_since >= settle_s or now - started >= hard_stop:
                        raise
            else:
                if _stamps(run_dir) == stamps:
                    return spec
        if not missing and now - started >= hard_stop:
            raise SpecNotReady(
                f"the box files in {run_dir} were still changing after {hard_stop:g}s"
            )
        await sleep(poll_s)
