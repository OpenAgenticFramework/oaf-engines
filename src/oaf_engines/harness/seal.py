# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Keeping the run's credentials away from the agent's shell (oaf-engines#133).

Engine A gives the model a shell, and the shell runs as the box user: the same UID that owns
``/run/oaf/{run_token, fencing, spec.json}`` and the harness process holding the run token and the
broker token. ``0400`` keeps a file from *other* users, not from its owner, and the box has no
second user to give the shell: ``CapDrop: ALL``, ``no-new-privileges`` and the daemon's default
seccomp leave a non-root process no way to change UID (M10 ``start_box``). So the separation here
is the kernel's other rule between processes of one user, and the files are removed outright:

* **The harness is not dumpable** (``make_undumpable``) before it reads a file. The kernel then
  refuses a process of the same user ``/proc/<harness>/environ``, ``mem``, ``fd/``, ``maps`` and
  ``root`` (``ptrace_may_access``), whatever the host's Yama setting is. That covers the broker
  token in the harness's initial environment as well as both tokens in its memory. An ``exec``
  makes a process dumpable again, so the CLI and its shell commands are ordinary processes.
* **The three files are unlinked once read** (``forget_box_files``). The tmpfs directory belongs
  to the box user, so the harness can remove them. M10 writes them once (oaf-runner's one
  ``_write_box_files`` call) and never restarts a box, so nothing needs them again. The workflow
  box's channel secret already works this way (M10: the code runner "reads it, deletes the file
  and makes itself non-dumpable before any user code runs").
* **PID 1 is not the harness** (``supervise``, ``oaf_engines.harness.reaper``). PID 1 must stay
  dumpable, because the workspace snapshot reads ``/proc/1/root/w`` under that same kernel check
  (oaf-runner ``capture_workspace``). Its initial environment holds ``OAF_BROKER_TOKEN``. So the
  entry point starts the harness as its child with the environment it was given, then replaces
  itself with a reaper whose environment is scrubbed and which holds nothing. The harness waits
  on a pipe until the reaper is running, so it cannot start anything while PID 1 still holds the
  token.

**Every failure is fatal.** A box that cannot seal itself or remove a file exits before the engine
starts, because starting would put the credentials within reach of the shell. Only the unlinking
tolerates a file that is already gone: what matters is that it cannot be read.

Nothing here prints or returns a value read from a file.
"""

import ctypes
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NoReturn

from oaf_engines.harness.box_files import BOX_FILES

__all__ = [
    "REAPER_ENV",
    "SealFailed",
    "RELEASE",
    "RELEASE_FLAG",
    "dumpable",
    "forget_box_files",
    "make_undumpable",
    "reaper_environment",
    "release",
    "supervise",
    "wait_for_release",
]

# prctl(2) options, from <linux/prctl.h>.
_PR_GET_DUMPABLE = 3
_PR_SET_DUMPABLE = 4

#: The only variables the reaper (PID 1) keeps. None holds a secret, and the list names what is kept
#: rather than what is dropped, so a credential added to the box's environment later is dropped
#: without anyone remembering to list it.
REAPER_ENV: tuple[str, ...] = ("PATH", "LANG", "LC_ALL", "TZ")


#: The worker's flag naming the pipe it waits on, and the byte that releases it (``supervise``).
RELEASE_FLAG = "--release-fd"
RELEASE = b"1"


class SealFailed(RuntimeError):
    """The harness could not put its credentials out of the shell's reach. Names a file or a
    system call, never a value."""


def _prctl(option: int, arg: int = 0) -> int:
    if not sys.platform.startswith("linux"):
        raise SealFailed("prctl is Linux only, and a box is always Linux")
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        result = int(libc.prctl(option, arg, 0, 0, 0))
    except (AttributeError, OSError) as missing:
        raise SealFailed("prctl is not available") from missing
    if result < 0:
        raise SealFailed(f"prctl failed: {os.strerror(ctypes.get_errno())}")
    return result


def dumpable() -> bool:
    """Whether this process is dumpable. Asking changes nothing, so ``--self-test`` uses it to show
    that the call works on the image."""
    return _prctl(_PR_GET_DUMPABLE) != 0


def make_undumpable() -> None:
    """Make this process non-dumpable, and check that it took."""
    _prctl(_PR_SET_DUMPABLE, 0)
    if dumpable():
        raise SealFailed("the process is still dumpable after prctl")


def forget_box_files(run_dir: Path) -> None:
    """Remove ``run_token``, ``fencing`` and ``spec.json`` from ``run_dir`` once they are read.

    A file that is already gone is fine. Any other failure raises, because it leaves the file
    readable to every process of the box user."""
    for name in BOX_FILES:
        try:
            (run_dir / name).unlink()
        except FileNotFoundError:
            continue
        except OSError as kept:
            raise SealFailed(
                f"the box file {name} in {run_dir} could not be removed: {kept.strerror}"
            ) from kept


def wait_for_release(fd: int) -> None:
    """Block until the reaper has replaced PID 1 (``supervise``), then close ``fd``.

    Only the byte ``RELEASE`` releases the worker. An end of file without it means PID 1 went away
    without becoming the reaper, and the worker must not run the engine."""
    try:
        got = os.read(fd, 1)
    finally:
        os.close(fd)
    if got != RELEASE:
        raise SealFailed("PID 1 did not become the reaper")


def release(fd: int) -> None:
    """The reaper's half of ``wait_for_release``."""
    try:
        os.write(fd, RELEASE)
    finally:
        os.close(fd)


def reaper_environment(env: Mapping[str, str]) -> dict[str, str]:
    """PID 1's environment: ``REAPER_ENV`` only."""
    return {name: env[name] for name in REAPER_ENV if name in env}


def supervise(
    worker: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    python: str = sys.executable,
) -> NoReturn:
    """Start ``worker`` with ``env`` (the box's own by default), then become the reaper.

    ``execve`` replaces this process, so nothing read from the environment survives in its memory,
    and ``/proc/<this pid>/environ`` then shows only ``reaper_environment``.

    **The worker waits for the reaper.** It is started first (it needs the environment this process
    is about to drop), so it could otherwise run, and start the agent's shell, before the
    ``execve``, while PID 1 still holds the token. So it is given the read end of a pipe
    (``--release-fd <n>``, appended to ``worker``) and must call ``wait_for_release`` before
    anything else; the write end goes to the reaper, which writes ``RELEASE`` only once it is
    running, after the ``execve``. If the ``execve`` fails, the worker is killed: a box with no
    reaper must not keep running."""
    if env is None:
        env = os.environ
    read_end, write_end = os.pipe()
    os.set_inheritable(read_end, True)
    os.set_inheritable(write_end, True)
    pid = os.posix_spawn(
        worker[0],
        [*worker, RELEASE_FLAG, str(read_end)],
        dict(env),
        file_actions=[(os.POSIX_SPAWN_CLOSE, write_end)],
    )
    os.close(read_end)
    try:
        os.execve(
            python,
            [python, "-I", "-m", "oaf_engines.harness.reaper", str(pid), str(write_end)],
            reaper_environment(env),
        )
    except OSError:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
        print("oaf-engines: the box could not start its reaper", file=sys.stderr)
        os._exit(70)
    raise AssertionError("unreachable")  # pragma: no cover - execve does not return
