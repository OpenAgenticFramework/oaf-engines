# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""oaf-engines#133: the agent's shell cannot read the run's credentials, and the engine still can.

The shell runs as the box user, the owner of ``/run/oaf``. These tests run a real stand-in harness
and a real same-user child (``seal_probe``), because the property is the kernel's, not this
package's: a fake process would only test the fake.

Every assertion of a refusal is paired with a control that shows the probe **can** see the leak:
the unsealed stand-in, and each half of the seal alone. Without those, a probe that could read
nothing would pass every test here. The token values are random per test and are never printed.
"""

import hashlib
import json
import os
import secrets
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr

from oaf_engines.harness import reaper
from oaf_engines.harness.main import EXIT_OK, EXIT_SOFTWARE, run_box
from oaf_engines.harness.seal import (
    REAPER_ENV,
    SealFailed,
    forget_box_files,
    reaper_environment,
)
from oaf_engines.harness.spec import BOX_FILES, BROKER_TOKEN_ENV
from tests.fixtures import run_spec, write_box_files

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="the box is Linux; prctl and /proc are Linux"
)

PROBE = Path(__file__).with_name("seal_probe.py")
REPO = Path(__file__).resolve().parents[2]
EACCES = "refused:13"


def _relay() -> httpx.AsyncClient:
    def stored(request: httpx.Request) -> httpx.Response:
        events = json.loads(request.content)["events"]
        return httpx.Response(
            200, json={"items": [{"id": f"evt_{i}", "seq": i + 1} for i, _ in enumerate(events)]}
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(stored))


def _plant(run_dir: Path) -> tuple[str, str]:
    run_token = f"rt_{secrets.token_hex(16)}"
    broker_token = f"bt_{secrets.token_hex(16)}"
    spec = run_spec().model_copy(update={"run_token": SecretStr(run_token)})
    write_box_files(run_dir, spec)
    return run_token, broker_token


def _probe(mode: str, run_dir: Path) -> dict:
    run_token, broker_token = _plant(run_dir)
    # Refused, not absent: the files are there before the stand-in starts.
    assert all((run_dir / name).is_file() for name in BOX_FILES)
    digest = hashlib.sha256(run_token.encode()).hexdigest()
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": str(REPO),
        BROKER_TOKEN_ENV: broker_token,
    }
    done = subprocess.run(
        [sys.executable, str(PROBE), mode, str(run_dir), digest],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert broker_token not in done.stdout and run_token not in done.stdout
    return json.loads(done.stdout)


def test_the_shell_cannot_read_a_credential_file_or_the_harness_process(tmp_path: Path) -> None:
    report = _probe("sealed", tmp_path)
    results = report["results"]

    # The files: removed by the harness after it read them (the planted check above shows they
    # were there, so this is not a box that never had them).
    assert {name: results[name] for name in BOX_FILES} == dict.fromkeys(BOX_FILES, "absent")
    # The harness process: every way in is refused by the kernel, not missing. EACCES, and not
    # ENOENT, is also what shows the harness was alive while the shell looked.
    for entry in ("environ", "mem", "maps", "cmdline", "fd", "root"):
        if entry == "cmdline":
            continue  # world-readable by design, and it carries no secret; swept below
        assert results[f"proc/{entry}"] == EACCES, entry
    assert report["found"] == []
    # And the engine still holds both tokens.
    assert report["engine_has_run_token"] is True
    assert report["engine_has_broker_token"] is True


def test_the_probe_sees_both_tokens_when_nothing_is_sealed(tmp_path: Path) -> None:
    """The control: the box before #133. If this failed, the test above would prove nothing."""
    report = _probe("unsealed", tmp_path)
    results = report["results"]

    assert {name: results[name] for name in BOX_FILES} == dict.fromkeys(BOX_FILES, "read")
    assert results["proc/environ"] == "read"
    assert "run_token" in report["found"]
    assert any(place.startswith("environ/") for place in report["found"])


def test_sealing_the_process_without_removing_the_files_still_leaks_the_run_token(
    tmp_path: Path,
) -> None:
    report = _probe("seal_only", tmp_path)

    assert report["results"]["run_token"] == "read"
    assert "run_token" in report["found"]


def test_removing_the_files_without_sealing_the_process_still_leaks_the_broker_token(
    tmp_path: Path,
) -> None:
    report = _probe("forget_only", tmp_path)

    assert report["results"]["proc/environ"] == "read"
    assert any(place.startswith("environ/") for place in report["found"])


# ------------------------------------------------------------------ the harness's own run


async def test_run_box_removes_the_three_files_once_it_has_read_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import oaf_engines.harness.main as harness_main

    def engine_for(spec: object) -> object:
        # The spec was read before the files went: the engine is built from it.
        assert not any((tmp_path / name).exists() for name in BOX_FILES)
        raise ValueError("stop here")

    write_box_files(tmp_path, run_spec())
    monkeypatch.setattr(harness_main, "_engine_for", engine_for)
    status = await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: "bt_planted"}, client=_relay())

    assert status != EXIT_OK  # stopped on purpose, after the files were handled
    assert not any((tmp_path / name).exists() for name in BOX_FILES)


async def test_a_file_that_cannot_be_removed_stops_the_box_before_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import oaf_engines.harness.main as harness_main

    def refuse(_: Path) -> None:
        raise SealFailed("the box file run_token could not be removed: Permission denied")

    def engine_for(spec: object) -> object:
        raise AssertionError("the engine must not start while the files are readable")

    write_box_files(tmp_path, run_spec())
    monkeypatch.setattr(harness_main, "forget_box_files", refuse)
    monkeypatch.setattr(harness_main, "_engine_for", engine_for)

    status = await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: "bt_planted"}, client=_relay())

    assert status == EXIT_SOFTWARE


def test_forget_raises_on_a_file_it_cannot_remove_and_tolerates_one_already_gone(
    tmp_path: Path,
) -> None:
    write_box_files(tmp_path, run_spec())
    (tmp_path / "fencing").unlink()
    forget_box_files(tmp_path)  # one already gone: fine
    assert not any((tmp_path / name).exists() for name in BOX_FILES)

    write_box_files(tmp_path, run_spec())
    blocker = tmp_path / "run_token"
    blocker.unlink()
    blocker.mkdir()  # unlink() of a directory fails with an OSError other than ENOENT
    with pytest.raises(SealFailed, match="run_token") as refused:
        forget_box_files(tmp_path)
    assert "rt_" not in str(refused.value)


# ------------------------------------------------------------------ PID 1


_SUPERVISOR = """
import os, sys, time
from pathlib import Path
from oaf_engines.harness.seal import supervise
marker = os.environ.get("PEEK_MARKER")
if marker:
    # Force the bad ordering: PID 1 holds off its execve, still holding the token, until the worker
    # has started and said so, and then a little longer.
    real = os.execve
    def slow(*args):
        deadline = time.monotonic() + 20
        while not Path(marker).exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.5)
        real(*args)
    os.execve = slow
supervise([sys.executable, "-c", sys.argv[1]])
"""

#: Every test worker starts the way the harness does: it waits for the release when given the
#: pipe. The import is inside the branch so the same worker runs against a supervisor without one.
_RELEASED = """
import os, sys
from pathlib import Path
released = "--release-fd" in sys.argv
if released:
    from oaf_engines.harness.seal import wait_for_release
# Imports done: from here the worker is as quick as it will ever be.
if os.environ.get("PEEK_MARKER"):
    Path(os.environ["PEEK_MARKER"]).touch()
if released:
    wait_for_release(int(sys.argv[sys.argv.index("--release-fd") + 1]))
"""

_WORKER = (
    _RELEASED
    + """
import signal, time
signal.signal(signal.SIGTERM, lambda *_: os._exit(3))
print("ready", bool(os.environ.get("OAF_BROKER_TOKEN")), flush=True)
time.sleep(60)
os._exit(9)
"""
)


def _supervisor(
    worker: str, broker_token: str, marker: Path | None = None
) -> subprocess.Popen[str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": str(REPO),
        "LANG": "C.UTF-8",
        BROKER_TOKEN_ENV: broker_token,
        "AWS_SECRET_ACCESS_KEY": "planted-elsewhere",
    }
    if marker is not None:
        env["PEEK_MARKER"] = str(marker)
    return subprocess.Popen(
        [sys.executable, "-c", _SUPERVISOR, worker],
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )


def _wait_for_reaper(pid: int) -> None:
    """Until the supervisor has become the reaper **and** caught SIGTERM. In a box PID 1 ignores a
    signal it has no handler for; this test's process is not PID 1, so it waits for the handler."""
    sigterm = 1 << (signal.SIGTERM - 1)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if b"oaf_engines.harness.reaper" in Path(f"/proc/{pid}/cmdline").read_bytes():
            status = Path(f"/proc/{pid}/status").read_text()
            caught = int(
                next(x for x in status.splitlines() if x.startswith("SigCgt:")).split()[1], 16
            )
            if caught & sigterm:
                return
        time.sleep(0.05)
    raise AssertionError("the supervisor never became the reaper")


def test_pid_1_holds_no_token_stays_readable_for_the_snapshot_and_passes_on_sigterm() -> None:
    broker_token = f"bt_{secrets.token_hex(16)}"
    box = _supervisor(_WORKER, broker_token)
    try:
        assert box.stdout is not None
        assert box.stdout.readline().split() == ["ready", "True"]  # the harness got its token
        _wait_for_reaper(box.pid)

        environ = Path(f"/proc/{box.pid}/environ").read_bytes()
        # Read, and not empty: the reaper kept PATH, so an empty read cannot pass this.
        assert b"PATH=" in environ
        assert broker_token.encode() not in environ
        assert b"AWS_SECRET_ACCESS_KEY" not in environ
        # The workspace snapshot reads /proc/1/root/w: PID 1 must stay readable that way.
        assert os.listdir(f"/proc/{box.pid}/root/")

        box.send_signal(signal.SIGTERM)
        assert box.wait(timeout=20) == 3  # the harness's own status, through the reaper
    finally:
        if box.poll() is None:
            box.kill()
            box.wait()


def test_a_harness_killed_by_a_signal_is_reported_as_128_plus_the_signal() -> None:
    box = _supervisor(
        _RELEASED + "import signal; os.kill(os.getpid(), signal.SIGKILL)", "bt_planted"
    )
    assert box.wait(timeout=20) == 128 + signal.SIGKILL


def test_the_reaper_environment_keeps_only_what_it_names() -> None:
    env = {name: "x" for name in REAPER_ENV} | {BROKER_TOKEN_ENV: "bt", "OAF_API_URL": "u"}
    assert reaper_environment(env) == {name: "x" for name in REAPER_ENV}


def test_the_harness_cannot_see_the_token_in_pid_1_even_when_pid_1_is_slow_to_exec(
    tmp_path: Path,
) -> None:
    """The harness is started before PID 1 drops its environment. If it ran ahead -- here PID 1
    is held until the harness has started -- it could start the shell while PID 1 still held
    the token. It waits for the reaper's release instead, so what it sees of PID 1 is the reaper."""
    broker_token = f"bt_{secrets.token_hex(16)}"
    peek = _RELEASED + (
        "from pathlib import Path\n"
        "environ = Path(f'/proc/{os.getppid()}/environ').read_bytes()\n"
        "token = os.environ['OAF_BROKER_TOKEN'].encode()\n"
        "print('pid1', b'PATH=' in environ, token in environ, flush=True)\n"
    )
    box = _supervisor(peek, broker_token, marker=tmp_path / "started")
    try:
        assert box.stdout is not None
        # Read, not empty (PATH is there), and no token.
        assert box.stdout.readline().split() == ["pid1", "True", "False"]
        assert box.wait(timeout=20) == 0
    finally:
        if box.poll() is None:
            box.kill()
            box.wait()


def test_the_harness_does_not_start_on_an_end_of_file_without_the_release(tmp_path: Path) -> None:
    from oaf_engines.harness.seal import wait_for_release

    read_end, write_end = os.pipe()
    os.close(write_end)  # PID 1 went away without becoming the reaper
    with pytest.raises(SealFailed, match="reaper"):
        wait_for_release(read_end)


def test_the_harness_refuses_to_run_without_the_release_pipe() -> None:
    """``--worker`` alone would skip the wait, so it is refused."""
    from oaf_engines.harness.main import main

    assert main(["--worker"]) == EXIT_SOFTWARE


def test_the_reaper_refuses_arguments_that_are_not_one_process_id(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert reaper.main([]) == 70
    assert reaper.main(["12", "13", "14"]) == 70
    assert reaper.main(["twelve"]) == 70
    assert reaper.main(["12", "x"]) == 70
    said = capsys.readouterr().err.splitlines()
    assert said == ["oaf-engines: the reaper takes the harness's process id"] * 4


def test_the_worker_is_not_dumpable_by_the_time_it_reads_anything() -> None:
    """``oaf-engine --worker`` seals itself before ``run_box`` reads a file."""
    script = (
        "import os\n"
        "import oaf_engines.harness.main as m\n"
        "from oaf_engines.harness.seal import RELEASE, dumpable\n"
        "async def run_box():\n"
        "    print('dumpable', dumpable(), flush=True)\n"
        "    return 0\n"
        "m.run_box = run_box\n"
        "r, w = os.pipe()\n"
        "os.write(w, RELEASE)\n"
        "raise SystemExit(m.main(['--worker', '--release-fd', str(r)]))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONPATH": str(REPO)},
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.split() == ["dumpable", "False"]
