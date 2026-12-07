# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A stand-in harness and the agent's shell, as real processes, for ``test_seal``.

Run as ``python seal_probe.py <mode> <run_dir> <run token sha256>`` with the broker token in the
environment, as the box gives it. ``mode`` says which halves of the seal to apply, so the test can
show the probe *sees* a leak when a half is missing:

* ``sealed``: non-dumpable before reading, files removed after (what the harness does);
* ``unsealed``: neither (the box before oaf-engines#133);
* ``seal_only`` / ``forget_only``: one half each (deliberately wrong implementations).

The stand-in reads the box files with the harness's own ``load_spec``, applies the mode, then
starts the "shell": a child of the same user, with an environment built like the CLI's (no token),
which tries every way to the credentials and searches what it could read for the two token values.
The values reach the shell on stdin and are never printed: the output names places, not values.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from oaf_engines.harness.seal import forget_box_files, make_undumpable
from oaf_engines.harness.spec import BOX_FILES, load_spec

SHELL = r"""
import json, os, sys
from pathlib import Path

parent, run_dir, names = sys.argv[1], Path(sys.argv[2]), sys.argv[3].split(",")
secrets = [line.encode() for line in sys.stdin.read().splitlines() if line]


def attempt(path, read=True):
    try:
        if read:
            with open(path, "rb") as handle:
                return "read", handle.read()
        os.listdir(path)
        return "read", b""
    except FileNotFoundError:
        return "absent", b""
    except OSError as refused:
        return f"refused:{refused.errno}", b""


results, seen = {}, {}
for name in names:
    results[name], seen[name] = attempt(run_dir / name)
for entry in ("environ", "mem", "maps", "cmdline"):
    results[f"proc/{entry}"], seen[f"proc/{entry}"] = attempt(f"/proc/{parent}/{entry}")
for entry in ("fd", "root"):
    results[f"proc/{entry}"], _ = attempt(f"/proc/{parent}/{entry}", read=False)
# Every other file left in the run directory, and every ancestor's environment.
if run_dir.is_dir():
    for path in run_dir.iterdir():
        _, seen[f"run_dir/{path.name}"] = attempt(path)
pid = int(parent)
while pid > 1:
    _, seen[f"environ/{pid}"] = attempt(f"/proc/{pid}/environ")
    try:
        pid = int(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[1])
    except (OSError, ValueError, IndexError):
        break
seen["own_environ"] = "\0".join(f"{k}={v}" for k, v in os.environ.items()).encode()
found = sorted(place for place, data in seen.items() if any(s in data for s in secrets))
print(json.dumps({"results": results, "found": found}))
"""


def main() -> int:
    mode, run_dir, token_digest = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    seal = mode in ("sealed", "seal_only")
    forget = mode in ("sealed", "forget_only")
    if seal:
        make_undumpable()
    spec = load_spec(run_dir=run_dir)
    if forget:
        forget_box_files(run_dir)
    run_token = spec.run_token.get_secret_value()
    broker_token = spec.broker_token.get_secret_value()
    shell = subprocess.run(
        [sys.executable, "-c", SHELL, str(os.getpid()), str(run_dir), ",".join(BOX_FILES)],
        input=f"{run_token}\n{broker_token}\n",
        capture_output=True,
        text=True,
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "ANTHROPIC_API_KEY": "cli-token"},
        check=True,
    )
    report = json.loads(shell.stdout)
    # The engine still has what it read: compared, never printed.
    report["engine_has_run_token"] = hashlib.sha256(run_token.encode()).hexdigest() == token_digest
    report["engine_has_broker_token"] = broker_token == os.environ["OAF_BROKER_TOKEN"]
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
