# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A same-user process looking for a secret in every other process it can read (oaf-engines#133).

Run as its own program (``python -I tests/proc_probe.py``): it stands for the agent's shell, which
runs as the box's user. The secret arrives on stdin and is never printed. It reads, for every
process in ``/proc``, ``environ`` and ``cmdline``. It prints one JSON object:

* ``read``: how many processes it could read at all;
* ``found``: the pids whose ``environ`` or ``cmdline`` holds the secret, in plain form or
  base64 (git's ``Basic`` form);
* ``keys``: for every process it read, the names (never the values) of its environment, so a test
  can show it read the process it meant to, while that process was running.
"""

import base64
import json
import os
import sys


def main() -> int:
    secret = sys.stdin.read().strip().encode()
    if not secret:
        print(json.dumps({"error": "no secret given"}))
        return 2
    forms = {secret, base64.b64encode(secret), base64.b64encode(b"x-access-token:" + secret)}
    me = os.getpid()
    read, found, keys = 0, [], {}
    for name in os.listdir("/proc"):
        if not name.isdigit() or int(name) == me:
            continue
        try:
            with open(f"/proc/{name}/environ", "rb") as handle:
                environ = handle.read()
            with open(f"/proc/{name}/cmdline", "rb") as handle:
                cmdline = handle.read()
        except OSError:
            continue
        read += 1
        if any(f in environ or f in cmdline for f in forms):
            found.append(int(name))
        keys[name] = sorted(
            e.split(b"=", 1)[0].decode("ascii", "replace") for e in environ.split(b"\0") if e
        )
    print(json.dumps({"read": read, "found": found, "keys": keys}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
