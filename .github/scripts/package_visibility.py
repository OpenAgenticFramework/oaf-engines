# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Before an image is pushed: is its GHCR package private? Exit 0 only if so, or if it is new.

Asks the organisation packages endpoint, ``GET /orgs/<org>/packages/container/<package>``, with
the workflow's ``GITHUB_TOKEN`` (the job has ``packages: write``, which includes read):

======================  ======================================================================
answer                  verdict
======================  ======================================================================
200, ``private``        push (``internal`` too: visible only inside the organisation)
200, ``public``         **refuse**: the image would be published
404                     push: the package does not exist yet. A package first pushed by this
                        repository's workflow is created **private by default**: it inherits
                        the visibility of this private repository. The after-push check (an
                        anonymous pull must be refused) confirms it once it exists.
anything else           **refuse**: a 403, a 5xx, no network or an answer that cannot be read
                        is "could not look", and "could not look" is not "private"
======================  ======================================================================

Run as ``python3 -I package_visibility.py <package>``; ``verdict`` is the decision, tested on its
own in ``tests/test_package_visibility.py``.
"""

import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any

ORG = "OpenAgenticFramework"
API = "https://api.github.com"


def verdict(status: int | None, body: Any) -> tuple[bool, str]:
    """``(may_push, why)`` for the endpoint's answer. ``status`` is ``None`` when no answer came."""
    if status == 404:
        return True, "not created yet; a first push from this private repository creates it private"
    if status == 200 and isinstance(body, dict):
        visibility = body.get("visibility")
        if visibility in ("private", "internal"):
            return True, f"the package is {visibility}"
        if visibility == "public":
            return False, "the package is public: pushing would publish the image"
        return False, f"the package's visibility could not be read: {visibility!r}"
    return False, f"could not tell whether the package is private (HTTP {status})"


def verdict_public(status: int | None, body: Any) -> tuple[bool, str]:
    """``(may_push, why)`` for a package that is published on purpose (``--public``).

    The owner made ``oaf-engines-minimal`` public on 7 Dec 2026: it bundles no third-party
    program. Pushing to it is allowed only while it IS public, so a package that went private
    again by accident, or an answer that cannot be read, stops the job just as loudly as the
    private check does. ``oaf-engines-opencode`` is published too: what it bundles may be
    redistributed.
    """
    if status == 200 and isinstance(body, dict):
        visibility = body.get("visibility")
        if visibility == "public":
            return True, "the package is public, as decided for this image"
        return False, f"the package is {visibility!r}, not public: keep a published image published"
    return False, f"could not tell whether the package is public (HTTP {status})"


def main(argv: list[str]) -> int:
    public = "--public" in argv[1:]
    package = [a for a in argv[1:] if a != "--public"][0]
    token = os.environ.get("GITHUB_TOKEN", "")
    request = urllib.request.Request(
        f"{API}/orgs/{ORG}/packages/container/{package}",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    status: int | None
    body: Any = None
    try:
        with urllib.request.urlopen(request, timeout=30) as answer:
            status = answer.status
            body = json.loads(answer.read().decode("utf-8"))
    except urllib.error.HTTPError as refused:
        status = refused.code
    except (urllib.error.URLError, TimeoutError, ValueError):
        status = None
    ok, why = (verdict_public if public else verdict)(status, body)
    print(f"{package}: {why}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
