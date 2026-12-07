# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The run's git checkout, made before the engine's first turn.

M07 *The minimal engine in slice 2* (S10-4).

When ``EngineRunSpec.checkout`` is set, M9 built it as ``Checkout(path="/w/repo", remote=<the
github_git box route>/<owner>/<name>.git, ref=base_ref, branch=run_branch(run_id))`` (S10-4).
``clone_checkout`` clones ``remote`` at ``ref`` into ``path`` at depth 50, creates and checks out
``branch``, and sets ``core.hooksPath=/dev/null`` in the clone, so nothing the repository carries
can run a hook in the box. Any failure raises ``CheckoutFailed``, which the engine reports as
``failed(git.checkout_failed)`` before it takes a turn.

**No credential is ever in the box.** The remote is the broker's route, which injects the
connection's secret on the way out (6.3 way 1, "brokered"). **The broker token never reaches the
git child** (oaf-engines#133): the clone runs inside one lease of the harness's broker proxy
(``harness.broker``, oaf-box's ``BrokerProxy``) on the ``github_git`` route alone, the way the
in-box tool library's ``git.open_pull_request`` does. The lease's token is an ``http.extraHeader``
and an ``insteadOf`` rewrite sends the remote's URL to the proxy, both given through
``GIT_CONFIG_COUNT`` in the environment of the one ``git clone`` child, and the lease ends with the
clone. So nothing is written to ``/w/repo/.git/config`` or any
other git config file, the remote URL carries no user information, no credential helper is
consulted (system and global config are both off), and this process's own environment is never
changed. ``test_no_credential_in_git_config_or_env_after_checkout`` reads all of it back.

``HOME`` for every git child is ``<workspace>/home`` (``/w/home`` in a box, S10-3), created here, so
git never reads or writes a home directory on the read-only root.

**What a failure says.** The reason names the step and, when git printed one, the HTTP status the
broker or the forge answered (``401`` for a wrong token, ``403`` for a broker refusal) — never git's
own output, which can hold the remote URL and a curl trace.
"""

import os
import re
import subprocess
from pathlib import Path, PurePosixPath

from oaf_box.broker_access import BrokerAccess, Lease
from oaf_kernel.contracts.m07_engines import Checkout
from pydantic import SecretStr

__all__ = [
    "CLONE_DEPTH",
    "CheckoutFailed",
    "clone_checkout",
    "git_env",
    "head_sha",
    "home_for",
]

#: S10-4: the harness clones at depth 50.
CLONE_DEPTH = 50

_GIT_TIMEOUT_S = 300.0
_HTTP_STATUS = re.compile(r"(?:returned error|HTTP)[: ]+(\d{3})")
_SHA = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?$")


class CheckoutFailed(RuntimeError):
    """The repository could not be cloned or the run's branch could not be checked out.

    Its message is safe to put in ``run.engine.failed``: it names a step and at most an HTTP status,
    never a URL, a token or anything git printed.
    """


def home_for(workspace_path: str | None, checkout: Checkout) -> Path:
    """``<workspace>/home``: ``/w/home`` in a box. Beside the checkout when no workspace is named
    (a test's temporary directory), so it is never the read-only root's home directory."""
    base = workspace_path or str(PurePosixPath(checkout.path).parent)
    return Path(base) / "home"


def git_env(
    home: Path, lease: Lease | None = None, routes: dict[str, str] | None = None
) -> dict[str, str]:
    """A clean environment for one git child.

    No system or global config (so no credential helper and no stored header applies), no prompt,
    and — only for a command that reaches the broker — a ``lease``: its token as an extra header
    and, for each of ``routes`` (name to the real base URL), the lease's URL in place of the real
    one, given through ``GIT_CONFIG_COUNT``, which lives in this child's environment and nowhere
    else. Never the broker token itself.
    """
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": str(home),
        "LC_ALL": "C",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_TERMINAL_PROMPT": "0",
        "GIT_ASKPASS": "",
        "SSH_ASKPASS": "",
    }
    if lease is not None:
        config = [("http.extraHeader", f"Authorization: Bearer {lease.token.get_secret_value()}")]
        for route, target in (routes or {}).items():
            if lease.urls[route] != target:
                config.append((f"url.{lease.urls[route]}.insteadOf", target))
        env["GIT_CONFIG_COUNT"] = str(len(config))
        for i, (key, value) in enumerate(config):
            env[f"GIT_CONFIG_KEY_{i}"] = key
            env[f"GIT_CONFIG_VALUE_{i}"] = value
    return env


def git_route(remote: str) -> dict[str, str]:
    """What the clone's lease covers, ``{route name: the remote}``: the remote is
    ``<base>/<owner>/<name>.git`` with the base ending ``/c/<route>`` (M10), and the lease reaches
    that one repository on the route. ``CheckoutFailed`` for any other shape, rather than a clone
    without a lease."""
    _, sep, tail = remote.partition("/c/")
    route, slash, rest = tail.partition("/")
    if not sep or not route or not slash or not rest.endswith(".git"):
        raise CheckoutFailed("the run's checkout remote is not under a broker route")
    return {route: remote}


def _git(
    argv: list[str], *, cwd: Path | None, env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "git",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "credential.helper=",
            "-c",
            "http.followRedirects=false",
            *argv,
        ],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=_GIT_TIMEOUT_S,
        check=False,
    )


#: What git prints when the server answered 401 and git, with prompts and helpers off, has no
#: credential to try: it never prints the status itself in that case.
_UNAUTHORISED = ("could not read Username", "Authentication failed")


def _why(step: str, done: subprocess.CompletedProcess[str]) -> str:
    stderr = done.stderr or ""
    if match := _HTTP_STATUS.search(stderr):
        return f"{step} failed: the broker answered HTTP {match[1]}"
    if any(marker in stderr for marker in _UNAUTHORISED):
        return f"{step} failed: the broker answered HTTP 401 (the connection's token was refused)"
    return f"{step} failed"


def clone_checkout(
    checkout: Checkout,
    *,
    workspace_path: str | None,
    broker_token: SecretStr,
    broker_access: BrokerAccess,
) -> None:
    """Clone ``checkout.remote`` at ``checkout.ref`` into ``checkout.path`` and check out
    ``checkout.branch``, the clone inside one lease of ``broker_access``. Raises
    ``CheckoutFailed``; returns nothing on success."""
    if checkout.remote is None or checkout.ref is None or checkout.branch is None:
        raise CheckoutFailed("the run's checkout names no remote, ref or branch")
    if checkout.ref.startswith("-") or checkout.remote.startswith("-"):
        # Both reach git's argument list; an option there is not a ref or a URL.
        raise CheckoutFailed("the run's checkout names a ref or remote git would read as an option")
    target = Path(checkout.path)
    home = home_for(workspace_path, checkout)
    try:
        home.mkdir(parents=True, exist_ok=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Inside the handler: a file where the checkout should be, or a directory that cannot be
        # read, raises ``OSError`` here, and that is a failed checkout like any other.
        occupied = target.exists() and (not target.is_dir() or any(target.iterdir()))
    except OSError:
        raise CheckoutFailed("the workspace could not be prepared") from None
    if occupied:
        raise CheckoutFailed("the checkout's path is not an empty directory")
    routes = git_route(checkout.remote)

    try:
        with broker_access.lease(broker_token, routes) as lease:
            cloned = _git(
                [
                    "clone",
                    "--quiet",
                    "--no-tags",
                    "--depth",
                    str(CLONE_DEPTH),
                    "--branch",
                    checkout.ref,
                    "--",
                    checkout.remote,
                    str(target),
                ],
                cwd=None,
                env=git_env(home, lease, routes),
            )
        if cloned.returncode != 0:
            raise CheckoutFailed(_why("the clone", cloned))
        local = git_env(home)
        hooks = _git(["config", "core.hooksPath", "/dev/null"], cwd=target, env=local)
        if hooks.returncode != 0:
            raise CheckoutFailed("disabling the repository's hooks failed")
        branched = _git(["checkout", "--quiet", "-b", checkout.branch], cwd=target, env=local)
        if branched.returncode != 0:
            raise CheckoutFailed("checking out the run's branch failed")
    except subprocess.TimeoutExpired:
        raise CheckoutFailed("the clone timed out") from None
    except ValueError:
        # The proxy refused the lease: the remote is not on the run's broker.
        raise CheckoutFailed("the run's checkout remote is not on the run's broker") from None
    except OSError:
        # ``git`` missing from the image, or the workspace unwritable.
        raise CheckoutFailed("git could not be run in the box") from None


def head_sha(checkout: Checkout, *, workspace_path: str | None) -> str | None:
    """The local head of the run's branch, or ``None`` when it cannot be read. Local only: it
    reaches no broker, so it carries no token."""
    if checkout.branch is None:
        return None
    try:
        done = _git(
            ["rev-parse", "--verify", f"refs/heads/{checkout.branch}"],
            cwd=Path(checkout.path),
            env=git_env(home_for(workspace_path, checkout)),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    sha = done.stdout.strip()
    return sha if done.returncode == 0 and _SHA.match(sha) else None
