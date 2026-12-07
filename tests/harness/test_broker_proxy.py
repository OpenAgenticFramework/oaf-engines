# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The harness gives no child the broker token: each gets a lease of ``harness_proxy``.

oaf-engines#133. The agent's shell runs as the box user and can read the environment of every
process the harness starts while it runs. The proxy itself (oaf-box ``BrokerProxy``) and the tool
and git children of oaf-box's runners are tested in oaf-box. Here:

* the clone the harness makes before the first turn, read by a separate same-user program
  (``proc_probe.py``) **while git is inside its fetch**, holds the broker token nowhere; the
  control, the same clone given ``DirectAccess`` (what ``main`` did), shows the probe finds it;
* every runner this package builds takes this harness's proxy as its ``broker_access``.

The end-to-end run (``tests/minimal/test_repository_run.py``) shows clone, ls-remote and push all
carry a lease and reach the forge through the proxy.
"""

import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from oaf_box.broker_access import DirectAccess
from oaf_box.broker_proxy import BrokerProxy
from oaf_box.library import BoxToolRunner
from oaf_box.tools import BuiltinToolRunner

from oaf_engines.harness.broker import harness_proxy, spec_broker
from oaf_engines.harness.checkout import CheckoutFailed, clone_checkout
from oaf_engines.minimal.tools import BROKER_URL_ENV, ToolsUnavailable, box_runner, builtin_runner
from tests.fixtures import frozen_agent, run_spec
from tests.forge import Forge, forge

PROBE = Path(__file__).with_name("proc_probe.py")


def probe(secret: str) -> dict[str, Any]:
    """The probe as its own process; the secret goes on stdin and is never printed."""
    done = subprocess.run(
        [sys.executable, "-I", str(PROBE)],
        input=secret,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    result: dict[str, Any] = json.loads(done.stdout)
    return result


@pytest.fixture
def made(tmp_path: Path) -> Any:
    with forge(tmp_path) as f:
        yield f


@pytest.mark.parametrize(
    ("access", "leaks"),
    [
        pytest.param(lambda url: harness_proxy(url), False, id="proxy"),
        pytest.param(lambda url: DirectAccess(), True, id="control"),
    ],
)
def test_the_clone_shows_no_broker_token_while_it_runs(
    made: Forge, monkeypatch: pytest.MonkeyPatch, access: Any, leaks: bool
) -> None:
    seen: list[dict[str, Any]] = []
    lock = threading.Lock()
    handle = made.github.handle

    def look_while_git_waits(method: str, path: str, *rest: Any) -> Any:
        # The broker is forwarding git's fetch: git is blocked waiting for this answer.
        if method == "POST" and path.endswith("/git-upload-pack"):
            with lock:
                if not seen:
                    seen.append(probe(made.broker_token.get_secret_value()))
        return handle(method, path, *rest)

    monkeypatch.setattr(made.github, "handle", look_while_git_waits)
    checkout = made.checkout()
    clone_checkout(
        checkout,
        workspace_path=str(made.workspace),
        broker_token=made.broker_token,
        broker_access=access(made.url),
    )
    assert (Path(checkout.path) / "README.md").read_text() == "# demo\n"  # it really cloned
    (looked,) = seen
    fetching = [pid for pid, keys in looked["keys"].items() if "GIT_CONFIG_KEY_0" in keys]
    assert fetching, "the probe saw no git command carrying a credential"
    if leaks:
        assert set(looked["found"]) & {int(p) for p in fetching}
    else:
        assert looked["found"] == []
        assert harness_proxy(made.url).live_leases() == 0


def test_the_harness_has_one_proxy_per_broker_and_the_broker_comes_from_the_spec(
    made: Forge,
) -> None:
    """One proxy per broker origin, and the broker is the one origin every route in the spec is
    on: a spec whose routes name two is refused rather than guessed at."""
    proxy = harness_proxy(made.url)
    assert isinstance(proxy, BrokerProxy)
    assert harness_proxy(f"{made.url}/c/anything") is proxy
    assert harness_proxy("http://broker.test:8080") is not proxy
    spec = run_spec(
        definition=frozen_agent(),
        routes=made.box_routes(),
        checkout=made.checkout(),
        workspace_path=str(made.workspace),
    )
    assert spec_broker(spec) == made.url
    split = spec.model_copy(
        update={
            "routes": (
                *spec.routes,
                spec.routes[0].model_copy(
                    update={"route": "x.other", "base_url": "http://elsewhere.test/c/x.other"}
                ),
            )
        }
    )
    with pytest.raises(ValueError):
        spec_broker(split)
    with pytest.raises(ToolsUnavailable):
        box_runner(split)


def test_every_runner_the_engine_builds_leases_from_the_harness_proxy(made: Forge) -> None:
    """The library refuses a broker token without an access, so the question left is which
    access: the harness's proxy, never ``DirectAccess``."""
    spec = run_spec(
        definition=frozen_agent(),
        routes=made.box_routes(),
        checkout=made.checkout(),
        workspace_path=str(made.workspace),
        broker_token=made.broker_token.get_secret_value(),
        run_id=made.run_id,
    )
    builtins = builtin_runner(spec)
    assert isinstance(builtins, BuiltinToolRunner) and builtins.opener is not None
    assert builtins.opener.broker_access is harness_proxy(made.url)
    runner = box_runner(spec)
    assert isinstance(runner, BoxToolRunner)
    assert runner._broker_access is harness_proxy(made.url)


def test_a_clone_whose_remote_is_off_the_broker_is_a_failed_checkout(
    made: Forge, tmp_path: Path
) -> None:
    """The proxy is built for the spec's broker; a remote anywhere else is refused before git
    runs, as ``CheckoutFailed``, and no token goes there."""
    checkout = made.checkout().model_copy(
        update={"remote": "http://127.0.0.1:9/c/con_x.github_git/acme/demo.git"}
    )
    with pytest.raises(CheckoutFailed, match="broker"):
        clone_checkout(
            checkout,
            workspace_path=str(tmp_path / "w2"),
            broker_token=made.broker_token,
            broker_access=harness_proxy(made.url),
        )
    assert not (Path(checkout.path) / ".git").exists()


def test_a_box_broker_setting_off_the_specs_broker_is_refused(
    made: Forge, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Free and imported-API routes are built from ``OAF_BROKER_URL``; the proxy serves the spec's
    broker. When the two disagree the runner is not built, rather than every call failing later.
    The same broker spelled with an explicit port is the same broker."""
    spec = run_spec(
        definition=frozen_agent(),
        routes=made.box_routes(),
        checkout=made.checkout(),
        workspace_path=str(made.workspace),
        broker_token=made.broker_token.get_secret_value(),
        run_id=made.run_id,
    )
    monkeypatch.setenv(BROKER_URL_ENV, f"{made.url}/")
    assert isinstance(box_runner(spec), BoxToolRunner)
    monkeypatch.setenv(BROKER_URL_ENV, "http://elsewhere.test:8080")
    with pytest.raises(ToolsUnavailable, match="OAF_BROKER_URL"):
        box_runner(spec)
