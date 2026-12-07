# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The slice 2 run end to end on the box side: a real clone, real tools, real provider adapters.

Everything outside the box is the kernel's: ``FakeGitHub`` holding ``acme/demo`` and a scripted
model, both behind ``FakeBroker`` on a local socket (``tests/forge.py``). Inside, everything is
real: ``MinimalEngine`` with its default checkout step (``git clone`` through the ``github_git``
route), oaf-box's ``BuiltinToolRunner`` and the kernel adapter for each protocol, pointed at the
provider route with the broker token as its key.

The box holds the broker token and nothing else. The forge's token and the provider key live in
``FakeVault``; the broker injects them on the way out. ``test_no_credential_in_git_config_or_env``
reads every place a credential could have been left in the box and finds none of their forms.

Every token and secret here is planted.
"""

import base64
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from oaf_kernel.contracts.m05_tools import RouteAuth
from oaf_kernel.contracts.m06_agents import AgentLimits
from oaf_kernel.contracts.m07_engines import EngineRunSpec
from oaf_kernel.contracts.m10_runner import injected_secret_forms
from oaf_kernel.redaction import REDACTED

from oaf_engines.harness.broker import harness_proxy
from oaf_engines.harness.checkout import git_env
from oaf_engines.minimal import MinimalEngine
from tests.fixtures import SLICE_TOOL_IDS, frozen_agent, pinned, run_spec
from tests.forge import BASE_REF, CONNECTION_ID, PROVIDER_KEY, TOKEN, Forge, forge
from tests.minimal.conftest import NoInputs, ProceedingLedger, RecordingSink

PROTOCOLS = ("openai_chat", "anthropic_messages", "gemini")


def _spec(f: Forge) -> EngineRunSpec:
    return run_spec(
        run_id=f.run_id,
        definition=frozen_agent(
            engine_version="0.2.0",
            prompt="Add a file HELLO.md that says hello, then open a pull request.",
            tools=pinned(*SLICE_TOOL_IDS),
            limits=AgentLimits(max_steps=8, max_run_time_s=600),
        ),
        task_input={"message": "Do the task."},
        routes=f.box_routes(),
        broker_token=f.broker_token.get_secret_value(),
        workspace_path=str(f.workspace),
        checkout=f.checkout(),
    )


async def _run_engine(f: Forge) -> tuple[Any, RecordingSink, EngineRunSpec, MinimalEngine]:
    spec = _spec(f)
    engine = MinimalEngine(
        descriptor=MinimalEngine.default_descriptor(),
        ledger_factory=lambda spec: ProceedingLedger(),
    )
    sink = RecordingSink(spec)
    outcome = await engine.start(spec, sink, NoInputs(spec))
    return outcome, sink, spec, engine


async def _run(f: Forge) -> tuple[Any, RecordingSink, EngineRunSpec]:
    outcome, sink, spec, _ = await _run_engine(f)
    return outcome, sink, spec


def _forms(secret: str) -> list[str]:
    """The secret and the reversible forms of it the broker's injection produces (S10-3)."""
    basic = base64.b64encode(f"x-access-token:{secret}".encode()).decode()
    return [
        secret,
        basic,
        f"Basic {basic}",
        f"Bearer {secret}",
        base64.b64encode(secret.encode()).decode(),
    ]


#: A ``git`` on PATH that records each invocation's argv, environment and directory as one JSON
#: line, then runs the real git with the same arguments and environment.
_WRAPPER = """#!{python}
import json, os, sys
with open({log!r}, "a", encoding="utf-8") as out:
    out.write(json.dumps({{"argv": sys.argv[1:], "env": dict(os.environ), "cwd": os.getcwd()}}))
    out.write("\\n")
os.execv({git!r}, ["git", *sys.argv[1:]])
"""


def _install_git_recorder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    real = shutil.which("git")
    assert real is not None
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "git-calls.jsonl"
    wrapper = bin_dir / "git"
    wrapper.write_text(_WRAPPER.format(python=sys.executable, log=str(log), git=real))
    wrapper.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return log


def _calls(log: Path) -> list[dict[str, Any]]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text("utf-8").splitlines() if line]


def _child_leaks(call: dict[str, Any], forbidden: list[str], broker: str) -> list[str]:
    """Where in one git child's argv and environment a forbidden form appears. The broker token
    is allowed **nowhere** (oaf-engines#133): a broker call carries a lease of the harness's proxy
    instead."""
    leaks = [f"argv: {form[:6]}…" for arg in call["argv"] for form in forbidden if form in arg]
    leaks += ["argv: broker token" for arg in call["argv"] if broker in arg]
    for name, value in call["env"].items():
        leaks += [f"env {name}: {form[:6]}…" for form in forbidden if form in value]
        if broker in value:
            leaks.append(f"env {name}: broker token")
    return leaks


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=git_env(cwd.parent / "home"),
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout


@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_tool_loop_on_three_protocols(tmp_path: Path, protocol: str) -> None:
    """The demo's run, on each protocol the descriptor declares: clone, list, write, open the
    pull request, answer. Each protocol's real adapter speaks its own wire shape through the
    broker's provider route; the broker swaps the broker token for the provider key."""
    with forge(tmp_path, protocol=protocol) as f:
        outcome, sink, spec = await _run(f)

        assert outcome.outcome == "finished", sink.events
        # The model was offered the four tools, under their wire names, on every turn.
        assert [s["tools"] for s in f.model.seen] == [
            ["files_list", "files_read", "files_write", "git_open_pull_request"]
        ] * 4
        # It received each tool result before the next turn, the box's token never, and the
        # provider key only because the broker injected it.
        assert [len(s["results"]) for s in f.model.seen] == [0, 1, 2, 3]
        for seen in f.model.seen:
            assert seen["key"] and all(PROVIDER_KEY in value for value in seen["key"])
            assert f.broker_token.get_secret_value().encode() not in seen["body"]

        completed = [e.payload for e in sink.events if e.type == "run.tool_call.completed"]
        assert [c["tool_id"] for c in completed] == [
            "files.list",
            "files.write",
            "git.open_pull_request",
        ]
        assert all("error" not in c for c in completed), completed
        assert sorted(completed[0]["output"]["paths"]) == ["README.md", "src/app.py"]
        assert sink.types.count("run.input.marked_untrusted") == 1

        # Exactly one pull request, from the run's branch into main, adding HELLO.md.
        (pull,) = f.pulls()
        assert (pull["head"]["ref"], pull["base"]["ref"]) == (f.branch, BASE_REF)
        head = f.remote_branches()[f.branch]
        assert "main" in f.remote_branches()
        produced = sink.payload_of("run.output.produced")
        assert produced["data"]["pull_request"] == {
            "number": pull["number"],
            "url": pull["html_url"],
            "branch": f.branch,
            "head_sha": head,
        }
        assert produced["answer"] == "I added HELLO.md and opened a pull request."
        repo = Path(spec.checkout.path)  # type: ignore[union-attr]
        assert (repo / "HELLO.md").read_text() == "hello\n"


@pytest.mark.parametrize("route_auth", ["oauth", "api_key"])
async def test_run_through_connection_routes_that_name_their_auth(
    tmp_path: Path, route_auth: RouteAuth
) -> None:
    """oaf-runner#5: M05 names each connection route's ``auth`` and the broker holds it. The
    engine's clone, tools and pull request go through either kind of route unchanged."""
    with forge(tmp_path, route_auth=route_auth) as f:
        held = f.broker._routes.values()
        assert {route.auth for route in held if route.connection_id is not None} == {route_auth}
        outcome, sink, _ = await _run(f)
        assert outcome.outcome == "finished", sink.events
        assert len(f.pulls()) == 1


async def test_checkout_clones_the_run_branch_from_base_ref_with_hooks_off(tmp_path: Path) -> None:
    with forge(tmp_path) as f:
        outcome, _, spec = await _run(f)
        assert outcome.outcome == "finished"
        repo = Path(spec.checkout.path)  # type: ignore[union-attr]
        assert repo == f.workspace / "repo"
        assert _git(repo, "symbolic-ref", "HEAD").strip() == f"refs/heads/{f.branch}"
        assert _git(repo, "config", "--local", "core.hooksPath").strip() == "/dev/null"
        # A single-branch clone of base_ref (``--depth`` implies it; the forge's one-commit history
        # is shallower than 50, so git writes no ``shallow`` file to check the depth by).
        remotes = _git(repo, "for-each-ref", "--format=%(refname)", "refs/remotes").split()
        assert set(remotes) - {"refs/remotes/origin/HEAD"} == {"refs/remotes/origin/main"}
        assert (f.workspace / "home").is_dir()


async def test_no_credential_in_git_config_or_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After the whole run — clone, ls-remote, push and pull request — no form of the forge's
    token or the provider key is in **any git child's argv or environment**, in git config at any
    level (system, global under the box's ``HOME``, repository), in the remote URL, in any file in
    the workspace, or in this process's environment. The broker token is in no git child at all: a
    broker call carries a lease of the harness's proxy (oaf-engines#133).

    Every git child is recorded by a ``git`` wrapper on ``PATH``. Two controls prove the scans
    bite: an encoded form passed to one git child through its environment is reported, and so is a
    Basic header planted in a workspace file.
    """
    log = _install_git_recorder(tmp_path, monkeypatch)
    with forge(tmp_path) as f:
        home = f.workspace / "home"
        # The box's own HOME (images/minimal/Dockerfile): the tool library's git children use it.
        monkeypatch.setenv("HOME", str(home))
        env_before = dict(os.environ)
        outcome, _, spec = await _run(f)
        assert outcome.outcome == "finished"
        assert dict(os.environ) == env_before
        broker = f.broker_token.get_secret_value()
        forbidden = [*_forms(TOKEN), *_forms(PROVIDER_KEY), *_forms(broker)[1:3]]

        # Every git child the box ran (HOME is the box's; the forge's own git runs under its root).
        box_calls = [c for c in _calls(log) if c["env"].get("HOME") == str(home)]
        commands = {
            c["argv"][c["argv"].index(a)]
            for c in box_calls
            for a in c["argv"]
            if a in {"clone", "ls-remote", "push", "commit", "checkout"}
        }
        assert {"clone", "ls-remote", "push", "commit", "checkout"} <= commands, commands
        leaks = {i: _child_leaks(c, forbidden, broker) for i, c in enumerate(box_calls)}
        assert not any(leaks.values()), leaks
        # Network commands carried a lease, and only those did: a token that is not the broker
        # token, and the git route rewritten to the harness's proxy. The control that the scan
        # above read the environments of the commands that reach the broker.
        with_header = [c for c in box_calls if "GIT_CONFIG_VALUE_0" in c["env"]]
        assert {a for c in with_header for a in c["argv"]} >= {"clone", "ls-remote", "push"}
        proxied = f"{harness_proxy(f.url).base_url}/c/{CONNECTION_ID}.github_git"
        for call in with_header:
            env = call["env"]
            config = {
                env[f"GIT_CONFIG_KEY_{i}"]: env[f"GIT_CONFIG_VALUE_{i}"]
                for i in range(int(env["GIT_CONFIG_COUNT"]))
            }
            header = config.pop("http.extraHeader")
            assert header.startswith("Authorization: Bearer ") and broker not in header
            # The lease covers the run's repository on the route, not the whole route.
            assert config == {f"url.{proxied}.insteadOf": f.checkout().remote}
        assert harness_proxy(f.url).live_leases() == 0

        repo = Path(spec.checkout.path)  # type: ignore[union-attr]
        remote = _git(repo, "remote", "get-url", "origin").strip()
        assert remote == f.checkout().remote
        assert "@" not in remote.split("//", 1)[1]
        # Git config at every level a git in the box would read, with the box's HOME.
        shown = subprocess.run(
            ["git", "config", "--list", "--show-origin"],
            cwd=repo,
            env={"PATH": os.environ["PATH"], "HOME": str(home), "LC_ALL": "C"},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for text in (shown, (repo / ".git" / "config").read_text()):
            assert "extraheader" not in text.lower()
            assert "authorization" not in text.lower()
            assert not [form for form in [*forbidden, broker] if form in text]

        def scan(root: Path) -> list[str]:
            found: list[str] = []
            for path in root.rglob("*"):
                if path.is_file() and not path.is_symlink():
                    data = path.read_bytes()
                    if any(form.encode() in data for form in [*forbidden, broker]):
                        found.append(str(path))
            return found

        assert scan(f.workspace) == []
        assert not [k for k, v in os.environ.items() if any(form in v for form in forbidden)]

        # Control 1: an encoded form handed to a git child through its environment is reported.
        planted_env = {**os.environ, "OAF_PLANTED": _forms(TOKEN)[2]}
        subprocess.run(["git", "--version"], env=planted_env, capture_output=True, check=True)
        planted = [c for c in _calls(log) if "OAF_PLANTED" in c["env"]]
        assert len(planted) == 1
        found = _child_leaks(planted[0], forbidden, broker)
        assert found and all(leak.startswith("env OAF_PLANTED:") for leak in found)
        # Control 2: the file scan finds a planted Basic header.
        netrc = home / ".netrc"
        netrc.write_text(_forms(TOKEN)[2])
        assert scan(f.workspace) == [str(netrc)]


async def test_no_provider_key_or_github_token_in_events_or_logs(tmp_path: Path) -> None:
    """Both upstreams repeat, in every encoded form, the credential the broker injected: the
    model in a tool argument and in its answer, the forge inside the pull request it returns. The
    box never holds either secret, so only the broker's redaction stands between them and the
    run's events; every event payload, the outcome, the engine's log and what went back to the
    model must hold none of their forms. The control: the redaction marker is where the echoes
    were, so the stimulus reached the engine."""
    with forge(tmp_path, echo_secrets=True) as f:
        outcome, sink, _, engine = await _run_engine(f)
        assert outcome.outcome == "finished", sink.events
        # The forms M10 section 3 has the broker redact (S10-3), for both secrets.
        forbidden = [*injected_secret_forms(TOKEN), *injected_secret_forms(PROVIDER_KEY)]
        written = "\n".join(
            [
                json.dumps([e.model_dump(mode="json") for e in sink.events], default=str),
                json.dumps(outcome.model_dump(mode="json"), default=str),
                *engine.logged,
                *(s["body"].decode("utf-8", "replace") for s in f.model.seen),
            ]
        )
        assert not [form[:8] for form in forbidden if form in written]
        pull = sink.payload_of("run.output.produced")["data"]["pull_request"]
        assert REDACTED in pull["url"]
        assert REDACTED in sink.payload_of("run.output.produced")["answer"]
        writes = [
            e.payload
            for e in sink.events
            if e.type == "run.tool_call.completed" and e.payload["tool_id"] == "files.write"
        ]
        assert REDACTED in writes[0]["input"]["content"]


async def test_a_wrong_token_fails_the_checkout_and_no_turn_is_taken(tmp_path: Path) -> None:
    """The forge answers 401 to ``info/refs``: ``failed(git.checkout_failed)``, no model call.
    The three-protocol run above, with the right token, is the control: the forge serves the clone,
    so the 401 here is the token's."""
    with forge(tmp_path, forge_token="ghp_wrongPlantedToken0000000000000000000") as f:
        outcome, sink, _ = await _run(f)
        assert outcome.outcome == "failed"
        assert outcome.code == "git.checkout_failed"
        assert "401" in outcome.message
        assert sink.types == ["run.engine.started", "run.engine.failed"]
        assert f.model.seen == []
        assert f.pulls() == []
