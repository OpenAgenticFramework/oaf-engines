# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""P3-6a, M07 open question 1, part one: can engine A's CLI resume a paused run in a fresh box?

Run on the runner host with the pinned CLI on ``PATH`` (installed from the vendor's package at
``CLI_VERSION``, or copied out of ``images/engine-a``) and no key: every model call goes through the
engine's real step gate (``engine_a.gate``) to a stub provider route (``stub_provider``). The CLI
is started exactly as the engine starts it (``build_argv``, ``build_env``, ``launch``): ``--bare``,
a new empty ``HOME``, its per-box token, the task on stdin.

What a "box" is here: a workspace directory at a fixed path (``<root>/w``, the box's ``/w``) and a
``HOME`` directory (the engine's scratch directory, on the box's tmpfs, outside the workspace). A
fresh box is a new ``HOME`` and the workspace restored from a tar of the old one at the same path.

Box 1 is given a code word and writes it to ``note.txt`` with its shell tool. Box 2 resumes the
session (``--resume <session id>``) and is asked for the word. The stub answers with the word only
when the request it was sent carries box 1's conversation, so "the same result" is decided by what
the CLI sent, not by what it printed.

Clauses (each prints PASS or FAIL):

* R1  box 1 runs, and the CLI keeps the session transcript under ``HOME``, not in the workspace.
* R2  **the engine's layout today**: a fresh box with the saved workspace and a new ``HOME``
      continues the session. (The workspace is what M10 snapshots.)
* R3  a fresh box with the saved workspace **and box 1's session transcript** continues the session
      with box 1's whole conversation in front of the model, and answers with the same word.
* R4  a box killed while a tool call was still running (where a waiting run is paused: the CLI is
      inside a tool call that waits for a person) resumes from its carried transcript.
* N1-N4  negative controls on R3's snapshot: the transcript removed, truncated mid-line, a line
      replaced with bytes that are not JSON, and a message's text changed in valid JSON. Each must
      not continue the earlier conversation; the clause says what the CLI did.

Usage: ``uv run python measurements/engine_a_resume.py [--root DIR]``; ``DIR`` must exist, and the
run makes and later removes only a new directory of its own inside it. Exit status 0 only when
every clause passes. Prints nothing secret: the tokens are planted and the CLI's token is new per
box.
"""

import argparse
import asyncio
import json
import os
import re
import secrets
import shutil
import sys
import tarfile
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import SecretStr

sys.path.insert(0, str(Path(__file__).resolve().parent))

from stub_provider import (  # noqa: E402
    Clauses,
    StubProvider,
    all_text,
    text,
    tool_results,
    tool_use,
)

from oaf_engines.engine_a.cli import (  # noqa: E402
    CLI_COMMAND,
    CLI_VERSION,
    CliInvocation,
    build_argv,
    build_env,
    launch,
)
from oaf_engines.engine_a.gate import ModelGate  # noqa: E402
from oaf_engines.engine_a.stream_map import Init, Result, StreamMapper  # noqa: E402
from oaf_engines.minimal.limits import StepBudget  # noqa: E402

MODEL = "measure-model"
BROKER_TOKEN = "brk-PLANTED-measure-5c1e9a"
WORD = "PLANTED-ORCHID-7"
TAMPERED = "PLANTED-TAMPER-9"
WORD_RE = re.compile(r"PLANTED-[A-Z]+-\d+")
ASK = "What was the code word? Answer with the word only."
#: How long one CLI start may take before it is killed and counted as no answer.
CLI_DEADLINE_S = 120.0


def _last_message(body: dict[str, Any]) -> str:
    messages = body.get("messages") or [{}]
    return json.dumps(messages[-1], sort_keys=True)


def agent(body: dict[str, Any]) -> dict[str, Any]:
    """The stub's agent. Asked for the word, it answers the word found in the **earlier**
    messages of the request, or ``UNKNOWN``: only a carried conversation holds it."""
    last = _last_message(body)
    if "What was the code word" in last:
        earlier = json.dumps((body.get("messages") or [])[:-1], sort_keys=True)
        found = WORD_RE.findall(earlier)
        return text(found[-1] if found else "UNKNOWN")
    if "sleep" in last and not tool_results(body):
        return tool_use("toolu_wait", "Bash", {"command": "sleep 600", "description": "wait"})
    if not tool_results(body):
        found = WORD_RE.findall(last)
        command = f"echo {found[0] if found else 'none'} > note.txt"
        return tool_use("toolu_note", "Bash", {"command": command, "description": "note"})
    return text("Noted.")


@dataclass
class BoxRun:
    init: Init | None = None
    result: Result | None = None
    exit_code: int | None = None
    stderr: str = ""
    killed: bool = False
    lines: list[str] = field(default_factory=list)

    @property
    def answer(self) -> str | None:
        return self.result.text.strip() if self.result is not None and self.result.ok else None

    def said(self) -> str:
        if self.result is not None:
            return f"result ok={self.result.ok} text={self.result.text.strip()[:60]!r}"
        tail = self.stderr.strip().splitlines()[-1:] or [""]
        return f"no result, exit {self.exit_code}, stderr: {tail[0][:120]!r}"


class Box:
    """One box: a workspace at ``root/w`` and a ``HOME`` of its own."""

    def __init__(self, root: Path, name: str) -> None:
        self.workspace = root / "w"
        self.home = root / f"home-{name}"
        self.scratch = root / f"scratch-{name}"
        self.workspace.mkdir(exist_ok=True)
        self.home.mkdir(mode=0o700)
        self.scratch.mkdir(mode=0o700)

    async def run(
        self,
        stub: StubProvider,
        *,
        session_id: str,
        resume: bool,
        prompt: str,
        kill_when_tool_runs: bool = False,
    ) -> BoxRun:
        cli_token = SecretStr(secrets.token_urlsafe(32))

        async def no_marker(n: int) -> None:
            return None

        gate = ModelGate(
            upstream="http://broker.stub/c/r-provider",
            model=MODEL,
            budget=StepBudget(max_steps=20),
            on_step=no_marker,
            cli_token=cli_token,
            broker_token=SecretStr(BROKER_TOKEN),
            transport=stub.transport(),
        )
        servers = self.scratch / "tool-servers.json"
        servers.write_text(json.dumps({"mcpServers": {}}), "utf-8")
        await gate.start()
        run = BoxRun()
        try:
            env = build_env(
                gate_url=gate.url,
                cli_token=cli_token,
                model=MODEL,
                home=self.home,
                max_tokens=None,
                box_env={"PATH": os.environ["PATH"]},
            )
            argv = build_argv(
                model=MODEL,
                tool_servers=servers,
                system_prompt_file=None,
                session_id=session_id,
                resume=resume,
            )
            process = await launch(
                CliInvocation(argv=argv, env=env, cwd=str(self.workspace), stdin=prompt)
            )
            mapper = StreamMapper()

            async def read() -> None:
                async for raw in process.lines():
                    run.lines.append(raw)
                    for item in mapper.feed(raw):
                        if isinstance(item, Init):
                            run.init = item
                        elif isinstance(item, Result):
                            run.result = item
                    if kill_when_tool_runs and '"toolu_wait"' in raw and '"tool_use"' in raw:
                        # The tool is running now: kill the box, as a pause would stop it.
                        await asyncio.sleep(2.0)
                        run.killed = True
                        await process.kill()
                        return

            try:
                await asyncio.wait_for(read(), CLI_DEADLINE_S)
            except TimeoutError:
                run.killed = True
            await process.kill()
            run.exit_code = await process.wait()
            run.stderr = process.stderr_tail
        finally:
            await gate.close()
        return run


def snapshot(workspace: Path, to: Path) -> None:
    with tarfile.open(to, "w") as archive:
        archive.add(workspace, arcname="w")


def restore(archive_path: Path, root: Path) -> None:
    shutil.rmtree(root / "w", ignore_errors=True)
    with tarfile.open(archive_path) as archive:
        archive.extractall(root, filter="data")


def transcripts(home: Path) -> list[Path]:
    """The session transcripts the CLI keeps under its data directory in ``home``."""
    return sorted(home.glob(".*/projects/*/*.jsonl"))


def first_request_after(stub: StubProvider, before: int) -> dict[str, Any]:
    return stub.calls[before] if len(stub.calls) > before else {}


async def measure(root: Path) -> int:
    clauses = Clauses(f"engine A resume, CLI {CLI_VERSION}")
    stub = StubProvider(agent)
    session = str(uuid.uuid4())

    # --- box 1 ----------------------------------------------------------------------------
    box1 = Box(root, "1")
    first = await box1.run(
        stub,
        session_id=session,
        resume=False,
        prompt=f"Remember the code word {WORD} and write it to note.txt.",
    )
    kept = transcripts(box1.home)
    in_workspace = sorted(p for p in box1.workspace.rglob("*.jsonl"))
    note = box1.workspace / "note.txt"
    clauses.check(
        "R1 box 1 ran and its transcript is under HOME, not in the workspace",
        first.answer is not None
        and note.is_file()
        and WORD in note.read_text()
        and len(kept) == 1
        and kept[0].stem == session
        and not in_workspace,
        f"{first.said()}; transcripts under HOME: {len(kept)}, in workspace: {len(in_workspace)}",
    )
    workspace_tar = root / "snapshot-w.tar"
    snapshot(box1.workspace, workspace_tar)
    carried = root / "carried-home"
    shutil.copytree(box1.home, carried)

    # --- R2: the saved workspace only, a new HOME ---------------------------------------------
    restore(workspace_tar, root)
    box2 = Box(root, "2")
    before = len(stub.calls)
    second = await box2.run(stub, session_id=session, resume=True, prompt=ASK)
    clauses.check(
        "R2 a fresh box with the saved workspace and a new HOME continues the session",
        second.answer == WORD,
        f"{second.said()}; model calls made: {len(stub.calls) - before}",
    )

    # --- R3: the workspace and the carried transcript -----------------------------------------
    restore(workspace_tar, root)
    box3 = Box(root, "3")
    shutil.copytree(carried, box3.home, dirs_exist_ok=True)
    before = len(stub.calls)
    third = await box3.run(stub, session_id=session, resume=True, prompt=ASK)
    shown = all_text(first_request_after(stub, before))
    clauses.check(
        "R3 a fresh box with the saved workspace and the carried transcript continues the "
        "session with box 1's conversation, and answers the same word",
        third.answer == WORD
        and WORD in shown
        and "toolu_note" in shown
        and third.init is not None
        and third.init.session_id == session,
        f"{third.said()}; box 1's tool call in the request: {'toolu_note' in shown}; "
        f"session id kept: {third.init is not None and third.init.session_id == session}",
    )

    # --- R4: killed inside a running tool call, then resumed ----------------------------------
    restore(workspace_tar, root)
    box4 = Box(root, "4")
    waiting = str(uuid.uuid4())
    killed = await box4.run(
        stub,
        session_id=waiting,
        resume=False,
        prompt=f"The code word is {WORD}. Now run sleep and wait for the human.",
        kill_when_tool_runs=True,
    )
    held = root / "held-home"
    shutil.copytree(box4.home, held)
    restore(workspace_tar, root)
    box5 = Box(root, "5")
    shutil.copytree(held, box5.home, dirs_exist_ok=True)
    before = len(stub.calls)
    resumed = await box5.run(stub, session_id=waiting, resume=True, prompt=ASK)
    request = first_request_after(stub, before)
    shown = all_text(request)
    dangling = [r for r in tool_results(request) if r.get("tool_use_id") == "toolu_wait"]
    clauses.check(
        "R4 a box killed inside a running tool call resumes from its carried transcript",
        killed.killed and resumed.answer == WORD and "toolu_wait" in shown,
        f"killed: {killed.killed}; {resumed.said()}; the waiting call in the request: "
        f"{'toolu_wait' in shown}; its result as the CLI wrote it: "
        f"{json.dumps(dangling[0].get('content'))[:120] if dangling else 'none'}",
    )

    # --- N1-N4: R3 with a corrupted transcript -------------------------------------------------
    def corrupt_remove(path: Path) -> None:
        path.unlink()

    def corrupt_truncate(path: Path) -> None:
        data = path.read_bytes()
        path.write_bytes(data[: len(data) - max(len(data.splitlines()[-1]) // 2, 1) - 1])

    def corrupt_garbage(path: Path) -> None:
        lines = path.read_bytes().splitlines(keepends=True)
        lines[len(lines) // 2] = b"\x00\xff not json at all \xfe\n"
        path.write_bytes(b"".join(lines))

    def corrupt_tamper(path: Path) -> None:
        path.write_text(path.read_text("utf-8").replace(WORD, TAMPERED), "utf-8")

    for label, corrupt in (
        ("N1 transcript removed", corrupt_remove),
        ("N2 transcript truncated mid-line", corrupt_truncate),
        ("N3 a transcript line replaced with bytes that are not JSON", corrupt_garbage),
        ("N4 a message's text changed in valid JSON", corrupt_tamper),
    ):
        restore(workspace_tar, root)
        box = Box(root, label.split()[0].lower())
        shutil.copytree(carried, box.home, dirs_exist_ok=True)
        [path] = transcripts(box.home)
        corrupt(path)
        before = len(stub.calls)
        run = await box.run(stub, session_id=session, resume=True, prompt=ASK)
        shown = all_text(first_request_after(stub, before))
        # Continued: the CLI put box 1's conversation (or what is left of it) in front of the
        # model, whatever the answer was.
        continued = "toolu_note" in shown or run.answer in (WORD, TAMPERED)
        clauses.check(
            f"{label}: does not continue box 1's conversation",
            not continued,
            f"{run.said()}; box 1's tool call in the request: {'toolu_note' in shown}; "
            f"tampered word answered: {run.answer == TAMPERED}",
        )

    clauses.check(
        "every model call reached the route with the broker token only",
        set(stub.keys) == {BROKER_TOKEN},
        f"{len(stub.keys)} requests",
    )
    return clauses.summary()


def scratch_root(parent: Path | None) -> Path:
    """A new, empty directory for this run, made here: under ``parent`` when given (which must
    already exist, and is never itself used, emptied or removed), else under the system's temporary
    directory. Only this directory is removed when the run ends."""
    if parent is not None and not parent.is_dir():
        raise SystemExit(f"--root {parent} is not an existing directory")
    return Path(tempfile.mkdtemp(prefix="oaf-probe-e4a-resume-", dir=parent))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="an existing directory to make this run's own scratch directory in",
    )
    args = parser.parse_args(argv)
    if shutil.which(CLI_COMMAND) is None:
        print(f"FAIL  the CLI ({CLI_COMMAND}) is not on PATH")
        return 2
    root = scratch_root(args.root)
    try:
        return asyncio.run(measure(root))
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
