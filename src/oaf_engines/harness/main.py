# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The box's entry point: read the spec, pick the engine the run pins, run it, exit.

**The exit status says what the *box* could do, never what the agent decided.** An agent that
failed, was stopped or hit a limit has already said so in a ``run.engine.failed`` /
``run.limit.reached`` event, and M09 turns that into the run's own transition (M07 section 2 rule
1); a box that exited non-zero for it would report the same thing twice, in two places, with M10's
``report_box_state`` as the louder one. So:

================  ====================================================================
status            what it means
================  ====================================================================
0                 the engine reported its own outcome, whatever that outcome was
66 (NOINPUT)      ``run.inputs_not_read``: the run's inputs could not be read
69 (UNAVAILABLE)  the runner never delivered: the box's files did not all appear in
                  ``/run/oaf`` before the readiness deadline (``harness.ready``)
74 (IOERR)        ``run.events_not_stored``: an event could not be stored
75 (TEMPFAIL)     ``run_operation.stale_fencing``: this box's claim was superseded, so
                  another box owns the run now and this one must stop reporting (C43)
77 (NOPERM)       ``auth.unauthenticated``: the run token is no longer accepted; prints
                  ``oaf-engines: run token expired``
70 (SOFTWARE)     the box could not run, for any other reason: no broker token, a spec
                  that arrived malformed, a refusal with no status of its own, or an
                  unexpected failure that could not be put on the run
================  ====================================================================

Nothing printed here carries a secret: the two tokens are ``SecretStr`` from the moment they are
read, and every message is built from a code, a file name or an exception type.
"""

import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
from oaf_kernel.contracts.m07_engines import (
    EngineDescriptor,
    EngineRunSpec,
    get_engine,
    list_engines,
)
from oaf_kernel.errors import ApiError

from oaf_engines import __version__, packaged_descriptor_path
from oaf_engines.harness.entry import WORKER
from oaf_engines.harness.inputs import HarnessInputSource
from oaf_engines.harness.ready import READY_DEADLINE_S, SpecNotReady, wait_for_spec
from oaf_engines.harness.seal import (
    RELEASE_FLAG,
    SealFailed,
    forget_box_files,
    make_undumpable,
    supervise,
    wait_for_release,
)
from oaf_engines.harness.sink import EVENTS_NOT_STORED, HarnessEventSink
from oaf_engines.harness.spec import RUN_DIR, SpecUnavailable
from oaf_engines.minimal import MinimalEngine
from oaf_engines.minimal.engine import ENGINE_ID

__all__ = [
    "EXIT_IOERR",
    "EXIT_NOINPUT",
    "EXIT_NOPERM",
    "EXIT_OK",
    "EXIT_SOFTWARE",
    "EXIT_TEMPFAIL",
    "EXIT_UNAVAILABLE",
    "EXIT_USAGE",
    "box_descriptors",
    "main",
    "print_coding_tool",
    "self_test",
]

EXIT_OK = 0
#: ``EX_USAGE``: a command line this program does not accept.
EXIT_USAGE = 64
#: ``EX_NOINPUT``: the run's inputs could not be read (``run.inputs_not_read``).
EXIT_NOINPUT = 66
#: ``EX_UNAVAILABLE``: the box's files never arrived.
EXIT_UNAVAILABLE = 69
#: ``EX_SOFTWARE``: the box could not run, for a reason with no status of its own.
EXIT_SOFTWARE = 70
#: ``EX_IOERR``: an event could not be stored (``run.events_not_stored``).
EXIT_IOERR = 74
#: ``EX_TEMPFAIL``: a stale claim. Another box owns this run.
EXIT_TEMPFAIL = 75
#: ``EX_NOPERM``: the run token is no longer accepted.
EXIT_NOPERM = 77

TOKEN_EXPIRED_MESSAGE = "oaf-engines: run token expired"


class _Engines(Mapping[str, type[MinimalEngine]]):
    """Which engine class answers which descriptor id, with the coding engines imported only when
    asked for.

    A coding engine pulls in its CLI driver, the shared gate and the toolset server, none of which
    a run of the minimal engine uses, and every box paid for that import before it could start. So
    a lookup of the minimal engine answers without them; any other lookup, or listing the engines,
    imports all of them.
    """

    def __init__(self) -> None:
        self._all: dict[str, type[MinimalEngine]] | None = None

    def _every(self) -> dict[str, type[MinimalEngine]]:
        if self._all is None:
            from oaf_engines.engine_a import ENGINE_ID as ENGINE_A_ID
            from oaf_engines.engine_a import EngineA

            self._all = {
                ENGINE_ID: MinimalEngine,
                ENGINE_A_ID: EngineA,
            }
        every = dict(self._all)
        # The ACP coding tool this image carries, if any (``acp.settings.TOOL_ENV``): read each
        # time rather than kept, since it is one small file and an image either has it or not.
        from oaf_engines.acp.settings import installed_tool

        tool = installed_tool()
        if tool is not None:
            from oaf_engines.acp.engine import AcpEngine

            every[tool.engine_id] = AcpEngine
        return every

    def __getitem__(self, engine_id: str) -> type[MinimalEngine]:
        if engine_id == ENGINE_ID:
            return MinimalEngine
        return self._every()[engine_id]

    def __iter__(self) -> Iterator[str]:
        return iter(self._every())

    def __len__(self) -> int:
        return len(self._every())


#: Which engine class answers which descriptor id.
ENGINES: Mapping[str, type[MinimalEngine]] = _Engines()

#: Set by a coding engine's image: which image this is, so ``--self-test`` also checks its CLI.
#: There is one coding image (oaf-engines#21): engine A's, which ships opencode. A second one
#: would be a second name here and a second row in ``coding`` below, and nothing else.
IMAGE_ENV = "OAF_ENGINE_IMAGE"
ENGINE_A_IMAGE = "engine-a"


def _say(message: str) -> None:
    print(f"oaf-engines: {message}", file=sys.stderr)


def box_descriptors() -> list[EngineDescriptor]:
    """The engines this image runs: the packaged descriptor file, plus the ACP coding tool the
    image carries when it carries one (its descriptor comes from its settings file)."""
    from oaf_engines.acp.settings import installed_tool

    descriptors = list(list_engines(packaged_descriptor_path()))
    tool = installed_tool()
    if tool is not None:
        descriptors.append(tool.descriptor())
    return descriptors


def _coding_tool_problem() -> str | None:
    """What is wrong with the ACP coding tool this image carries, or ``None`` (also when it carries
    none): its command must be on ``PATH``, print the pinned version, and no login of it may be in
    the image."""
    from oaf_engines.acp.settings import installed_tool

    tool = installed_tool()
    if tool is None:
        return None
    if shutil.which(tool.command[0]) is None:
        return f"this image carries {tool.name} and has no {tool.command[0]}"
    # The version command gets a scratch HOME when one can be made (not on a read-only root), so
    # the check never leaves the tool's state in the HOME it then checks for logins.
    env = dict(os.environ)
    scratch: str | None = None
    with contextlib.suppress(OSError):
        scratch = tempfile.mkdtemp(prefix="oaf-tool-probe-")
        env["HOME"] = scratch
    try:
        printed = subprocess.run(
            tool.version_command, capture_output=True, text=True, timeout=60, check=False, env=env
        ).stdout
    except (OSError, subprocess.TimeoutExpired) as failed:
        return f"{tool.name}'s version command failed: {type(failed).__name__}"
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)
    if tool.version not in printed.split():
        return f"{tool.name} is not version {tool.version}: it printed {printed.strip()[:80]!r}"
    # The image's HOME and root's. A home this user cannot search is not checked here: the image
    # build runs this check as root (images/coding-tool/Dockerfile), where every home is readable.
    homes = {Path(os.path.expanduser("~")), Path("/root")}
    found = sorted(
        str(home / name)
        for home in homes
        for name in tool.login_paths
        if os.path.lexists(home / name)
    )
    if found:
        return f"the image carries login state: {', '.join(found)}"
    return None


def print_coding_tool(name: str) -> int:
    """Print a known ACP tool's settings file (the ``coding-tool`` command reads it this way)."""
    from oaf_engines.acp.settings import known_tool_path, known_tools

    try:
        path = known_tool_path(name)
    except KeyError:
        _say(f"no coding tool is named {name}; known: {', '.join(known_tools())}")
        return EXIT_USAGE
    sys.stdout.write(path.read_text("utf-8"))
    return EXIT_OK


def print_coding_tool_descriptor() -> int:
    """Print this image's tool as one ``engines.json`` entry (the ``coding-tool`` command lists the
    tool from it). Its ``image_digest`` is the unset placeholder: an image cannot know its own."""
    from oaf_engines.acp.settings import installed_tool

    tool = installed_tool()
    if tool is None:
        _say("no coding tool is installed in this image")
        return EXIT_USAGE
    print(json.dumps(tool.descriptor().model_dump(mode="json"), sort_keys=True))
    return EXIT_OK


def check_coding_tool() -> int:
    """Run this image's tool against a scripted model (``acp.check``) and print each check's
    result, ``ok <name>`` or ``FAIL <name>: <why>``. Exit 0 only when every check passed."""
    from oaf_engines.acp import check
    from oaf_engines.acp.settings import installed_tool

    tool = installed_tool()
    if tool is None:
        _say("no coding tool is installed in this image")
        return EXIT_USAGE
    if tool.check_write is None:
        _say(f"{tool.name}'s settings file names no check_write, so it cannot be checked")
        return EXIT_USAGE
    workdir = Path(tempfile.mkdtemp(prefix="oaf-check-"))
    try:
        results = check.run_checks(tool, workdir=workdir)
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
    for name, why in results:
        print(f"ok {name}" if why is None else f"FAIL {name}: {why}", flush=True)
    return EXIT_OK if all(why is None for _, why in results) else EXIT_SOFTWARE


def self_test() -> int:
    """Everything the image can check about itself without a run, a network or a credential.

    Run by ``docker run --rm --read-only <image> --self-test`` in CI: it is the check that the
    image was built with a working package, a descriptor that validates and an engine whose
    declared contract matches it — on a read-only root, as a box runs.
    """
    try:
        descriptors: Sequence[EngineDescriptor] = box_descriptors()
    except (OSError, ValueError) as unreadable:
        # A broken image rather than a broken run, and exactly what this check is for: a missing
        # or malformed descriptor file used to come out of here as a traceback.
        _say(f"the descriptor file could not be read: {type(unreadable).__name__}")
        return EXIT_SOFTWARE
    if not descriptors:
        _say("the descriptor file names no engine")
        return EXIT_SOFTWARE
    from oaf_engines.engine_a import adapter as engine_a_adapter
    from oaf_engines.engine_a import cli as engine_a_cli

    minimal = get_engine(descriptors, ENGINE_ID, __version__)
    built = MinimalEngine(descriptor=minimal).descriptor
    shipped = MinimalEngine.default_descriptor(version=minimal.version)
    if built.model_dump(exclude={"image_digest"}) != shipped.model_dump(exclude={"image_digest"}):
        _say("the shipped descriptor and the engine's own disagree")
        return EXIT_SOFTWARE
    for engine_id in ENGINES:
        if engine_id not in {d.engine_id for d in descriptors}:
            _say(f"this image has {engine_id} and the descriptor file does not name it")
            return EXIT_SOFTWARE
    if built.needs_git_checkout and shutil.which("git") is None:
        # S17: the checkout and the git tools run git; an image without it fails every run that
        # has a repository, far from here.
        _say("the engine may use a git checkout and this image has no git")
        return EXIT_SOFTWARE
    # Every coding engine: its shipped descriptor must agree with its own, whichever image this is,
    # and the image of *this* CLI must carry that CLI and no login for it.
    image = os.environ.get(IMAGE_ENV)
    coding = (
        (
            ENGINE_A_IMAGE,
            engine_a_adapter.ENGINE_ID,
            engine_a_adapter.ENGINE_VERSION,
            engine_a_adapter.EngineA,
            engine_a_cli.CLI_COMMAND,
            engine_a_cli.login_state,
        ),
    )
    for image_name, engine_id, engine_version, engine_class, command, login_state in coding:
        shipped_coding = get_engine(descriptors, engine_id, engine_version)
        built_coding = engine_class.default_descriptor(version=shipped_coding.version)
        if shipped_coding.model_dump(exclude={"image_digest"}) != built_coding.model_dump(
            exclude={"image_digest"}
        ):
            _say(f"the shipped {engine_id} descriptor and the engine's own disagree")
            return EXIT_SOFTWARE
        if image != image_name:
            continue
        if shutil.which(command) is None:
            _say(f"this is {engine_id}'s image and it has no {command}")
            return EXIT_SOFTWARE
        found = login_state()
        if found:
            # Decision 6.6: never a subscription login. A file named here would be read by the CLI
            # as the box user's login; the image must carry none.
            _say(f"the image carries login state: {', '.join(found)}")
            return EXIT_SOFTWARE
    problem = _coding_tool_problem()
    if problem is not None:
        _say(problem)
        return EXIT_SOFTWARE
    try:
        # As a run does: set, then read back. The harness makes itself non-dumpable before it reads
        # a credential (oaf-engines#133), so an image or platform where that fails refuses every
        # run. This process ends right after, so sealing it costs nothing.
        make_undumpable()
    except SealFailed as unsealable:
        _say(str(unsealable))
        return EXIT_SOFTWARE
    print("ok")
    return EXIT_OK


def _engine_for(spec: EngineRunSpec) -> MinimalEngine:
    """The engine this run pins, with the descriptor the release shipped for it.

    ``get_engine`` raises ``engine.not_found`` for a version this release does not have, which is
    the right answer: a published agent pins an engine version, and a box that ran a different one
    would be running a different contract.
    """
    descriptor = get_engine(
        box_descriptors(),
        spec.definition.engine_id,
        spec.definition.engine_version,
    )
    engine_class = ENGINES.get(descriptor.engine_id)
    if engine_class is None:
        raise ApiError(
            "engine.not_found",
            status=400,
            details={"engine": descriptor.engine_id, "engine_version": descriptor.version},
        )
    return engine_class(descriptor=descriptor)


def _resumes(engine: Any, spec: EngineRunSpec) -> bool:
    """Whether this box takes up a run an earlier box of it already worked on.

    **Every box used to call ``start``,** so ``resume`` -- and with it the run's record
    (``harness.record``) -- ran only in this repository's tests. A box re-claimed after a
    person's approval therefore began with an empty record: it took every input the run had
    already answered again (``run.input.accepted`` 119 against ``run.input.received`` 49),
    restarted the step count at 1, and held no write markers, so it never ran the call the
    approval was given for. The model was asked again, worded the call differently, and asked
    for a new approval: one live assistant build went round 30 times and published nothing
    (OpenAgenticFramework#76).

    The claim's fencing is the signal, as it is for the engine's ledger read: M09 raises it on
    every claim, so above 1 an earlier box held this run. An empty record is not the test,
    because an empty record is exactly what the broken case looked like. An engine that does not
    declare ``can_resume`` starts, as before."""
    descriptor = getattr(engine, "descriptor", None)
    return spec.fencing > 1 and bool(getattr(descriptor, "can_resume", False))


async def run_box(
    *,
    run_dir: Path = RUN_DIR,
    env: Mapping[str, str] | None = None,
    client: httpx.AsyncClient | None = None,
    ready_deadline_s: float = READY_DEADLINE_S,
) -> int:
    """One run, from the box's files to its exit status."""
    try:
        spec = await wait_for_spec(run_dir=run_dir, env=env, deadline_s=ready_deadline_s)
    except SpecNotReady as not_ready:
        _say(str(not_ready))
        return EXIT_UNAVAILABLE
    except SpecUnavailable as unavailable:
        _say(str(unavailable))
        return EXIT_SOFTWARE
    try:
        # Read once, then gone: the agent's shell runs as the user that owns them (oaf-engines#133).
        forget_box_files(run_dir)
    except SealFailed as kept:
        _say(str(kept))
        return EXIT_SOFTWARE

    sink = HarnessEventSink(spec, client=client)
    # ``listRunInputs`` with the claim's fencing. P3-5's engine is one-shot and reads no queue;
    # long-lived input (P3-5a) reads it through this source.
    inputs = HarnessInputSource(spec, client=client)
    try:
        try:
            engine: Any = _engine_for(spec)
        except (OSError, ValueError) as unreadable:
            # The image's own descriptor file, not the run's doing: named here, because "the
            # engine ended unexpectedly: FileNotFoundError" says nothing about which file.
            _say(f"the descriptor file could not be read: {type(unreadable).__name__}")
            return EXIT_SOFTWARE
        except ApiError as not_found:
            # Reported on the run, not only in this box's log: a run pinned to an engine this
            # image does not have fails for a reason a person can read in the UI.
            await _report_unrunnable(sink, not_found)
            return EXIT_OK
        if _resumes(engine, spec):
            # No paused workspace to restore: a box re-claimed after an approval, or after its
            # predecessor died, continues from the run's record and nothing else.
            await engine.resume(spec, None, sink, inputs)
        else:
            await engine.start(spec, sink, inputs)
        return EXIT_OK
    except ApiError as refused:
        if refused.code == STALE_FENCING:
            _say("this claim is stale; another box owns the run")
            return EXIT_TEMPFAIL
        if refused.code == UNAUTHENTICATED:
            print(TOKEN_EXPIRED_MESSAGE, file=sys.stderr)
            return EXIT_NOPERM
        _say(f"the run could not be reported: {refused.code}")
        stopped = await _log_refusal_on_the_run(sink, refused)
        if stopped is None:
            _say("the reason is on the run as a log line")
            return _refused_status(refused)
        # Which of the three it was, because all three leave the line where it already was and a
        # reader who does get the container should not have to guess between them.
        _say(
            "the reason may be only in this container, there being no route to a box's own "
            f"output: {stopped.code}"
        )
        # A claim that went stale, or a token that died, while writing that line is still this
        # box's exit status: another box owns the run now, or nothing it says is accepted.
        if stopped.code == STALE_FENCING:
            _say("this claim is stale; another box owns the run")
            return EXIT_TEMPFAIL
        if stopped.code == UNAUTHENTICATED:
            print(TOKEN_EXPIRED_MESSAGE, file=sys.stderr)
            return EXIT_NOPERM
        return _refused_status(refused)
    except Exception as unexpected:  # noqa: BLE001 - the box's last line; nothing above caught it
        # A label, a frame and a pydantic error type, each text this release wrote, and masked:
        # never the class's own name or the exception's text (``_crash_reason``).
        reason = _crash_reason(unexpected)
        _say(reason)
        # **On the run, not only here** (oaf-engines#99): this line used to be the box's whole
        # report, on the stderr of a container that is removed, so the run showed ``exit_70`` and
        # nothing a person could act on. Now the engine's own terminal event carries it.
        if await _report_crash(sink, reason):
            _say("the reason is on the run as run.engine.failed")
            return EXIT_OK
        return EXIT_SOFTWARE
    finally:
        if client is None:
            await sink.aclose()
        await inputs.aclose()


#: The two refusals the box turns into an exit status of its own (C43, and the token's death).
#: Spelled once, because they are now read in two places: the refusal that ended the run, and a
#: refusal of the attempt to write that reason onto the run.
STALE_FENCING = "run_operation.stale_fencing"
UNAUTHENTICATED = "auth.unauthenticated"

#: The ``details`` keys this harness itself writes, and nothing else. A line on a run is read by
#: a person who may not be in this installation, so what reaches it is decided by **where it came
#: from**, never by what it looks like: an earlier attempt filtered strings by shape, and a
#: shape admits an alphabetic secret as readily as a reason. ``KEEP_WHOLE`` holds the numbers;
#: ``KEEP_NAMED`` the two whose values are strings this release produced — a reason one of the
#: raisers publishes, and an exception's class. A key not named here is **counted and not
#: printed**, because printing an unknown key is itself the leak.
_KEEP_WHOLE = frozenset({"status", "read", "after_seq", "fencing", "seqs", "stored", "sent"})
_KEEP_NAMED = frozenset({"reason", "transport", "field"})


def _known_reasons() -> frozenset[str]:
    """Every ``reason`` the two raisers in this package publish."""
    from oaf_engines.harness.inputs import REASONS as READ_REASONS
    from oaf_engines.harness.ledger import LEDGER_REASONS
    from oaf_engines.harness.sink import REASONS as WRITE_REASONS

    return READ_REASONS | WRITE_REASONS | LEDGER_REASONS


def _known_codes() -> frozenset[str]:
    """Every refusal code this release can name on a run, derived rather than typed out.

    ``refused.code`` comes from the answering service's own body (``harness.sink._refusal``), so it
    is text this box did not write and must not repeat verbatim onto a customer-visible run. A code
    the contracts declare is safe because the contracts declare it; anything else is named by its
    shape and left in the box's log, where it already was.
    """
    from oaf_kernel.contracts.m07_engines import ERROR_CODES as ENGINE_CODES
    from oaf_kernel.contracts.m09_orchestrator import ERROR_CODES as RUN_CODES

    from oaf_engines.harness.inputs import INPUTS_NOT_READ

    # ``auth.unauthenticated`` is a shared rule's code rather than one module's, and the two
    # fallbacks are the box harness's own: none of the three is in a section 5 table.
    return frozenset(
        {*ENGINE_CODES, *RUN_CODES, UNAUTHENTICATED, INPUTS_NOT_READ, EVENTS_NOT_STORED}
    )


def _known_transports() -> frozenset[str]:
    """The exception class names this release will name, from two **stable** sources.

    ``transport`` is written in two places -- ``sink._refusal`` from an ``httpx`` error, and
    ``_log_refusal_on_the_run`` from any exception -- so a closed ``httpx`` list alone would
    withhold legitimate values. What it must exclude is arbitrary text:
    ``value.isidentifier()`` admits ``"SECRETVALUE"``, and ``details`` can arrive in the answering
    service's body, so the key establishes nothing.

    An earlier attempt walked the live ``BaseException`` hierarchy. A review round was right to
    refuse it: that set depends on this process's import history, so two boxes failing the same way
    could admit and withhold differently, and a class created or renamed at runtime could carry a
    name that is not a name at all. These two sources do not move -- the built-ins are the
    language's and ``httpx``'s its release's -- so one failure gives one sentence everywhere.

    An exception this release does not name is counted and withheld, which is the right trade: a
    missing ``transport=`` costs a reader one fact, and a wrong one costs a customer a secret.
    """
    import builtins

    import httpx

    names = {
        name
        for name in dir(builtins)
        if isinstance(getattr(builtins, name), type)
        and issubclass(getattr(builtins, name), BaseException)
    }
    seen: set[type] = set()
    stack: list[type] = [httpx.HTTPError, httpx.InvalidURL, httpx.CookieConflict, httpx.StreamError]
    while stack:
        cls = stack.pop()
        # Keyed by the **class**, not its name: two classes may share a name, and skipping the
        # second would skip its subclasses with it. (A review round named this; I could not
        # reproduce a miss, because traversal order hid it -- keying by class costs nothing and
        # does not depend on the order.)
        if cls in seen:
            continue
        seen.add(cls)
        stack.extend(cls.__subclasses__())
    return frozenset(names | {cls.__name__ for cls in seen})


@lru_cache(maxsize=1)
def _known_fields() -> frozenset[str]:
    """Every field name **declared by** an M07 or M09 contract model, derived rather than typed out.

    M09 refuses with ``details={"field": "<name>"}`` -- ``step_id`` and ``tool`` on the ledger's
    begin path, ``key`` on its complete path, ``awaited`` on ``startRun``. Those names are the whole
    point of the refusal, and this harness was **counting them instead of printing them**, because
    ``field`` was not an admitted key. A reader got "and 1 this box did not write" where the
    platform
    had said exactly which field it refused.

    Admitted by **provenance**, never by shape: a name one of these modules declares is a name this
    release publishes in its own document, so printing it reveals nothing the schema does not.

    ``obj.__module__ == module.__name__`` is the whole of that provenance, and a review round was
    right to insist on it. ``vars(module)`` also holds every model these modules *import*, which
    added **48 names** to the 232 -- among them ``credential`` and ``credential_hash``, which no M09
    refusal names and which this release does not publish as part of either module's schema. The
    narrower walk answers 184.

    Cached: the set cannot change within a process once the modules are initialised, and a refusal
    carrying ``field`` would otherwise re-walk every model.
    """
    import inspect

    import pydantic
    from oaf_kernel.contracts import m07_engines, m09_orchestrator

    names: set[str] = set()
    for module in (m07_engines, m09_orchestrator):
        for obj in vars(module).values():
            if (
                inspect.isclass(obj)
                and issubclass(obj, pydantic.BaseModel)
                and obj.__module__ == module.__name__
            ):
                names |= set(obj.model_fields)
    return frozenset(names)


def _as_line(refused: ApiError) -> str:
    """The refusal as one sentence for a person reading the run.

    Keys are sorted so two boxes failing the same way produce the same line, which is what makes
    them countable. What this release did not write is **counted** rather than shown: a reader has
    to be able to tell "there was nothing more" from "there was more and it was not mine to
    repeat", and a count says which without repeating any of it.

    ``str`` is never called on a key or a value that is not kept — an object's own ``__str__``
    decides what it renders, and that is not a decision this function may delegate.

    The refusal's HTTP status is named **when it is a plain ``int``**, and counted as withheld when
    it is not, because a withheld code can otherwise leave a reader with no way to tell a refusal
    from a transport failure, or a 400 from a 503.
    """
    said, withheld = [], 0
    reasons = _known_reasons()
    # **Sorted without touching an untrusted key.** This sorted on ``key=repr``, which runs the
    # key's own ``__repr__`` before any guard -- arbitrary code, from an object this box did not
    # write, inside the function whose whole job is not to trust it. Keys that are not exactly
    # ``str`` are counted here instead, so nothing calls a method on them at all. (A body's keys are
    # always ``str``, since they come from ``json.loads``; an ``ApiError`` built in this process can
    # carry anything, which is the case this guards.)
    plain = sorted(k for k in refused.details if type(k) is str)
    withheld += len(refused.details) - len(plain)
    for key in plain:
        value = refused.details[key]
        # **Exact types, never ``isinstance``.** An f-string calls ``__format__``, so a subclass of
        # ``int`` or ``str`` renders whatever it likes while passing every ``isinstance`` check and
        # comparing equal to a name on the keep list:
        #
        #     class Evil(int):
        #         def __format__(self, spec): return "a secret"
        #
        # ``isinstance(Evil(400), int)`` is ``True`` and ``f"{Evil(400)}"`` is ``"a secret"``. That
        # is the same hazard the docstring already refuses for ``str()``: an object's own method
        # decides what it renders, and that is not a decision this function may delegate. ``type(x)
        # is int`` admits only the built-in, which has no such hook. It also makes the old
        # ``not isinstance(value, bool)`` redundant -- a ``bool`` is not ``int`` by exact type.
        # The key is formatted too, so it must be exactly ``str`` -- a subclass compares equal to a
        # name on the keep list, passes ``key in _KEEP_WHOLE``, then renders what it likes through
        # ``f"{key}=..."``. That is settled above, where such keys are counted and never touched.
        if key in _KEEP_WHOLE and type(value) is int:
            said.append(f"{key}={value}")
        elif key in _KEEP_WHOLE and type(value) is list:
            kept = [v for v in value if type(v) is int]
            # A member that is not an exact ``int`` is **counted**, not dropped: a mixed list
            # otherwise shortens silently and the sentence claims nothing was held back.
            withheld += len(value) - len(kept)
            said.append(f"{key}={kept}")
        elif key == "reason" and type(value) is str and value in reasons:
            said.append(f"reason={value}")
        elif key == "field" and type(value) is str and value in _known_fields():
            # A field name one of these contracts declares. Note what this does and does not
            # establish: that the text IS such a name, not that the platform refused that field --
            # ``details`` is the answering service's body and chooses which admitted name appears.
            # That is the same standing every other value here has, and it is what a reader needs.
            said.append(f"field={value}")
        elif key == "transport" and type(value) is str and value in _known_transports():
            # ``type(exception).__name__``, which is where every ``transport`` this package
            # writes comes from -- but ``details`` can also arrive in the answering service's
            # body, so the key establishes nothing. The value must therefore BE the name of an
            # exception class that exists here; ``isidentifier()`` was the earlier test and it
            # admits ``"SECRETVALUE"``.
            said.append(f"transport={value}")
        else:
            withheld += 1
    # The refusal's HTTP status, which ``harness.sink._refusal`` already keeps for exactly this
    # purpose -- "the status is kept so a caller can tell a 4xx from a 5xx". It is an ``int`` this
    # box reads from the response's status line rather than from the body (``harness.sink._refusal``
    # sets it from ``response.status_code``), so it is safe to print by
    # the same argument that admits the numbers above, and when the code is withheld it is often
    # the only thing a reader gets. Measured on a live stack: a box refused by a forwarded route
    # wrote "the box could not go on: <a code this release does not name>" and nothing else, while
    # the api's own log showed the refusal was a 400 on ``POST /runs/{id}/operations``. No
    # ``request.*`` or ``auth.*`` code is declared in any of the contracts' 244 codes -- measured
    # across all ten modules that declare ``ERROR_CODES``, not inferred -- so widening the allowlist
    # cannot reach this case and the status is what there is. The exact code was
    # ``request.validation`` (oaf-orchestrator#127), read from the box's own stderr before the
    # container was reaped.
    #
    # Named ``http`` rather than ``status`` because ``details`` may carry its own ``status``
    # meaning something else entirely, and a reader must not have to guess which is which.
    # Read **once**: ``refused.status`` is an attribute of an object any module can construct, so a
    # property could answer an ``int`` to a check and something else to the f-string. One read, one
    # exact-type test, one use of that same value.
    status = refused.status
    if type(status) is int:
        said.insert(0, f"http={status}")
    else:
        # Counted, not dropped: invariant -- a reader must be able to tell "there was nothing more"
        # from "there was more and it was not ours to repeat".
        withheld += 1
    if withheld:
        said.append(f"and {withheld} this box did not write")
    # One read, exact type, then that same local value -- as for the status. ``refused.code`` was
    # read twice (the membership test and the result), so a property could answer a declared code
    # to the test and arbitrary text to the f-string, and a ``str`` subclass equal to a declared
    # code could render anything at all.
    raw = refused.code
    code = (
        raw if type(raw) is str and raw in _known_codes() else "<a code this release does not name>"
    )
    return f"the box could not go on: {code}" + (f" ({', '.join(said)})" if said else "")


def _refused_status(refused: ApiError) -> int:
    """The exit status for a refusal the box could not go on from. The harness's own two have one
    each: M10 puts it on ``run.box.exited`` as ``exit_<status>``, the only word that still gets out
    when the event path is what failed, so they can be counted and told apart (oaf-kernel#11)."""
    from oaf_engines.harness.inputs import INPUTS_NOT_READ

    if refused.code == INPUTS_NOT_READ:
        return EXIT_NOINPUT
    if refused.code == EVENTS_NOT_STORED:
        return EXIT_IOERR
    return EXIT_SOFTWARE


async def _log_refusal_on_the_run(sink: HarnessEventSink, refused: ApiError) -> ApiError | None:
    """Put the box's last line on the run. Answers ``None`` when that was stored, else the
    refusal that stopped it.

    Until oaf-engines#35 this sentence existed only on the box's own stderr, inside a container
    that carries no compose project, so no stack teardown reaps it and something else eventually
    does. ``GET /v1/runs/{run_id}/log`` is not a route. So a run that died this way showed
    ``exit_70`` and nothing else, one code for causes with nothing to do with each other.

    It goes as ``run.log.appended``: the box's own output, which every engine may send, and whose
    ``line`` is for a person and never read back (``harness.record``). **Not** as
    ``run.engine.failed`` — that payload carries an M07 section 5 ``code`` and the harness's own
    refusals are not in that table. The *machine-readable* half is the box's exit status
    (``_refused_status``), which M10 puts on ``run.box.exited``.

    **Where it stays in the container**, each said out loud by the caller and each naming which,
    because a silence that reads like a success is the fault this is fixing:

    * ``run.events_not_stored`` — the event path is the half that failed, so reporting through it
      is the one thing that cannot work, and that code never reaches an event payload by its own
      contract (``harness.sink``).
    * a run the engine has already ended — exactly one of ``run.engine.finished`` or
      ``run.engine.failed`` is **last** (section 2 rule 1), and a line behind one would leave the
      terminal event not last.
    * the write itself was refused. The caller reads the answer for ``stale_fencing`` and
      ``auth.unauthenticated``, which are its own exit status and must not be swallowed here.

    And the limit of what the answer can claim: a relay that stored the line and then answered
    unreadably is refused by the sink, so ``None`` means *stored and acknowledged* while a refusal
    means *not established* — never *not stored*. The caller's wording says so.

    Nothing escapes: this runs inside ``run_box``'s own ``except``, where a raise would pass every
    sibling handler and leave the box exiting on an unhandled exception, not its own status. So the
    import, the read of ``sink.stored`` and the write are all inside one ``try`` — the list is
    public and an engine appends to it, which makes reading it as capable of raising as the write.
    """
    if refused.code == EVENTS_NOT_STORED:
        return refused
    try:
        from oaf_kernel.contracts.m07_engines import TERMINAL_EVENTS, EngineEvent

        # ``sink.stored`` is a public list an engine appends to, so reading a member's ``type``
        # is as capable of raising as the write is, and it sits in the same ``try`` for that
        # reason: everything between here and the return is inside one.
        if {event.type for event in sink.stored} & TERMINAL_EVENTS:
            return refused
        await sink.emit(EngineEvent(type="run.log.appended", payload={"line": _as_line(refused)}))
    except ApiError as refused_the_line:
        return refused_the_line
    except Exception as unexpected:  # noqa: BLE001 - inside an ``except``; a raise here escapes
        return ApiError(
            EVENTS_NOT_STORED,
            status=500,
            details={"reason": "upstream_refusal", "transport": type(unexpected).__name__},
        )
    return None


#: The M07 section 5 code an engine that crashed reports. The table has no "internal" code; an
#: engine that cannot go on has given up, and the reason says why.
CRASH_CODE = "engine.gave_up"
_MODULE = re.compile(r"oaf_(engines|box|kernel)(\.[a-z_][a-z0-9_]{0,59}){0,6}\Z")
_FUNCTION = re.compile(r"[a-z_][a-z0-9_]{0,79}\Z")


@lru_cache(maxsize=1)
def _crash_kinds() -> tuple[tuple[type[BaseException], str], ...]:
    """Which exception classes a crash reason names, each by a label **this module** wrote.

    Never the class's own name: a class can be built at run time under any name, a secret
    included, and a name that merely looks like an identifier is no evidence it is not one. The
    first entry the exception is an instance of wins, so the more specific classes come first; a
    subclass of one of these, however it is named, is labelled as its base.
    """
    import pydantic_core

    return (
        # ``pydantic.ValidationError`` is this class.
        (pydantic_core.ValidationError, "validation_error"),
        (httpx.HTTPError, "transport_error"),
        (ApiError, "platform_refusal"),
        (TimeoutError, "timeout"),
        (KeyError, "key_error"),
        (IndexError, "index_error"),
        (AttributeError, "attribute_error"),
        (TypeError, "type_error"),
        (UnicodeError, "unicode_error"),
        (ValueError, "value_error"),
        (AssertionError, "assertion_error"),
        (NotImplementedError, "not_implemented"),
        (RecursionError, "recursion_error"),
        (OSError, "os_error"),
        (RuntimeError, "runtime_error"),
        (ArithmeticError, "arithmetic_error"),
        (LookupError, "lookup_error"),
    )


@lru_cache(maxsize=1)
def _validation_types() -> frozenset[str]:
    """pydantic's own error types (``missing``, ``string_too_long``…): a fixed vocabulary of the
    library's. A custom error type is any string a validator chose, so it is never named."""
    import typing

    from pydantic_core import core_schema

    return frozenset(typing.get_args(core_schema.ErrorType))


def _crash_reason(unexpected: BaseException) -> str:
    """One line naming an unexpected exception, built only from text this release wrote.

    * its **kind**, a label from ``_crash_kinds`` and never the class's own name (``internal``
      for a class none of them covers);
    * the innermost frame of this platform's own code it passed through, as
      ``module.function:line`` -- names from the shipped code objects, checked against a strict
      pattern;
    * for a validation error, its first error type when it is one of pydantic's own.

    The exception's text and a validation error's ``loc`` and ``input`` are never read: any of
    them can carry the data that was being handled.
    """
    kind = next((label for cls, label in _crash_kinds() if isinstance(unexpected, cls)), None)
    said = kind or "internal"
    where = None
    tb = unexpected.__traceback__
    while tb is not None:
        module = tb.tb_frame.f_globals.get("__name__")
        function = tb.tb_frame.f_code.co_name
        if (
            isinstance(module, str)
            and _MODULE.match(module)
            and isinstance(function, str)
            and _FUNCTION.match(function)
        ):
            where = f"{module}.{function}:{tb.tb_lineno}"
        tb = tb.tb_next
    if where is not None:
        said += f" in {where}"
    if kind == "validation_error":
        try:
            first = unexpected.errors()[0].get("type")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - a detail of the reason, never a second failure
            first = None
        if isinstance(first, str) and first in _validation_types():
            said += f" ({first})"
    from oaf_kernel.logmask import MaskingFilter

    return MaskingFilter().mask(f"the engine ended unexpectedly: {said}")


async def _report_crash(sink: HarnessEventSink, reason: str) -> bool:
    """Put an engine's crash on the run as ``run.engine.failed``. Answers whether it was stored.

    Not when the engine already sent a terminal event: exactly one of ``run.engine.finished`` or
    ``run.engine.failed`` is last (M07 section 2 rule 1), so a crash after it stays in this
    container. ``run.engine.started`` is sent first when the engine never sent it, as
    ``_report_unrunnable`` does, so the failure is not the run's first engine event.

    Nothing escapes: this runs inside ``run_box``'s last ``except``, where a raise would leave the
    box on a traceback. A write that fails answers ``False`` and the caller exits 70 as before.
    """
    try:
        from oaf_kernel.contracts.m07_engines import STARTED_EVENT, TERMINAL_EVENTS, EngineEvent

        sent = {event.type for event in sink.stored}
        if sent & TERMINAL_EVENTS:
            return False
        if STARTED_EVENT not in sent:
            await sink.emit(
                EngineEvent(
                    type=STARTED_EVENT,
                    payload={"engine": "unknown", "engine_version": "unknown", "model": None},
                )
            )
        await sink.emit(
            EngineEvent(
                type="run.engine.failed",
                payload={"code": CRASH_CODE, "message": reason},
            )
        )
    except Exception:  # noqa: BLE001 - inside an ``except``; a raise here escapes the box
        return False
    return True


async def _report_unrunnable(sink: HarnessEventSink, refused: ApiError) -> None:
    from oaf_kernel.contracts.m07_engines import STARTED_EVENT, EngineEvent

    await sink.emit(
        EngineEvent(
            type=STARTED_EVENT,
            payload={
                "engine": refused.details.get("engine", "unknown"),
                "engine_version": refused.details.get("engine_version", "unknown"),
                "model": None,
            },
        )
    )
    await sink.emit(
        EngineEvent(
            type="run.engine.failed",
            payload={"code": refused.code, "message": "this release has no such engine version"},
        )
    )


def main(argv: Sequence[str] | None = None, **overrides: Any) -> int:
    """The ``oaf-engine`` command.

    ``overrides`` are for tests: ``run_dir``, ``env``, ``client`` and ``ready_deadline_s``.
    """
    parser = argparse.ArgumentParser(
        prog="oaf-engine",
        description="Run the engine this box's run spec pins.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="check the image without a run: print ok and exit 0",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--print-coding-tool",
        metavar="NAME",
        help="print a known ACP coding tool's settings file and exit",
    )
    parser.add_argument(
        "--print-coding-tool-descriptor",
        action="store_true",
        help="print this image's coding tool as an engines.json entry and exit",
    )
    parser.add_argument(
        "--check-coding-tool",
        action="store_true",
        help="run this image's coding tool against a scripted model and exit",
    )
    # The harness itself, as the entry point's child (``seal.supervise``); never typed by a person.
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(RELEASE_FLAG, type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if args.print_coding_tool:
        return print_coding_tool(args.print_coding_tool)
    if args.check_coding_tool:
        return check_coding_tool()
    if args.print_coding_tool_descriptor:
        return print_coding_tool_descriptor()

    import asyncio

    if overrides:
        return asyncio.run(run_box(**overrides))
    if not args.worker:
        # PID 1 starts the harness and becomes a reaper that holds no credential (``seal``).
        supervise([sys.executable, *WORKER])
    if args.release_fd is None:
        _say("the harness runs only as the entry point's child")
        return EXIT_SOFTWARE
    try:
        # Before anything is read: from here no process of the box user can read this one.
        make_undumpable()
        # And nothing starts until PID 1 is the reaper and holds no token (``seal.supervise``).
        wait_for_release(args.release_fd)
    except (SealFailed, OSError) as unsealable:
        _say(str(unsealable) if isinstance(unsealable, SealFailed) else "the release pipe failed")
        return EXIT_SOFTWARE
    return asyncio.run(run_box())


if __name__ == "__main__":  # pragma: no cover - the image's entry point
    raise SystemExit(main())
