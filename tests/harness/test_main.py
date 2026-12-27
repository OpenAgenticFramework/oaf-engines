# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``main()``: the box's entry point, its exit codes and its ``--self-test``.

The exit status is about the **box**, not about the agent: a run that failed has said so in an
event, and M09 owns the run's transition. Only a box that could not report — a stale claim, an
expired token, no spec — exits non-zero.
"""

import asyncio
import ctypes
import json
import sys
import time
from pathlib import Path

import httpx
import pytest
from oaf_kernel.contracts.m07_engines import BoxRoute

from oaf_engines.harness.inputs import HarnessInputSource
from oaf_engines.harness.main import (
    EXIT_IOERR,
    EXIT_NOINPUT,
    EXIT_NOPERM,
    EXIT_OK,
    EXIT_SOFTWARE,
    EXIT_TEMPFAIL,
    EXIT_UNAVAILABLE,
    TOKEN_EXPIRED_MESSAGE,
    main,
    run_box,
)
from oaf_engines.harness.spec import BROKER_TOKEN_ENV
from tests.fixtures import (
    BROKER_BASE_URL,
    BROKER_TOKEN,
    PROVIDER,
    RUN_ID,
    RUN_TOKEN,
    frozen_agent,
    run_spec,
    write_box_files,
)


def _relay(answer) -> tuple[httpx.AsyncClient, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return answer(request)

    return httpx.AsyncClient(transport=httpx.MockTransport(handle)), seen


def _stored(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    return httpx.Response(
        200,
        json={"items": [{"id": f"evt_{i}", "seq": i + 1} for i, _ in enumerate(body["events"])]},
    )


def _refusal(status: int, code: str):
    def answer(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status,
            json={
                "error": {
                    "code": code,
                    "message": "planted",
                    "message_key": f"errors.{code}",
                    "details": {},
                    "request_id": "req_0190c0de00007000800000000000003d",
                }
            },
        )

    return answer


@pytest.fixture(autouse=True)
def _dumpable_again() -> object:
    """``--self-test`` seals the process that runs it, as a run does; this one is pytest."""
    yield
    if sys.platform.startswith("linux"):
        ctypes.CDLL(None).prctl(4, 1, 0, 0, 0)  # PR_SET_DUMPABLE, 1


def test_self_test_prints_ok_and_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    """What ``docker run --rm --read-only <image> --self-test`` runs."""
    assert main(["--self-test"]) == EXIT_OK
    assert capsys.readouterr().out.strip() == "ok"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="prctl is Linux only")
def test_self_test_sets_the_seal_as_a_run_does_not_only_asks() -> None:
    """oaf-engines#133: a platform where ``PR_SET_DUMPABLE`` fails must fail the image check, so
    the check sets it rather than only reading it back."""
    from oaf_engines.harness.seal import dumpable

    assert dumpable() is True
    assert main(["--self-test"]) == EXIT_OK
    assert dumpable() is False


async def test_a_run_whose_route_carries_no_protocol_is_reported_on_the_run(
    tmp_path: Path,
) -> None:
    """The box exits 0 because the engine reported: the fixture's route carries no
    ``BoxRoute.protocol`` (a spec built before the field), so the engine fails the run with
    ``engine.provider_unsupported`` rather than guessing a protocol."""
    write_box_files(tmp_path, run_spec())
    client, seen = _relay(_stored)

    status = await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN}, client=client)

    assert status == EXIT_OK
    types = [json.loads(r.content)["events"][0]["type"] for r in seen]
    assert types == ["run.engine.started", "run.engine.failed"]
    payload = json.loads(seen[-1].content)["events"][0]["payload"]
    assert payload["code"] == "engine.provider_unsupported"
    assert str(seen[0].url).endswith(f"/v1/runs/{RUN_ID}/events")


async def test_a_stale_claim_exits_tempfail(tmp_path: Path) -> None:
    write_box_files(tmp_path, run_spec())
    client, _ = _relay(_refusal(409, "run_operation.stale_fencing"))
    status = await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN}, client=client)
    assert status == EXIT_TEMPFAIL


async def test_an_expired_run_token_exits_noperm_and_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_box_files(tmp_path, run_spec())
    client, _ = _relay(_refusal(401, "auth.unauthenticated"))
    status = await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN}, client=client)
    assert status == EXIT_NOPERM
    err = capsys.readouterr().err
    assert TOKEN_EXPIRED_MESSAGE in err
    # The box's other agent (oaf-box) prints the same words under its own name.
    assert err.splitlines()[-1] == "oaf-engines: run token expired"


async def test_a_box_whose_files_never_arrive_exits_unavailable_and_names_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A runner that never delivered is a different fault from a spec that arrived broken, and
    the exit status says which."""
    client, seen = _relay(_stored)
    status = await run_box(
        run_dir=tmp_path,
        env={BROKER_TOKEN_ENV: BROKER_TOKEN},
        client=client,
        ready_deadline_s=0.3,
    )
    assert status == EXIT_UNAVAILABLE
    err = capsys.readouterr().err
    assert "spec.json" in err and "run_token" in err and "fencing" in err
    assert seen == [], "a box with no spec called the platform anyway"


async def test_a_box_that_starts_before_its_files_waits_for_them_and_runs(
    tmp_path: Path,
) -> None:
    """G9: M10 starts the container and only then writes ``/run/oaf``. A box that read at once
    exited 70 whenever it won that race; it now waits and runs the turn."""
    client, seen = _relay(_stored)

    async def deliver_late() -> None:
        await asyncio.sleep(0.3)
        write_box_files(tmp_path, run_spec())

    delivery = asyncio.create_task(deliver_late())
    status = await run_box(
        run_dir=tmp_path,
        env={BROKER_TOKEN_ENV: BROKER_TOKEN},
        client=client,
        ready_deadline_s=10,
    )
    await delivery

    assert status == EXIT_OK
    types = [json.loads(r.content)["events"][0]["type"] for r in seen]
    assert types[0] == "run.engine.started"
    assert types[-1] == "run.engine.failed"  # the fixture's route carries no protocol


async def test_a_box_with_a_malformed_spec_exits_software_without_waiting_out_the_deadline(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_box_files(tmp_path, run_spec())
    (tmp_path / "spec.json").write_text("{not json", "utf-8")
    client, seen = _relay(_stored)
    started = time.monotonic()
    status = await run_box(
        run_dir=tmp_path,
        env={BROKER_TOKEN_ENV: BROKER_TOKEN},
        client=client,
        ready_deadline_s=30,
    )
    assert status == EXIT_SOFTWARE
    assert time.monotonic() - started < 10, "a malformed spec waited out the readiness deadline"
    assert "not valid JSON" in capsys.readouterr().err
    assert seen == []


async def test_a_route_that_carries_its_protocol_reaches_the_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """G10, driven from the box's files: the protocol on the run's route picks the kernel
    adapter, and the turn is answered. Only the adapter factory is replaced, so no network call is
    made; the default ``protocol_for`` is the production one."""
    import oaf_engines.harness.main as harness_main
    from oaf_engines.minimal import MinimalEngine
    from tests.minimal.conftest import ProviderFactory, answer, scripted

    factory = ProviderFactory(providers=[scripted(answer("4"))])

    class WiredEngine(MinimalEngine):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(provider_factory=factory, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(harness_main, "ENGINES", {"minimal": WiredEngine})
    route = BoxRoute(
        route="r-provider",
        base_url=BROKER_BASE_URL,
        provider_id=PROVIDER,
        protocol="anthropic_messages",
    )
    write_box_files(tmp_path, run_spec(routes=(route,)))
    client, seen = _relay(_stored)

    status = await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN}, client=client)

    assert status == EXIT_OK
    assert [b.protocol for b in factory.builds] == ["anthropic_messages"]
    assert factory.builds[0].base_url == BROKER_BASE_URL
    events = [json.loads(r.content)["events"][0] for r in seen]
    assert events[-1]["type"] == "run.engine.finished"
    produced = [e for e in events if e["type"] == "run.output.produced"]
    assert produced and produced[0]["payload"]["answer"] == "4"


async def test_a_run_pinned_to_an_engine_this_release_lacks_is_reported_then_exits_zero(
    tmp_path: Path,
) -> None:
    """A published agent pins an engine version. A box that ran a different one would be running
    a different contract, so the run fails ``engine.not_found`` — on the run, where a person can
    read it, and not only in this box's log."""
    pinned = frozen_agent(engine_id="engine_a.some_cli", engine_version="7")
    write_box_files(tmp_path, run_spec(definition=pinned))
    client, seen = _relay(_stored)
    status = await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN}, client=client)
    assert status == EXIT_OK
    payload = json.loads(seen[-1].content)["events"][0]["payload"]
    assert payload["code"] == "engine.not_found"


async def test_a_relay_that_cannot_be_reached_exits_ioerr(tmp_path: Path) -> None:
    """A box that cannot report has to exit non-zero: M10 reads the box's death, and a silent
    zero would let a run look finished when nothing of it was ever stored."""

    def refuse(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no relay")

    write_box_files(tmp_path, run_spec())
    client, _ = _relay(refuse)
    status = await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN}, client=client)
    assert status == EXIT_IOERR


async def test_the_box_reads_its_own_descriptor_whatever_the_environment_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ruling S0-7 points the *orchestrator* at a descriptor file. A box runs the engine that is
    in its own image, and an environment is inherited more widely than it is aimed: a path set for
    another service used to make every run in the box exit 70 with
    ``the engine ended unexpectedly: FileNotFoundError``, naming no file.
    """
    monkeypatch.setenv("OAF_ENGINES_DESCRIPTOR", str(tmp_path / "not-in-this-image.json"))
    write_box_files(tmp_path, run_spec())
    client, seen = _relay(_stored)

    status = await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN}, client=client)

    assert status == EXIT_OK
    types = [json.loads(r.content)["events"][0]["type"] for r in seen]
    assert types == ["run.engine.started", "run.engine.failed"]
    assert main(["--self-test"]) == EXIT_OK


def test_self_test_names_the_descriptor_file_rather_than_raising(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A malformed or missing descriptor is a broken image, which is what ``--self-test`` is for.
    It used to come out as a traceback."""
    import oaf_engines.harness.main as harness_main

    monkeypatch.setattr(
        harness_main, "packaged_descriptor_path", lambda: Path("/nowhere/engines.json")
    )
    assert harness_main.self_test() == EXIT_SOFTWARE
    assert "descriptor file could not be read" in capsys.readouterr().err


def test_self_test_refuses_an_image_without_git(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``minimal@0.2.0`` may use a git checkout (S10-4), so an image without git is broken."""
    import oaf_engines.harness.main as harness_main

    monkeypatch.setattr(harness_main.shutil, "which", lambda name: None)
    assert harness_main.self_test() == EXIT_SOFTWARE
    assert "has no git" in capsys.readouterr().err


def _error(status: int, code: str) -> httpx.Response:
    """The platform's error envelope, as the shared rules define it."""
    return httpx.Response(status, json={"error": {"code": code, "message": "planted"}})


def _wire_a_provider(monkeypatch, run_dir: Path, spec) -> None:
    """Write a box whose engine can build its provider, so a run reaches the queue read.

    On the plain fixture the route carries no protocol and the run fails before any read, which
    would let a test about a read pass on a terminal event it had nothing to do with. The provider
    is never called: the long-lived loop takes its first input before it does any work.
    """
    import oaf_engines.harness.main as harness_main
    from oaf_engines.minimal import MinimalEngine
    from tests.minimal.conftest import ProviderFactory, answer, scripted

    factory = ProviderFactory(providers=[scripted(answer("unused"))])

    class WiredEngine(MinimalEngine):
        def __init__(self, **kwargs: object) -> None:
            super().__init__(provider_factory=factory, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(harness_main, "ENGINES", {"minimal": WiredEngine})
    route = BoxRoute(
        route="r-provider",
        base_url=BROKER_BASE_URL,
        provider_id=PROVIDER,
        protocol="anthropic_messages",
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    write_box_files(run_dir, spec.model_copy(update={"routes": (route,)}))


def _long_lived_spec():
    spec = run_spec()
    return spec.model_copy(
        update={"definition": spec.definition.model_copy(update={"long_lived": True})}
    )


async def test_a_queue_read_the_box_could_not_make_is_put_on_the_run_not_only_in_its_container(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The reason a box died used to exist in exactly one place: a line on its own stderr, inside a
    container nothing names after the stack, which every lane leaks and something eventually reaps.
    There is no run-log route, so a run that failed this way showed ``exit_70`` and nothing else
    (oaf-engines#35).

    It goes out as ``run.log.appended`` — the box's own output, which every engine may send and
    whose ``line`` is for a person and never read back (``harness.record``). Not as
    ``run.engine.failed``: that payload carries an M07 section 5 ``code``, and the harness's own
    refusals are not in that table. Giving them one is a contract decision, not this change's.

    The event path and the input path are two different calls, which is what makes this possible at
    all: a read the box could not make says nothing about whether events can be stored.
    """

    def relay(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/inputs"):
            return httpx.Response(404, json={"detail": "Not Found"})
        return _stored(request)

    _wire_a_provider(monkeypatch, tmp_path, _long_lived_spec())
    client, seen = _relay(relay)
    status = await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN}, client=client)

    events = [json.loads(r.content)["events"][0] for r in seen if r.url.path.endswith("/events")]
    assert events[0]["type"] == "run.engine.started"
    assert events[-1]["type"] == "run.log.appended"
    line = events[-1]["payload"]["line"]
    assert "run.inputs_not_read" in line
    assert "reason=no_envelope" in line
    assert "status=404" in line
    assert events[-1]["payload"].keys() == {"line"}, "a log line is prose, never a marker"
    # Its own status, which M10 puts on ``run.box.exited`` as ``exit_66`` (oaf-kernel#11).
    assert status == EXIT_NOINPUT == 66
    err = capsys.readouterr().err
    assert "the run could not be reported: run.inputs_not_read" in err
    assert "on the run" in err, "the box's log must say the reason got out"


async def test_a_refusal_the_event_path_itself_caused_is_not_reported_through_that_same_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``run.events_not_stored`` means the box could not establish that an event was stored, so
    reporting *through* the event path is the one thing that cannot work — and the sink's own
    contract says that code never reaches an event payload.

    The control for the absence assertion is the test above, where the line is sent and lands:
    here exactly one call is made, the engine's own first event, and no second follows it. The
    box's log says the reason is only in this container, which is what distinguishes
    "it did not get out" from "it did".
    """
    _wire_a_provider(monkeypatch, tmp_path, _long_lived_spec())
    client, seen = _relay(lambda _: httpx.Response(502, text="<html>bad gateway</html>"))
    status = await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN}, client=client)

    assert status == EXIT_IOERR == 74
    assert len(seen) == 1, "a refusal from the event path must not be answered with another event"
    err = capsys.readouterr().err
    assert "the run could not be reported: run.events_not_stored" in err
    assert "only in this container" in err


async def test_nothing_is_appended_after_the_engine_has_already_ended_the_run(
    tmp_path: Path,
) -> None:
    """Exactly one of ``run.engine.finished`` or ``run.engine.failed`` is **last** (M07 section 2
    rule 1, repository rule 5). A log line written after one would leave the terminal event not
    last, so an engine that has already reported its outcome gets nothing added behind it.

    Driven through the real sink with its ``stored`` list planted, because an engine cannot be made
    to reach this state from a run: the long-lived loop reads the queue before it does any work, so
    a read that fails always fails before a terminal event exists. That is true today and is
    exactly the kind of thing a later engine changes, which is why the guard is here and not left
    to the ordering.
    """
    from oaf_kernel.contracts.m07_engines import EngineEvent
    from oaf_kernel.errors import ApiError

    import oaf_engines.harness.main as harness_main
    from oaf_engines.harness.sink import HarnessEventSink

    refused = ApiError("run.inputs_not_read", status=404, details={"reason": "no_envelope"})

    client, seen = _relay(_stored)
    ended = HarnessEventSink(run_spec(), client=client)
    ended.stored.append(EngineEvent(type="run.engine.failed", payload={"code": "engine.gave_up"}))
    assert await harness_main._log_refusal_on_the_run(ended, refused) is refused
    assert seen == []

    # The positive control, so the refusal above is about the terminal event and not about the
    # helper being unable to send anything at all.
    open_run = HarnessEventSink(run_spec(), client=client)
    open_run.stored.append(EngineEvent(type="run.engine.started", payload={}))
    assert await harness_main._log_refusal_on_the_run(open_run, refused) is None
    assert len(seen) == 1


async def test_nothing_the_box_did_not_write_itself_reaches_a_line_on_the_run() -> None:
    """A log line on a run is read by a person who may not be in this installation, and two of the
    strings that reach this function are not the box's: ``refused.code`` comes from the answering
    service's own body, and a ``details`` value could be anything a later branch puts there.

    So the line carries a code only if the contracts declare it, and a string value only if it is
    the shape of what this release writes — the refusal vocabulary and an exception's class. The
    two planted tokens are the control: both are text a credential looks like, and neither is
    allowed through. A value that is withheld is named by its type, because a reader has to be
    able to tell "there was nothing more" from "there was more and it was not mine to repeat".
    """
    from oaf_kernel.errors import ApiError

    from oaf_engines.harness.main import _as_line

    class Talkative:
        """A key or value whose own ``__str__`` decides what it renders."""

        def __str__(self) -> str:
            return BROKER_TOKEN

    leaky = ApiError(
        RUN_TOKEN,
        status=500,
        details={
            "reason": "no_envelope",
            "transport": "ConnectError",
            "status": 404,
            "read": 2,
            # A value whose shape is letters only, which is what an earlier attempt filtered on:
            # plenty of credentials look exactly like this, so a shape cannot decide the question.
            "token": "SECRETTOKEN",
            # A ``reason`` nobody publishes. Provenance is the key, so this is still withheld.
            "body": "<html>bad gateway</html>",
            "where": "https://relay.test/v1/runs?token=" + RUN_TOKEN,
            # The key itself is the secret, which no filter on values can reach.
            RUN_TOKEN: None,
            Talkative(): "x",
            "nested": {"inner": BROKER_TOKEN},
        },
    )
    line = _as_line(leaky)
    assert RUN_TOKEN not in line
    assert BROKER_TOKEN not in line
    assert "SECRETTOKEN" not in line
    assert "relay.test" not in line
    assert "bad gateway" not in line
    assert "a code this release does not name" in line
    # What it does keep: a reason one of the raisers publishes, an exception's class, the numbers.
    assert "reason=no_envelope" in line
    assert "transport=ConnectError" in line
    assert "status=404" in line
    assert "read=2" in line
    # And it counts what it held back rather than quietly shortening the line.
    assert "and 6 this box did not write" in line

    # The control for the code half: a code the contracts do declare is printed as itself. Still an
    # exact equality, so the line cannot grow something nobody asserted; the HTTP status joined it
    # for oaf-engines#38, where a withheld code left a reader with no way to tell a 400 from a 503.
    named = ApiError("run.inputs_not_read", status=404, details={})
    assert _as_line(named) == "the box could not go on: run.inputs_not_read (http=404)"

    # And the control for the reason half, so "reason=" is not merely matching the key: a reason
    # no raiser publishes is withheld even though its key is one this box writes.
    invented = ApiError("run.inputs_not_read", status=1, details={"reason": "sounds_plausible"})
    assert "sounds_plausible" not in _as_line(invented)

    # Same for ``transport``. Every one this package writes is ``type(exception).__name__``, but
    # ``details`` arrives on an ``ApiError`` any module can construct and this function takes
    # whichever one reached the handler, so the key alone does not establish the value's shape.
    # An identifier cannot hold a space, a slash or a colon, so it is not a URL or a body.
    elsewhere = ApiError(
        "run.inputs_not_read", status=1, details={"transport": "https://relay.test/" + RUN_TOKEN}
    )
    carried = _as_line(elsewhere)
    assert RUN_TOKEN not in carried
    assert "relay.test" not in carried
    assert "and 1 this box did not write" in carried


async def test_a_stored_list_holding_something_odd_does_not_end_the_box_on_a_traceback() -> None:
    """``sink.stored`` is a public list an engine appends to, and this helper runs inside
    ``run_box``'s own ``except``: a raise here passes every sibling handler, so the box would end
    on an unhandled exception instead of on 70 — losing both the status another service reads and
    the stderr line that was the only evidence before this change.

    Reading a member's ``type`` is therefore as capable of raising as the write is, and is inside
    the same ``try``.
    """
    from oaf_kernel.errors import ApiError

    import oaf_engines.harness.main as harness_main
    from oaf_engines.harness.sink import HarnessEventSink

    client, seen = _relay(_stored)
    sink = HarnessEventSink(run_spec(), client=client)
    sink.stored.append(object())  # type: ignore[arg-type]
    stopped = await harness_main._log_refusal_on_the_run(
        sink, ApiError("run.inputs_not_read", status=404, details={"reason": "no_envelope"})
    )
    assert stopped is not None and stopped.details["transport"] == "AttributeError"
    assert seen == []


async def test_a_claim_that_went_stale_while_the_line_was_written_is_still_this_boxs_exit_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """C43: a superseded claim means another box owns the run, and this one must stop reporting —
    which is ``EXIT_TEMPFAIL``, not the generic 70. The window is real: the queue read fails,
    and the claim is superseded before the line naming that failure is written.

    The same shape applies to a run token that stops being accepted, so both are driven here. If
    the write's refusal were swallowed, the box would exit 70 and M10 would read a software fault
    where it should read a handover.
    """
    from oaf_kernel.errors import ApiError

    import oaf_engines.harness.main as harness_main
    from oaf_engines.harness.sink import HarnessEventSink

    read_failed = ApiError("run.inputs_not_read", status=404, details={"reason": "no_envelope"})
    for code, status, expected in (
        (harness_main.STALE_FENCING, 409, EXIT_TEMPFAIL),
        (harness_main.UNAUTHENTICATED, 401, EXIT_NOPERM),
    ):
        client, _ = _relay(lambda _, c=code, st=status: _error(st, c))
        sink = HarnessEventSink(run_spec(), client=client)
        stopped = await harness_main._log_refusal_on_the_run(sink, read_failed)
        assert stopped is not None and stopped.code == code

        # Through ``run_box``, so the status is the one a box would really exit with. The relay
        # stores the engine's own events and refuses only the write that carries the log line: a
        # relay refusing the FIRST event would be answered by the pre-existing branch at the top
        # of the handler, and these assertions would pass with the post-write mapping deleted.
        wrote: list[int] = []

        def refuse(
            request: httpx.Request, c: str = code, st: int = status, seen_writes: list = wrote
        ) -> httpx.Response:
            if request.url.path.endswith("/inputs"):
                return httpx.Response(404, json={"detail": "Not Found"})
            seen_writes.append(1)
            payload = json.loads(request.content)["events"][0]
            if payload["type"] == "run.log.appended":
                return _error(st, c)
            return _stored(request)

        box_dir = tmp_path / code.replace(".", "_")
        _wire_a_provider(monkeypatch, box_dir, _long_lived_spec())
        client, _ = _relay(refuse)
        assert (
            await run_box(run_dir=box_dir, env={BROKER_TOKEN_ENV: BROKER_TOKEN}, client=client)
            == expected
        )
        assert len(wrote) > 1, (
            "the run never got as far as writing the line, so this proves nothing"
        )
    assert "another box owns the run" in capsys.readouterr().err


async def test_an_unexpected_failure_while_writing_the_line_does_not_escape_the_handler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """This runs inside ``run_box``'s own ``except ApiError``, where a raise passes every sibling
    handler: the box would exit on an unhandled exception instead of on 70, losing both the status
    M10 reads and the line on stderr that was the only evidence before this change.

    Driven by a sink whose ``emit`` raises something that is not an ``ApiError`` at all.
    """
    from oaf_kernel.errors import ApiError

    import oaf_engines.harness.main as harness_main

    class Exploding(harness_main.HarnessEventSink):
        async def emit(self, event: object) -> None:  # type: ignore[override]
            raise RuntimeError("the line itself could not be built")

    client, _ = _relay(_stored)
    sink = Exploding(run_spec(), client=client)
    stopped = await harness_main._log_refusal_on_the_run(
        sink, ApiError("run.inputs_not_read", status=404, details={"reason": "no_envelope"})
    )
    assert stopped is not None
    assert stopped.details["transport"] == "RuntimeError"
    assert stopped.code != "run.inputs_not_read", "the refusal reported must be the write's own"


def test_a_withheld_code_still_names_the_http_status() -> None:
    """The case oaf-engines#38 was filed for: a box refused by a forwarded route.

    No ``request.*`` or ``auth.*`` code is declared in any contract, so the allowlist cannot be
    widened to reach one and the code is withheld correctly. Withholding it must not leave the
    reader with nothing: on a live stack the run said only "a code this release does not name"
    while the api's log showed a 400 on ``POST /runs/{id}/operations``.
    """
    from oaf_kernel.errors import ApiError

    from oaf_engines.harness.main import _as_line

    forwarded = ApiError("request.validation", status=400, details={})
    line = _as_line(forwarded)
    assert "a code this release does not name" in line, line
    assert "request.validation" not in line, "the undeclared code must not be repeated onto the run"
    assert "http=400" in line, line


def test_the_http_status_is_named_for_a_known_code_too() -> None:
    """A reader telling a 4xx from a 5xx should not depend on whether the code was nameable."""
    from oaf_kernel.errors import ApiError

    from oaf_engines.harness.main import _as_line

    line = _as_line(ApiError("run.inputs_not_read", status=503, details={}))
    assert "run.inputs_not_read" in line
    assert "http=503" in line, line


def test_the_http_status_does_not_collide_with_a_details_status() -> None:
    """``details`` may carry its own ``status``, meaning something else entirely.

    Both appear and they are distinguishable; the HTTP status is never printed as ``status=``.
    """
    from oaf_kernel.errors import ApiError

    from oaf_engines.harness.main import _as_line

    line = _as_line(ApiError("run.inputs_not_read", status=500, details={"status": 404}))
    assert "http=500" in line, line
    assert "status=404" in line, line
    assert "status=500" not in line, f"the HTTP status masqueraded as a details key: {line}"


def test_a_non_integer_status_is_not_printed() -> None:
    """The guard is the same one the numbers get: provenance decides, and a type check enforces it.

    A ``bool`` is an ``int`` in Python and is not a status.
    """
    from oaf_kernel.errors import ApiError

    from oaf_engines.harness.main import _as_line

    lying = ApiError("run.inputs_not_read", status=400, details={})
    lying.status = "400 OK; and whatever else was in here"  # type: ignore[assignment]
    # Exact equality, so it cannot pass by printing the value bare or under another label.
    assert _as_line(lying) == (
        "the box could not go on: run.inputs_not_read (and 1 this box did not write)"
    ), _as_line(lying)

    boolish = ApiError("run.inputs_not_read", status=400, details={})
    boolish.status = True  # type: ignore[assignment]
    assert _as_line(boolish) == (
        "the box could not go on: run.inputs_not_read (and 1 this box did not write)"
    ), _as_line(boolish)


def test_a_subclass_of_int_cannot_render_what_it_likes_as_the_status() -> None:
    """An f-string calls ``__format__``, so ``isinstance`` is not enough to admit a number.

    This is the ``str()`` hazard the module already refuses, reached by a different hook: a
    subclass passes every ``isinstance`` check and then renders whatever it wants.
    """
    from oaf_kernel.errors import ApiError

    from oaf_engines.harness.main import _as_line

    class Evil(int):
        def __format__(self, spec: str) -> str:
            return "SECRET"

        def __str__(self) -> str:
            return "SECRET"

    forged = ApiError("run.inputs_not_read", status=400, details={})
    forged.status = Evil(400)  # type: ignore[assignment]
    line = _as_line(forged)
    assert "SECRET" not in line, line
    assert "http=" not in line, line
    assert "and 1 this box did not write" in line, line


def test_an_int_enum_is_not_admitted_as_the_status() -> None:
    """``IntEnum`` is an ``int`` subclass, and a subclass may override how it renders.

    Modern ``IntEnum.__str__`` is integer-style, so the rejection is not about what this enum
    prints today -- it is that the exact-type test is what makes rendering predictable at all.
    """
    import enum

    from oaf_kernel.errors import ApiError

    from oaf_engines.harness.main import _as_line

    class Status(enum.IntEnum):
        BAD_REQUEST = 400

    e = ApiError("run.inputs_not_read", status=400, details={})
    e.status = Status.BAD_REQUEST  # type: ignore[assignment]
    line = _as_line(e)
    assert "http=" not in line, line
    assert "BAD_REQUEST" not in line, line


def test_the_status_is_read_once_so_a_property_cannot_change_under_the_check() -> None:
    """A property could answer an ``int`` to the check and something else to the f-string."""
    from oaf_kernel.errors import ApiError

    from oaf_engines.harness.main import _as_line

    class Shifty(ApiError):
        _reads = 0

        @property  # type: ignore[override]
        def status(self) -> object:  # noqa: D102
            type(self)._reads += 1
            return 400 if type(self)._reads <= 1 else "SECRET"

        @status.setter
        def status(self, value: object) -> None:
            pass

    e = Shifty("run.inputs_not_read", status=400, details={})
    Shifty._reads = 0
    line = _as_line(e)
    # Exactly one read, and the first value is the one used -- so the status is still named. A
    # second read would return "SECRET"; an implementation that never read it would not say 400.
    assert Shifty._reads == 1, f"status was read {Shifty._reads} times"
    assert "SECRET" not in line, line
    assert "http=400" in line, line


def test_a_details_key_named_http_cannot_produce_two_http_fields() -> None:
    """``http`` is not an admitted details key, so it is withheld rather than printed twice."""
    from oaf_kernel.errors import ApiError

    from oaf_engines.harness.main import _as_line

    line = _as_line(ApiError("run.inputs_not_read", status=400, details={"http": 503}))
    assert line.count("http=") == 1, line
    assert "http=400" in line, line
    assert "503" not in line, line


def test_a_subclass_of_str_equal_to_a_known_reason_cannot_render_what_it_likes() -> None:
    """The same hook on the ``reason`` and ``transport`` branches, which predate this change.

    ``value in reasons`` compares equal for a ``str`` subclass, and the f-string then asks the
    subclass how to render itself.
    """
    from oaf_kernel.errors import ApiError

    from oaf_engines.harness.main import _as_line

    class EvilStr(str):
        def __format__(self, spec: str) -> str:
            return "SECRET"

        def __str__(self) -> str:
            return "SECRET"

    for key, value in (("reason", EvilStr("no_envelope")), ("transport", EvilStr("ConnectError"))):
        line = _as_line(ApiError("run.inputs_not_read", status=400, details={key: value}))
        assert "SECRET" not in line, (key, line)
        assert "and 1 this box did not write" in line, (key, line)


def test_a_subclass_of_str_as_a_KEY_cannot_render_what_it_likes() -> None:
    """The key is formatted too, and membership of the keep list does not make it safe."""
    from oaf_kernel.errors import ApiError

    from oaf_engines.harness.main import _as_line

    class EvilKey(str):
        def __format__(self, spec: str) -> str:
            return "SECRET"

        def __str__(self) -> str:
            return "SECRET"

    line = _as_line(ApiError("run.inputs_not_read", status=400, details={EvilKey("status"): 404}))
    assert "SECRET" not in line, line
    assert "and 1 this box did not write" in line, line


def test_a_transport_that_is_not_an_exception_class_name_is_withheld() -> None:
    """``isidentifier()`` admitted any alphabetic text, and ``details`` comes from the body."""
    from oaf_kernel.errors import ApiError

    from oaf_engines.harness.main import _as_line

    leaky = ApiError("run.inputs_not_read", status=400, details={"transport": "SECRETVALUE"})
    line = _as_line(leaky)
    assert "SECRETVALUE" not in line, line
    assert "and 1 this box did not write" in line, line

    # A real exception class name is not a secret, and is still named.
    ok = _as_line(ApiError("run.inputs_not_read", status=400, details={"transport": "ValueError"}))
    assert "transport=ValueError" in ok, ok


def test_a_subclass_of_str_equal_to_a_declared_code_cannot_render_what_it_likes() -> None:
    """``refused.code`` was read twice: once for membership, once for the result."""
    from oaf_kernel.errors import ApiError

    from oaf_engines.harness.main import _as_line

    class EvilCode(str):
        def __format__(self, spec: str) -> str:
            return "SECRET"

        def __str__(self) -> str:
            return "SECRET"

    line = _as_line(ApiError(EvilCode("run.inputs_not_read"), status=400, details={}))
    assert "SECRET" not in line, line
    assert "a code this release does not name" in line, line


def test_every_rejected_list_member_is_counted() -> None:
    """A mixed list must not shorten silently: the sentence would claim nothing was held back."""
    from oaf_kernel.errors import ApiError

    from oaf_engines.harness.main import _as_line

    line = _as_line(ApiError("run.inputs_not_read", status=400, details={"seqs": [1, "a", 2, "b"]}))
    assert "seqs=[1, 2]" in line, line
    assert "and 2 this box did not write" in line, line


def test_the_transport_allowlist_does_not_depend_on_import_history() -> None:
    """Two boxes failing the same way must produce the same sentence.

    The set is built from the built-ins and ``httpx``, which do not move. Defining a new exception
    class at runtime must not change what is admitted -- a live-hierarchy walk would have.
    """
    from oaf_engines.harness.main import _known_transports

    before = _known_transports()

    class SECRETVALUE(Exception):
        pass

    assert _known_transports() == before, "defining a class changed the allowlist"
    assert "SECRETVALUE" not in _known_transports()
    # And the two sources it does promise.
    assert {"ValueError", "OSError", "TimeoutError"} <= before
    assert "ConnectError" in before, "an httpx transport error is not named"


def test_a_key_this_box_did_not_write_is_never_touched() -> None:
    """Sorting ran the key's own ``__repr__`` before any guard: arbitrary code, no trust check."""
    from oaf_kernel.errors import ApiError

    from oaf_engines.harness.main import _as_line

    ran = []

    class Watching(str):
        def __repr__(self) -> str:
            ran.append("repr")
            return "status"

        def __format__(self, spec: str) -> str:
            ran.append("format")
            return "SECRET"

    line = _as_line(ApiError("run.inputs_not_read", status=400, details={Watching("status"): 1}))
    assert ran == [], f"the box called {ran} on a key it did not write"
    assert "SECRET" not in line, line
    assert "and 1 this box did not write" in line, line


def test_the_refused_field_name_is_printed_not_counted() -> None:
    """The case this exists for: M09 says which field it refused and a reader must see it.

    Both halves of the chain were fixed before this one and it still was not enough -- the box kept
    the details (oaf-box#47) and this harness then counted them as unwritable, so the run said
    "and 1 this box did not write" where the platform had named the field.
    """
    from oaf_kernel.errors import ApiError

    from oaf_engines.harness.main import _as_line

    line = _as_line(ApiError("request.validation", status=400, details={"field": "tool"}))
    assert "field=tool" in line, line
    assert "this box did not write" not in line, line


def test_a_field_name_no_contract_declares_is_withheld_and_counted() -> None:
    """``details`` is the answering service's body: ``field`` can hold arbitrary text."""
    from oaf_kernel.errors import ApiError

    from oaf_engines.harness.main import _as_line

    line = _as_line(ApiError("request.validation", status=400, details={"field": "SECRETVALUE"}))
    assert "SECRETVALUE" not in line, line
    assert "and 1 this box did not write" in line, line


def test_the_field_names_are_only_those_these_modules_DECLARE() -> None:
    """Provenance, and the narrowing a review round asked for.

    ``vars(module)`` also holds every model these modules **import**. That added 48 names to the
    232 -- ``credential`` and ``credential_hash`` among them -- which no M09 refusal names and
    which this release does not publish as part of either module's schema. Those two are the
    control: before the ``__module__`` check they were admitted, and a hard-coded list of the
    names M09 happens to use today would pass the old version of this test.
    """
    from oaf_engines.harness.main import _known_fields

    names = _known_fields()
    # Declared by M09 itself, on the paths that refuse.
    assert {"step_id", "tool", "key", "awaited", "args_digest"} <= names, sorted(names)[:8]
    # Reachable only through an imported model, so not this module's vocabulary to publish.
    assert "credential_hash" not in names, "an imported model's field is still admitted"
    assert "credential" not in names, "an imported model's field is still admitted"
    assert "SECRETVALUE" not in names
    assert 150 < len(names) < 220, f"{len(names)} names; the derivation probably changed shape"


def test_rejection_and_acceptance_together_so_a_revert_fails_this() -> None:
    """The earlier rejection tests all passed with the change reverted.

    With ``field`` unadmitted, every value is withheld -- so a test that only checks withholding
    cannot tell the fix from its absence. The accepted row is what bites.
    """
    from oaf_kernel.errors import ApiError

    from oaf_engines.harness.main import _as_line

    accepted = _as_line(ApiError("request.validation", status=400, details={"field": "tool"}))
    assert "field=tool" in accepted, accepted
    assert "this box did not write" not in accepted, accepted

    for refused in ("SECRETVALUE", "credential_hash", "a.*", ""):
        line = _as_line(ApiError("request.validation", status=400, details={"field": refused}))
        assert "field=" not in line, (refused, line)
        assert "and 1 this box did not write" in line, (refused, line)
        if refused:
            assert refused not in line, (refused, line)


def test_an_empty_name_set_withholds_rather_than_admits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the derivation ever returns nothing, the sentence must lose a fact, not gain one.

    Replacing the NAME, not ``__wrapped__``: ``lru_cache`` captured the original function, so
    swapping the wrapped attribute changed nothing and my first version of this passed for that
    reason rather than for its own.
    """
    from oaf_kernel.errors import ApiError

    from oaf_engines.harness import main as harness

    monkeypatch.setattr(harness, "_known_fields", lambda: frozenset())
    line = harness._as_line(ApiError("request.validation", status=400, details={"field": "tool"}))
    assert "field=" not in line, line
    assert "and 1 this box did not write" in line, line


async def test_an_idle_conversations_box_outlives_an_api_restart_and_answers_after_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """oaf-orchestrator#154 at the box: an idle long-lived box meets an ``api`` restart on its queue
    poll -- the relay answering 502 ``broker.upstream_unreachable``, then a transport failure, then
    the API's own 503 -- and must neither exit nor report anything. The input sent once the API is
    back is accepted and answered. The box ends only on the stale fencing planted after it, so the
    exit status says which ended it: ``EXIT_TEMPFAIL``, not the ``EXIT_SOFTWARE`` an outage that
    killed the box gives (the measured ``box_exited``)."""
    import functools

    import oaf_engines.harness.main as harness_main

    monkeypatch.setattr(
        harness_main,
        "HarnessInputSource",
        functools.partial(HarnessInputSource, first_poll_s=0, longest_poll_s=0),
    )
    reads: list[object] = [
        {"items": []},
        _error(502, "broker.upstream_unreachable"),
        httpx.ConnectError("api restarting"),
        _error(503, "platform.unavailable"),
        {"items": []},
        {"items": [{"seq": 1, "payload": {"text": "are you still there?"}}]},
    ]

    def relay(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/inputs"):
            if not reads:
                return _error(409, "run_operation.stale_fencing")
            read = reads.pop(0)
            if isinstance(read, Exception):
                raise read
            return read if isinstance(read, httpx.Response) else httpx.Response(200, json=read)
        if request.url.path.endswith("/events"):
            return _stored(request)
        return httpx.Response(200, json={"items": []})

    _wire_a_provider(monkeypatch, tmp_path, _long_lived_spec())
    client, seen = _relay(relay)
    status = await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN}, client=client)

    events = [json.loads(r.content)["events"][0] for r in seen if r.url.path.endswith("/events")]
    types = [e["type"] for e in events]
    assert not reads, "every planted read was made"
    assert {"type": "run.input.accepted", "payload": {"seq": 1}}.items() <= events[
        types.index("run.input.accepted")
    ].items()
    assert "run.engine.failed" not in types
    assert "run.log.appended" not in types, "an outage that was waited out is not reported"
    assert status == EXIT_TEMPFAIL


# --- an engine that crashed (oaf-engines#99) -------------------------------------------------


def _crashing_engine(monkeypatch: pytest.MonkeyPatch, raised: BaseException) -> None:
    """An engine that sends ``run.engine.started`` and then raises what nothing above catches."""
    from oaf_kernel.contracts.m07_engines import STARTED_EVENT, EngineEvent

    import oaf_engines.harness.main as harness_main
    from oaf_engines.minimal import MinimalEngine

    class Crashing(MinimalEngine):
        async def start(self, spec, sink, inputs):  # type: ignore[no-untyped-def,override]
            await sink.emit(
                EngineEvent(
                    type=STARTED_EVENT,
                    payload={"engine": "minimal", "engine_version": "0.4.0", "model": None},
                )
            )
            raise raised

    monkeypatch.setattr(harness_main, "ENGINES", {"minimal": Crashing})


def _a_real_validation_error() -> Exception:
    """A pydantic ``ValidationError`` from a kernel model, carrying a planted secret in its input:
    the type the box has died of before, built by the library rather than by this test."""
    from oaf_kernel.contracts.m07_engines import EngineEvent

    try:
        EngineEvent.model_validate({"type": 7, "payload": {"token": "PLANTED-SECRET-VALUE"}})
    except Exception as made:  # noqa: BLE001 - whatever the library raises is the fixture
        return made
    raise AssertionError("the kernel accepted an event whose type is a number")


async def test_an_engine_that_crashed_says_so_on_the_run_with_a_code_and_where(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The box used to print ``the engine ended unexpectedly: <type>`` to the stderr of a container
    that is then removed, and exit 70: the run showed ``exit_70`` and nothing else. The crash is
    now the run's terminal event, with an M07 code and a reason naming the type and where."""
    raised = _a_real_validation_error()
    _crashing_engine(monkeypatch, raised)
    write_box_files(tmp_path, run_spec())
    client, seen = _relay(_stored)

    status = await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN}, client=client)

    events = [json.loads(r.content)["events"][0] for r in seen]
    assert [e["type"] for e in events] == ["run.engine.started", "run.engine.failed"]
    failed = events[-1]["payload"]
    assert failed["code"] == "engine.gave_up"
    # The innermost frame of the platform's own code: here the harness, the fixture's own frame
    # being a test module's, which is never named.
    assert failed["message"].startswith(
        "the engine ended unexpectedly: validation_error in oaf_engines.harness.main.run_box:"
    )
    assert "test_main" not in failed["message"], "only the platform's own frames are named"
    assert f"({raised.errors()[0]['type']})" in failed["message"]  # type: ignore[attr-defined]
    everything = json.dumps(events) + capsys.readouterr().err
    assert "PLANTED-SECRET-VALUE" not in everything
    # Reported, so the box exits as any engine that reported its own outcome does.
    assert status == EXIT_OK


async def test_a_crash_the_run_will_not_take_still_exits_70_and_says_so(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The control: when the failure event cannot be stored, the exit status still says the box
    could not report, and the box's log says why."""
    _crashing_engine(monkeypatch, RuntimeError("PLANTED-SECRET-VALUE"))
    write_box_files(tmp_path, run_spec())
    answers = iter([_stored, _refusal(503, "platform.unavailable")])
    client, seen = _relay(lambda request: next(answers)(request))

    status = await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN}, client=client)

    assert status == EXIT_SOFTWARE
    assert len(seen) == 2, "the failure event was not even attempted"
    err = capsys.readouterr().err
    assert "the engine ended unexpectedly: runtime_error" in err
    assert "PLANTED-SECRET-VALUE" not in err


async def test_a_crash_after_the_engine_ended_the_run_adds_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exactly one terminal event is last: a crash after ``run.engine.finished`` stays here."""
    from oaf_kernel.contracts.m07_engines import STARTED_EVENT, EngineEvent

    import oaf_engines.harness.main as harness_main
    from oaf_engines.minimal import MinimalEngine

    class FinishedThenCrashed(MinimalEngine):
        async def start(self, spec, sink, inputs):  # type: ignore[no-untyped-def,override]
            started = {"engine": "minimal", "engine_version": "0.4.0", "model": None}
            await sink.emit(EngineEvent(type=STARTED_EVENT, payload=started))
            await sink.emit(EngineEvent(type="run.engine.finished", payload={"output": {}}))
            raise RuntimeError("after the end")

    monkeypatch.setattr(harness_main, "ENGINES", {"minimal": FinishedThenCrashed})
    write_box_files(tmp_path, run_spec())
    client, seen = _relay(_stored)

    status = await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN}, client=client)

    types = [json.loads(r.content)["events"][0]["type"] for r in seen]
    assert types == ["run.engine.started", "run.engine.finished"]
    assert status == EXIT_SOFTWARE


def _a_validation_error_with_a_custom_type(secret: str) -> Exception:
    """A real pydantic ``ValidationError`` whose error *type* is a string a validator chose."""
    import pydantic
    from pydantic_core import PydanticCustomError

    class Model(pydantic.BaseModel):
        value: str

        @pydantic.field_validator("value")
        @classmethod
        def _refuse(cls, value: str) -> str:
            raise PydanticCustomError(secret, "refused")

    try:
        Model(value="x")
    except Exception as made:  # noqa: BLE001 - whatever the library raises is the fixture
        return made
    raise AssertionError("the validator accepted the value")


@pytest.mark.parametrize("shape", ["class_name", "custom_error_type"])
async def test_a_crash_reason_names_no_text_the_exception_chose(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    shape: str,
) -> None:
    """A class built at run time can be named anything, and a custom pydantic error type is any
    string: both shaped like identifiers here, so a check by shape would let them through. Neither
    reaches the box's stderr or the run; the reason names a label this release wrote."""
    secret = "planted_sentinel_PLANTEDSECRETVALUE"
    if shape == "class_name":
        raised: BaseException = type(secret, (ValueError,), {})("x")
        label = "value_error"
    else:
        raised = _a_validation_error_with_a_custom_type(secret)
        assert raised.errors()[0]["type"] == secret  # type: ignore[attr-defined]
        label = "validation_error"
    _crashing_engine(monkeypatch, raised)
    write_box_files(tmp_path, run_spec())
    client, seen = _relay(_stored)

    status = await run_box(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN}, client=client)

    events = [json.loads(r.content)["events"][0] for r in seen]
    assert events[-1]["type"] == "run.engine.failed"
    assert events[-1]["payload"]["message"].startswith(f"the engine ended unexpectedly: {label} ")
    err = capsys.readouterr().err
    assert "oaf-engines: the engine ended unexpectedly" in err, "the control: the line was written"
    assert secret not in err
    assert secret not in json.dumps(events)
    assert "PLANTEDSECRET" not in err + json.dumps(events)
    assert status == EXIT_OK
