# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``wait_for_spec()``: the bounded wait for the box's files (G9).

Driven by a fake clock and a fake ``sleep``: each ``sleep`` advances the clock by the poll and can
change the run directory, which is how a runner writing its files late, or half-way, arrives.
"""

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from oaf_engines.harness.ready import READY_POLL_S, SpecNotReady, wait_for_spec
from oaf_engines.harness.spec import BROKER_TOKEN_ENV, SpecUnavailable
from tests.fixtures import BROKER_TOKEN, engine_spec_file, run_spec, write_box_files

ENV = {BROKER_TOKEN_ENV: BROKER_TOKEN}
POLL = 0.1
#: Not a multiple of the poll, so no assertion below sits on a floating-point boundary: the files
#: are read on the third look at which they are unchanged.
QUIET = 0.25


class Clock:
    """``now`` advances only when the wait sleeps; ``on_sleep[n]`` runs on the n-th sleep."""

    def __init__(self, on_sleep: dict[int, Callable[[], None]] | None = None) -> None:
        self.now = 0.0
        self.sleeps = 0
        self.on_sleep = on_sleep or {}

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps += 1
        self.now += seconds
        action = self.on_sleep.get(self.sleeps)
        if action is not None:
            action()


async def _wait(run_dir: Path, clock: Clock, **kwargs: float) -> object:
    return await wait_for_spec(
        run_dir=run_dir,
        env=ENV,
        poll_s=POLL,
        quiet_s=QUIET,
        clock=clock,
        sleep=clock.sleep,
        **kwargs,  # type: ignore[arg-type]
    )


async def test_files_already_there_are_read_once_they_have_been_quiet(
    tmp_path: Path,
) -> None:
    expected = run_spec(fencing=3)
    write_box_files(tmp_path, expected)
    clock = Clock()
    assert await _wait(tmp_path, clock) == expected
    assert clock.sleeps == 3


async def test_a_token_still_being_written_is_not_read_on_first_sight(tmp_path: Path) -> None:
    """Four bytes of a token already pass the length check, so a token file seen mid-write
    validates. The wait must see the files hold still before it reads them."""
    expected = run_spec()
    write_box_files(tmp_path, expected)
    whole = expected.run_token.get_secret_value()
    (tmp_path / "run_token").write_text(whole[:4], "utf-8")
    clock = Clock({1: lambda: (tmp_path / "run_token").write_text(whole, "utf-8")})
    loaded = await _wait(tmp_path, clock, deadline_s=30)
    assert loaded == expected
    assert loaded.run_token.get_secret_value() == whole  # type: ignore[attr-defined]


async def test_by_default_files_already_there_are_read_on_the_second_look(tmp_path: Path) -> None:
    """The runner renames each file into place whole, so the wait needs two looks that agree,
    not the half second every box start used to pay."""
    expected = run_spec(fencing=3)
    write_box_files(tmp_path, expected)
    clock = Clock()
    assert (
        await wait_for_spec(run_dir=tmp_path, env=ENV, clock=clock, sleep=clock.sleep) == expected
    )
    assert clock.sleeps == 1
    assert clock.now == pytest.approx(READY_POLL_S)


async def test_by_default_a_token_still_being_written_is_still_not_read(tmp_path: Path) -> None:
    expected = run_spec()
    write_box_files(tmp_path, expected)
    whole = expected.run_token.get_secret_value()
    (tmp_path / "run_token").write_text(whole[:4], "utf-8")
    clock = Clock({1: lambda: (tmp_path / "run_token").write_text(whole, "utf-8")})
    loaded = await wait_for_spec(run_dir=tmp_path, env=ENV, clock=clock, sleep=clock.sleep)
    assert loaded.run_token.get_secret_value() == whole
    assert clock.sleeps == 2


async def test_a_fencing_still_being_written_is_not_read_as_a_smaller_generation(
    tmp_path: Path,
) -> None:
    expected = run_spec(fencing=12)
    write_box_files(tmp_path, expected)
    (tmp_path / "fencing").write_text("1", "utf-8")
    clock = Clock({1: lambda: (tmp_path / "fencing").write_text("12\n", "utf-8")})
    loaded = await _wait(tmp_path, clock, deadline_s=30)
    assert loaded.fencing == 12  # type: ignore[attr-defined]


async def test_files_written_after_the_box_starts_are_waited_for(tmp_path: Path) -> None:
    expected = run_spec(fencing=2)
    clock = Clock({5: lambda: write_box_files(tmp_path, expected)})
    assert await _wait(tmp_path, clock, deadline_s=30) == expected
    assert clock.sleeps == 8  # five looks at nothing, three to see the files stay quiet


async def test_files_that_never_arrive_end_the_wait_at_the_deadline(tmp_path: Path) -> None:
    clock = Clock()
    with pytest.raises(SpecNotReady) as refused:
        await _wait(tmp_path, clock, deadline_s=2.0)
    assert "run_token, fencing, spec.json" in str(refused.value)
    assert "2s" in str(refused.value)
    assert 2.0 <= clock.now <= 2.0 + POLL * 2


async def test_only_the_files_still_missing_are_named(tmp_path: Path) -> None:
    write_box_files(tmp_path, run_spec())
    (tmp_path / "spec.json").unlink()
    with pytest.raises(SpecNotReady) as refused:
        await _wait(tmp_path, Clock(), deadline_s=1.0)
    assert str(refused.value).startswith("the box files spec.json did not appear")


async def test_an_empty_file_counts_as_not_yet_written(tmp_path: Path) -> None:
    """An archive being extracted creates a file before it fills it."""
    expected = run_spec()
    write_box_files(tmp_path, expected)
    (tmp_path / "fencing").write_text("", "utf-8")
    clock = Clock({3: lambda: (tmp_path / "fencing").write_text("1\n", "utf-8")})
    assert await _wait(tmp_path, clock, deadline_s=30) == expected
    assert clock.sleeps == 6


async def test_a_missing_broker_token_is_refused_at_once_and_not_waited_for(
    tmp_path: Path,
) -> None:
    """The environment is fixed at container start, so waiting for it would only delay the
    refusal. It must not be reported as files that never arrived either."""
    clock = Clock()
    with pytest.raises(SpecUnavailable) as refused:
        await wait_for_spec(run_dir=tmp_path, env={}, clock=clock, sleep=clock.sleep)
    assert not isinstance(refused.value, SpecNotReady)
    assert BROKER_TOKEN_ENV in str(refused.value)
    assert clock.sleeps == 0


async def test_a_half_written_spec_is_retried_until_it_is_whole(tmp_path: Path) -> None:
    expected = run_spec()
    write_box_files(tmp_path, expected)
    whole = json.dumps(engine_spec_file(expected))
    (tmp_path / "spec.json").write_text(whole[: len(whole) // 2], "utf-8")
    clock = Clock({2: lambda: (tmp_path / "spec.json").write_text(whole, "utf-8")})
    assert await _wait(tmp_path, clock, deadline_s=30, settle_s=1.0) == expected


async def test_a_malformed_spec_that_holds_still_is_refused_after_the_settle_time(
    tmp_path: Path,
) -> None:
    """Not after the whole deadline, and not as files that never arrived: the runner delivered,
    and what it delivered is wrong."""
    write_box_files(tmp_path, run_spec())
    (tmp_path / "spec.json").write_text("{not json", "utf-8")
    clock = Clock()
    with pytest.raises(SpecUnavailable) as refused:
        await _wait(tmp_path, clock, deadline_s=30, settle_s=1.0)
    assert not isinstance(refused.value, SpecNotReady)
    assert "not valid JSON" in str(refused.value)
    # The quiet time, then the settle time; never the deadline.
    assert 1.0 + QUIET <= clock.now <= 1.0 + QUIET + POLL * 2


async def test_a_spec_that_never_stops_changing_is_still_bounded_by_the_deadline(
    tmp_path: Path,
) -> None:
    write_box_files(tmp_path, run_spec())
    path = tmp_path / "spec.json"
    path.write_text("{", "utf-8")

    class Churning(Clock):
        async def sleep(self, seconds: float) -> None:
            await super().sleep(seconds)
            path.write_text("{" * (self.sleeps + 1), "utf-8")  # a new size every poll

    clock = Churning()
    with pytest.raises(SpecNotReady, match="still changing after 4s"):
        await _wait(tmp_path, clock, deadline_s=3.0, settle_s=1.0)
    # A delivery that never completed: present files get the deadline plus the settle time.
    assert 4.0 <= clock.now <= 4.0 + POLL * 2


async def test_a_file_that_stays_empty_is_reported_as_not_delivered(tmp_path: Path) -> None:
    """Created and never filled is a runner that did not deliver, not a malformed spec."""
    write_box_files(tmp_path, run_spec())
    (tmp_path / "run_token").write_text("", "utf-8")
    clock = Clock()
    with pytest.raises(SpecNotReady, match="the box files run_token did not appear"):
        await _wait(tmp_path, clock, deadline_s=3.0, settle_s=1.0)


async def test_a_token_that_first_appears_at_the_deadline_is_still_read_whole(
    tmp_path: Path,
) -> None:
    """The deadline must not let a file seen for the first time skip the quiet time."""
    expected = run_spec()
    write_box_files(tmp_path, expected)
    whole = expected.run_token.get_secret_value()
    token = tmp_path / "run_token"
    token.unlink()
    clock = Clock(
        {
            10: lambda: token.write_text(whole[:4], "utf-8"),
            11: lambda: token.write_text(whole, "utf-8"),
        }
    )
    loaded = await _wait(tmp_path, clock, deadline_s=1.0, settle_s=1.0)
    assert loaded.run_token.get_secret_value() == whole  # type: ignore[attr-defined]


async def test_a_read_the_files_move_under_is_discarded_and_the_wait_still_ends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A load that succeeds while a file changes under it is not returned, and a writer that does
    that on every read cannot keep the box waiting past the hard stop."""
    import oaf_engines.harness.ready as ready

    write_box_files(tmp_path, run_spec())
    path = tmp_path / "spec.json"
    real_load = ready.load_spec
    reads = 0

    def load_then_move(**kwargs: object) -> object:
        nonlocal reads
        reads += 1
        loaded = real_load(**kwargs)  # type: ignore[arg-type]
        path.write_text(path.read_text("utf-8") + " ", "utf-8")  # still valid, new size
        return loaded

    monkeypatch.setattr(ready, "load_spec", load_then_move)
    clock = Clock()
    with pytest.raises(SpecNotReady, match="still changing"):
        await _wait(tmp_path, clock, deadline_s=2.0, settle_s=1.0)
    assert reads >= 2, "the moving read was never attempted, so this asserts nothing"
    assert 3.0 <= clock.now <= 3.0 + POLL * 2


async def test_a_refusal_the_files_moved_under_is_not_counted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer that rewrites the spec during a read that failed: that refusal says nothing about
    what the runner meant to write, so the whole spec it leaves behind is read."""
    import oaf_engines.harness.ready as ready

    expected = run_spec()
    write_box_files(tmp_path, expected)
    path = tmp_path / "spec.json"
    whole = path.read_text("utf-8")
    path.write_text("{" + " " * (len(whole) - 3), "utf-8")  # a different size: mtime can be coarse
    real_load = ready.load_spec
    first = True

    def fail_while_written(**kwargs: object) -> object:
        nonlocal first
        if first:
            first = False
            path.write_text(whole, "utf-8")
            raise SpecUnavailable("planted: the read saw a half-written file")
        return real_load(**kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ready, "load_spec", fail_while_written)
    clock = Clock()
    assert await _wait(tmp_path, clock, deadline_s=30, settle_s=0.0) == expected
