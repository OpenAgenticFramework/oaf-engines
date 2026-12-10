# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``load_spec()``: the box's three files and the one environment variable, and nothing else.

M07 section 2 as amended by S0-1: the spec comes from ``/run/oaf/spec.json``, the run token and
fencing from their own tmpfs files, and the broker token from ``OAF_BROKER_TOKEN`` — "never from
any other environment variable or file".
"""

import json
from pathlib import Path

import pytest
from oaf_kernel.contracts.m07_engines import EngineRunSpec

from oaf_engines.harness.spec import BROKER_TOKEN_ENV, SpecUnavailable, load_spec
from tests.fixtures import BROKER_TOKEN, RUN_TOKEN, run_spec, write_box_files


def test_load_spec_builds_the_run_spec_from_the_three_files_and_the_env(tmp_path: Path) -> None:
    expected = run_spec(fencing=7)
    write_box_files(tmp_path, expected)

    loaded = load_spec(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN})

    assert isinstance(loaded, EngineRunSpec)
    assert loaded == expected
    # The two secrets came from the places that hold them, not from the spec file.
    assert loaded.run_token.get_secret_value() == RUN_TOKEN
    assert loaded.broker_token.get_secret_value() == BROKER_TOKEN
    assert loaded.fencing == 7


def test_the_spec_file_holds_no_secret(tmp_path: Path) -> None:
    """S0-1: ``engine_spec`` is every field *except* the two tokens and the fencing, so that the
    file M10 writes holds nothing secret. Asserted on the bytes on disk, not on a list of keys."""
    spec = run_spec()
    write_box_files(tmp_path, spec)
    on_disk = (tmp_path / "spec.json").read_text("utf-8")
    assert RUN_TOKEN not in on_disk
    assert BROKER_TOKEN not in on_disk
    assert "What is 2+2?" in on_disk, "the fixture wrote nothing, so this asserts nothing"


def test_load_spec_reads_no_other_environment_variable(tmp_path: Path) -> None:
    """The contract's "never from any other environment variable": every other value comes from
    the files, so an environment contradicting them changes nothing."""
    spec = run_spec(fencing=4)
    write_box_files(tmp_path, spec)

    loaded = load_spec(
        run_dir=tmp_path,
        env={
            BROKER_TOKEN_ENV: BROKER_TOKEN,
            "OAF_API_URL": "http://attacker.test",
            "OAF_RUN_TOKEN": "run-PLANTED-from-the-environment",
            "OAF_FENCING": "99",
            "OAF_RUN_ID": "run_0190c0de0000700080000000000000ff",
        },
    )

    assert loaded.api_base_url == spec.api_base_url
    assert loaded.fencing == 4
    assert loaded.run_token.get_secret_value() == RUN_TOKEN


@pytest.mark.parametrize("missing", ["spec.json", "run_token", "fencing"])
def test_a_missing_box_file_is_refused_by_name(tmp_path: Path, missing: str) -> None:
    spec = run_spec()
    write_box_files(tmp_path, spec)
    (tmp_path / missing).unlink()

    with pytest.raises(SpecUnavailable) as raised:
        load_spec(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN})
    assert missing in str(raised.value)


def test_a_missing_broker_token_is_refused_without_printing_the_environment(
    tmp_path: Path,
) -> None:
    spec = run_spec()
    write_box_files(tmp_path, spec)

    with pytest.raises(SpecUnavailable) as raised:
        load_spec(run_dir=tmp_path, env={"OAF_API_URL": "http://relay.test:8081"})
    message = str(raised.value)
    assert BROKER_TOKEN_ENV in message
    assert "http://relay.test:8081" not in message, "the refusal echoed the environment"


@pytest.mark.parametrize("fencing", ["", "nought", "0", "-1", "1.5"])
def test_a_fencing_that_is_not_a_claim_generation_is_refused(tmp_path: Path, fencing: str) -> None:
    """The fencing is a claim generation: an integer of 1 or more. A file holding anything else is
    a broken box, and a box that guessed 1 would be a stale claim writing events."""
    spec = run_spec()
    write_box_files(tmp_path, spec)
    (tmp_path / "fencing").write_text(fencing, "utf-8")

    with pytest.raises(SpecUnavailable):
        load_spec(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN})


def test_a_fencing_file_with_surrounding_whitespace_is_read(tmp_path: Path) -> None:
    """The control for the test above: the refusals are about the value, not about the newline
    every one of these files is written with."""
    spec = run_spec(fencing=12)
    write_box_files(tmp_path, spec)
    (tmp_path / "fencing").write_text("  12\n", "utf-8")
    assert load_spec(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN}).fencing == 12


def test_a_run_token_file_is_read_whole_and_not_stripped_of_its_own_characters(
    tmp_path: Path,
) -> None:
    """A token is read as the file's text with one trailing newline removed and nothing else: a
    token differing from the real one by a stripped character authenticates as nobody, and the
    box would report ``auth.unauthenticated`` for a file that was written correctly."""
    spec = run_spec(run_token="run-PLANTED-with spaces-and-=padding==")
    write_box_files(tmp_path, spec)
    (tmp_path / "run_token").write_text("run-PLANTED-with spaces-and-=padding==\n", "utf-8")
    loaded = load_spec(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN})
    assert loaded.run_token.get_secret_value() == "run-PLANTED-with spaces-and-=padding=="


def test_a_spec_file_that_carries_a_secret_is_refused(tmp_path: Path) -> None:
    """S0-1 says the file holds no secret. One that does is refused rather than quietly
    overridden: the secret is already on a disk it should never have reached, and a box that ran
    anyway would leave that unreported."""
    spec = run_spec()
    write_box_files(tmp_path, spec)
    smuggled = json.loads((tmp_path / "spec.json").read_text("utf-8"))
    smuggled["run_token"] = "run-PLANTED-smuggled-in-the-spec-file"
    (tmp_path / "spec.json").write_text(json.dumps(smuggled), "utf-8")

    with pytest.raises(SpecUnavailable) as raised:
        load_spec(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN})
    message = str(raised.value)
    assert "run_token" in message
    assert "run-PLANTED-smuggled-in-the-spec-file" not in message, "the refusal echoed the value"


def test_a_malformed_spec_file_is_refused_without_the_tokens_in_the_message(
    tmp_path: Path,
) -> None:
    """The kernel measured this: ``EngineRunSpec.model_validate`` on a mapping of **plaintext**
    tokens puts the whole mapping in a structured ``ValidationError`` when a required field is
    missing. So the refusal is rendered here, and this test reads the text that comes out."""
    spec = run_spec()
    write_box_files(tmp_path, spec)
    broken = json.loads((tmp_path / "spec.json").read_text("utf-8"))
    del broken["run_id"]
    (tmp_path / "spec.json").write_text(json.dumps(broken), "utf-8")

    with pytest.raises(SpecUnavailable) as raised:
        load_spec(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN})
    rendered = f"{raised.value}{raised.value.args}"
    assert RUN_TOKEN not in rendered
    assert BROKER_TOKEN not in rendered
    assert "run_id" in rendered, "the refusal named no field, so it is not actionable"


def test_a_spec_file_that_is_not_json_is_refused(tmp_path: Path) -> None:
    spec = run_spec()
    write_box_files(tmp_path, spec)
    (tmp_path / "spec.json").write_text("{not json", "utf-8")
    with pytest.raises(SpecUnavailable):
        load_spec(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN})


def test_a_box_file_that_is_not_utf8_is_refused_rather_than_raising(tmp_path: Path) -> None:
    """``UnicodeDecodeError`` is a ``ValueError``, so neither the ``FileNotFoundError`` nor the
    ``OSError`` clause caught it: a token file written with the wrong encoding left ``load_spec``
    with a traceback, and the box died on status 1 instead of saying what was wrong."""
    spec = run_spec()
    write_box_files(tmp_path, spec)
    (tmp_path / "run_token").write_bytes(b"run-PLANTED-\xff\xfe-not-utf8")

    with pytest.raises(SpecUnavailable) as raised:
        load_spec(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN})
    assert "run_token" in str(raised.value)
    assert "UTF-8" in str(raised.value)


@pytest.mark.parametrize("token", ["", "ab", "abc"])
def test_a_token_too_short_for_the_masking_filter_is_refused(tmp_path: Path, token: str) -> None:
    """The filter will not mask a value under four characters, so nothing downstream could keep
    it out of an event. The refusal names the field, never the value."""
    spec = run_spec()
    write_box_files(tmp_path, spec)
    (tmp_path / "run_token").write_text(token, "utf-8")

    with pytest.raises(SpecUnavailable) as raised:
        load_spec(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN})
    assert "run_token" in str(raised.value)
    assert "too short" in str(raised.value)


def test_a_broker_token_too_short_for_the_masking_filter_is_refused(tmp_path: Path) -> None:
    """The control for the test above, on the other token: both are refused, and the message
    names which."""
    spec = run_spec()
    write_box_files(tmp_path, spec)
    with pytest.raises(SpecUnavailable) as raised:
        load_spec(run_dir=tmp_path, env={BROKER_TOKEN_ENV: "ab"})
    assert BROKER_TOKEN_ENV in str(raised.value)


def test_a_spec_whose_definition_carries_its_release_generation_loads(tmp_path: Path) -> None:
    """A frozen version records the release generation it was published under (oaf-api#77), and
    the orchestrator writes the frozen definition into the spec as it is. A kernel that does not
    know the field refused the whole spec, so every agent run exited 70 before the engine started
    (OpenAgenticFramework#101). The file is written by hand so the field is on disk whichever
    kernel built the fixture."""
    generation = "sha256:" + "0a" * 32
    spec = run_spec(fencing=3)
    write_box_files(tmp_path, spec)
    document = json.loads((tmp_path / "spec.json").read_text("utf-8"))
    document["definition"]["release_generation"] = generation
    (tmp_path / "spec.json").write_text(json.dumps(document), "utf-8")

    loaded = load_spec(run_dir=tmp_path, env={BROKER_TOKEN_ENV: BROKER_TOKEN})

    assert loaded.definition.release_generation == generation
