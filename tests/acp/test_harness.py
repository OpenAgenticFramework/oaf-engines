# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The box finds the ACP tool installed in its image, and changes nothing when there is none."""

import ctypes
import json
import sys
from pathlib import Path

import pytest
import yaml
from oaf_kernel.contracts.m07_engines import EngineDescriptor

from oaf_engines.acp.engine import AcpEngine
from oaf_engines.acp.settings import TOOL_ENV, known_tool_path
from oaf_engines.harness import main as harness_main
from oaf_engines.harness.main import (
    ENGINES,
    EXIT_OK,
    EXIT_SOFTWARE,
    EXIT_USAGE,
    box_descriptors,
    main,
    self_test,
)
from oaf_engines.minimal.engine import IMAGE_DIGEST_UNSET
from tests.fixtures import frozen_agent, run_spec


@pytest.fixture(autouse=True)
def _dumpable_again() -> object:
    """``--self-test`` seals the process that runs it, as a run does; this one is pytest."""
    yield
    if sys.platform.startswith("linux"):
        ctypes.CDLL(None).prctl(4, 1, 0, 0, 0)  # PR_SET_DUMPABLE, 1


@pytest.fixture
def fake_tool_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An installed tool whose command is a script that prints its version."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    command = bin_dir / "fake-tool"
    command.write_text("#!/bin/sh\necho 1.2.3\n")
    command.chmod(0o755)
    data = yaml.safe_load(known_tool_path("qwen-code").read_text())
    data.update(
        name="fake-tool",
        version="1.2.3",
        command=["fake-tool", "--acp"],
        version_command=["fake-tool", "--version"],
        login_paths=[".fake-tool/login.json"],
    )
    path = tmp_path / "coding-tool.yaml"
    path.write_text(yaml.safe_dump(data))
    monkeypatch.setenv(TOOL_ENV, str(path))
    monkeypatch.setenv("PATH", f"{bin_dir}:/usr/bin:/bin")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    return path


def test_without_a_tool_the_engine_list_and_self_test_are_unchanged(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(TOOL_ENV, raising=False)
    assert set(ENGINES) == {"minimal", "engine_a.opencode"}
    assert {d.engine_id for d in box_descriptors()} == {"minimal", "engine_a.opencode"}
    assert self_test() == EXIT_OK
    assert capsys.readouterr().out.strip() == "ok"


def test_an_installed_tool_is_listed_and_answers_its_id(fake_tool_file: Path) -> None:
    assert set(ENGINES) == {"minimal", "engine_a.opencode", "engine_a.fake_tool"}
    assert ENGINES["engine_a.fake_tool"] is AcpEngine
    [listed] = [d for d in box_descriptors() if d.engine_id == "engine_a.fake_tool"]
    assert listed.version == "1.2.3"


def test_a_run_pinning_the_installed_tool_gets_an_acp_engine(fake_tool_file: Path) -> None:
    spec = run_spec(definition=frozen_agent(engine_id="engine_a.fake_tool", engine_version="1.2.3"))
    engine = harness_main._engine_for(spec)
    assert isinstance(engine, AcpEngine)
    assert engine.tool.name == "fake-tool"
    assert engine.descriptor.engine_id == "engine_a.fake_tool"


def test_self_test_passes_with_a_good_tool(
    fake_tool_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert self_test() == EXIT_OK
    assert capsys.readouterr().out.strip() == "ok"


def test_self_test_fails_when_the_tool_command_is_missing(
    fake_tool_file: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    assert self_test() == EXIT_SOFTWARE
    assert "fake-tool" in capsys.readouterr().err


def test_self_test_fails_on_a_wrong_tool_version(
    fake_tool_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "bin" / "fake-tool").write_text("#!/bin/sh\necho 1.2.2\n")
    assert self_test() == EXIT_SOFTWARE
    assert "1.2.3" in capsys.readouterr().err


def test_self_test_fails_when_a_login_file_is_present(
    fake_tool_file: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    login = tmp_path / "home" / ".fake-tool" / "login.json"
    login.parent.mkdir()
    login.write_text("{}")
    assert self_test() == EXIT_SOFTWARE
    assert str(login) in capsys.readouterr().err


def test_self_test_fails_on_an_unreadable_settings_file(
    fake_tool_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake_tool_file.write_text("protocol: nope\n")
    assert self_test() == EXIT_SOFTWARE


def test_print_coding_tool_prints_a_known_settings_file(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["--print-coding-tool", "qwen-code"]) == EXIT_OK
    assert capsys.readouterr().out == known_tool_path("qwen-code").read_text()


def test_print_coding_tool_refuses_an_unknown_name(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--print-coding-tool", "nope"]) != EXIT_OK
    err = capsys.readouterr().err
    assert "claude-code" in err and "qwen-code" in err


def test_the_version_check_leaves_nothing_in_the_images_home(
    fake_tool_file: Path, tmp_path: Path
) -> None:
    """The version command runs with a scratch HOME, so the image check never writes state into the
    HOME it then checks for logins (and the build need not swap HOME to stay clean)."""
    (tmp_path / "bin" / "fake-tool").write_text('#!/bin/sh\ntouch "$HOME/marker"\necho 1.2.3\n')
    assert self_test() == EXIT_OK
    assert not (tmp_path / "home" / "marker").exists()


def test_print_descriptor_is_an_engines_json_entry(
    fake_tool_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["--print-coding-tool-descriptor"]) == EXIT_OK
    entry = json.loads(capsys.readouterr().out)
    assert entry["engine_id"] == "engine_a.fake_tool"
    assert entry["image_digest"] == IMAGE_DIGEST_UNSET
    descriptor = EngineDescriptor.model_validate(entry)
    assert tuple(descriptor.supported_provider_protocols) == ("openai_chat",)


def test_print_descriptor_without_a_tool_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(TOOL_ENV, raising=False)
    assert main(["--print-coding-tool-descriptor"]) == EXIT_USAGE
    assert "no coding tool is installed" in capsys.readouterr().err


def test_check_without_a_tool_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv(TOOL_ENV, raising=False)
    assert main(["--check-coding-tool"]) == EXIT_USAGE
    assert "no coding tool is installed" in capsys.readouterr().err


def test_check_prints_each_result_and_fails_on_any(
    fake_tool_file: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from oaf_engines.acp import check

    monkeypatch.setattr(
        check, "run_checks", lambda tool, workdir: [("edits_a_file", None), ("x", "it broke")]
    )
    assert main(["--check-coding-tool"]) == EXIT_SOFTWARE
    assert capsys.readouterr().out.splitlines() == ["ok edits_a_file", "FAIL x: it broke"]
    monkeypatch.setattr(check, "run_checks", lambda tool, workdir: [("edits_a_file", None)])
    assert main(["--check-coding-tool"]) == EXIT_OK
