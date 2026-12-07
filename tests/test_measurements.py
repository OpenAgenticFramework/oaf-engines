# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The measurement scripts' own housekeeping: a run removes only the directory it made."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "measurements"


def _load(name: str) -> ModuleType:
    sys.path.insert(0, str(SCRIPTS))
    try:
        spec = importlib.util.spec_from_file_location(f"measure_{name}", SCRIPTS / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(SCRIPTS))


def test_resume_run_given_a_root_works_in_a_new_directory_inside_it_and_removes_only_that(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--root`` names a parent. What was there before the run is still there after it; the run's
    own directory was new, inside it, and is gone."""
    resume = _load("engine_a_resume")
    parent = tmp_path / "keep"
    parent.mkdir()
    (parent / "precious.txt").write_text("not the script's")
    (parent / "sub").mkdir()
    used: list[Path] = []

    async def measure(root: Path) -> int:
        assert root.parent == parent and root.is_dir() and not any(root.iterdir())
        (root / "w").mkdir()
        used.append(root)
        return 0

    monkeypatch.setattr(resume, "measure", measure)
    monkeypatch.setattr(resume.shutil, "which", lambda name: "/planted/cli")
    assert resume.main(["--root", str(parent)]) == 0
    [root] = used
    assert not root.exists()
    assert (parent / "precious.txt").read_text() == "not the script's"
    assert (parent / "sub").is_dir()


def test_resume_run_refuses_a_root_that_does_not_exist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resume = _load("engine_a_resume")
    called: list[Any] = []

    async def measure(root: Path) -> int:
        called.append(root)
        return 0

    monkeypatch.setattr(resume, "measure", measure)
    monkeypatch.setattr(resume.shutil, "which", lambda name: "/planted/cli")
    with pytest.raises(SystemExit):
        resume.main(["--root", str(tmp_path / "missing")])
    assert called == [] and not (tmp_path / "missing").exists()
