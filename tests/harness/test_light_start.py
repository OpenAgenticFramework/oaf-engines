# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""A box starts fast: PID 1 and the reaper import only what they run.

PID 1 used to import the whole harness, the kernel contracts and both engines before it started
the worker, and the reaper imported the kernel contracts again through ``oaf_engines.harness``.
On a one-CPU box each of those imports took seconds, one after the other, before the worker could
begin its own. These tests check the import graph in a fresh interpreter, because ``sys.modules``
in the test process already holds everything.

Each absence check has a control: the same probe on the module that does pull the heavy tree,
so a probe that could never see a module would fail here rather than pass.
"""

import json
import subprocess
import sys
from collections.abc import Sequence
from typing import Any

import pytest

from oaf_engines.harness import entry
from oaf_engines.harness import main as harness_main

#: What PID 1 and the reaper must not import.
HEAVY = (
    "oaf_kernel.contracts.m07_engines",
    "pydantic",
    "httpx",
    "fastapi",
    "oaf_engines.engine_a",
    "oaf_engines.minimal",
    "oaf_engines.harness.main",
)


def _imported_after(statement: str) -> set[str]:
    probe = f"import json, sys\n{statement}\nprint(json.dumps(sorted(sys.modules)))"
    out = subprocess.run(
        [sys.executable, "-I", "-c", probe], check=True, capture_output=True, text=True
    )
    return set(json.loads(out.stdout))


@pytest.mark.parametrize(
    "statement",
    [
        "import oaf_engines.harness.entry",
        "import oaf_engines.harness.reaper",
        "from oaf_engines.harness.seal import supervise",
    ],
)
def test_pid_1_and_the_reaper_import_nothing_heavy(statement: str) -> None:
    loaded = _imported_after(statement)
    assert not loaded & set(HEAVY)


def test_the_probe_sees_the_heavy_tree_where_it_is_imported() -> None:
    loaded = _imported_after("import oaf_engines.harness.main")
    assert {"oaf_kernel.contracts.m07_engines", "pydantic", "oaf_engines.minimal"} <= loaded


def test_the_worker_imports_a_coding_engine_only_for_a_run_that_pins_one() -> None:
    """The coding engine costs its own import, so it is not imported for a minimal run. The control
    lists the engines, which imports it — without that half the first two assertions would also
    hold for an engine that does not exist at all."""
    coding = ("oaf_engines.engine_a",)
    loaded = _imported_after("import oaf_engines.harness.main")
    assert not loaded & set(coding)
    picked = _imported_after(
        "from oaf_engines.harness.main import ENGINES\n"
        "from oaf_engines.minimal.engine import ENGINE_ID\n"
        "assert ENGINES.get(ENGINE_ID) is not None"
    )
    assert not picked & set(coding)
    control = _imported_after(
        "from oaf_engines.harness.main import ENGINES\nassert len(list(ENGINES)) == 2"
    )
    assert set(coding) <= control


def test_engines_answers_every_id_this_release_has() -> None:
    from oaf_engines.engine_a import ENGINE_ID as ENGINE_A_ID
    from oaf_engines.engine_a import EngineA
    from oaf_engines.minimal import MinimalEngine
    from oaf_engines.minimal.engine import ENGINE_ID

    engines = harness_main.ENGINES
    assert engines.get(ENGINE_ID) is MinimalEngine
    assert engines.get(ENGINE_A_ID) is EngineA
    assert engines.get("no-such-engine") is None
    # The retired id answers nothing, which is what makes the swap a swap rather than an addition
    # (oaf-engines#21). A registry that still answered it would hand M09 an engine whose image no
    # longer carries that CLI.
    assert engines.get("engine_a.claude_code") is None
    assert dict(engines) == {
        ENGINE_ID: MinimalEngine,
        ENGINE_A_ID: EngineA,
    }


def test_the_harness_package_still_exports_its_names() -> None:
    import oaf_engines.harness as harness
    from oaf_engines.harness.spec import load_spec

    assert harness.load_spec is load_spec
    for name in harness.__all__:
        assert getattr(harness, name) is not None
    with pytest.raises(AttributeError):
        _ = harness.not_a_name


def test_no_arguments_starts_the_worker_under_the_reaper(monkeypatch: pytest.MonkeyPatch) -> None:
    from oaf_engines.harness import seal

    started: list[Sequence[str]] = []

    def supervise(worker: Sequence[str], **_: Any) -> None:
        started.append(worker)
        raise SystemExit(0)

    monkeypatch.setattr(seal, "supervise", supervise)
    with pytest.raises(SystemExit):
        entry.main([])
    assert started == [[sys.executable, "-m", "oaf_engines.harness.main", "--worker"]]


def test_any_argument_goes_to_the_harness(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Sequence[str] | None] = []

    def harness(argv: Sequence[str] | None = None, **_: Any) -> int:
        seen.append(argv)
        return 42

    monkeypatch.setattr(harness_main, "main", harness)
    assert entry.main(["--self-test"]) == 42
    assert entry.main(["--worker", "--release-fd", "5"]) == 42
    assert seen == [["--self-test"], ["--worker", "--release-fd", "5"]]


def test_the_command_is_the_light_entry_point() -> None:
    import tomllib
    from pathlib import Path

    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    scripts = tomllib.loads(pyproject.read_text("utf-8"))["project"]["scripts"]
    assert scripts["oaf-engine"] == "oaf_engines.harness.entry:main"
