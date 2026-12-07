# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The images workflow's pre-push check: push only to a private package, or a new one."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / ".github" / "scripts" / "package_visibility.py"


def _module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("package_visibility", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("status", "body", "may_push"),
    [
        (200, {"visibility": "private"}, True),
        (200, {"visibility": "internal"}, True),
        (404, None, True),  # first push: created private by default
        (200, {"visibility": "public"}, False),
        (200, {}, False),
        (200, "not an object", False),
        (403, None, False),
        (500, None, False),
        (None, None, False),  # no answer at all
    ],
)
def test_only_a_private_or_missing_package_may_be_pushed_to(
    status: int | None, body: object, may_push: bool
) -> None:
    ok, why = _module().verdict(status, body)
    assert ok is may_push, why
    assert why


def test_both_image_jobs_ask_before_they_push() -> None:
    workflow = (SCRIPT.parent.parent / "workflows" / "images.yml").read_text("utf-8")
    for package in ("oaf-engines-minimal", "oaf-engines-engine-a"):
        check = workflow.index(f"package_visibility.py {package}")
        push = workflow.index(f"image=ghcr.io/openagenticframework/{package}")
        assert check < push, f"{package} is pushed before its visibility is checked"
