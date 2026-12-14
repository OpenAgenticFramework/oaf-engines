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


def test_every_image_job_asks_before_it_pushes() -> None:
    workflow = (SCRIPT.parent.parent / "workflows" / "images.yml").read_text("utf-8")
    for package in ("oaf-engines-minimal", "oaf-engines-engine-a"):
        check = max(
            workflow.find(f"package_visibility.py {package}"),
            workflow.find(f"package_visibility.py --public {package}"),
        )
        push = workflow.index(f"image=ghcr.io/openagenticframework/{package}")
        assert check < push, f"{package} is pushed before its visibility is checked"


@pytest.mark.parametrize(
    ("status", "body", "may_push"),
    [
        (200, {"visibility": "public"}, True),
        (200, {"visibility": "private"}, False),
        (200, {"visibility": "internal"}, False),
        (404, None, False),  # a published image whose package vanished is not "new"
        (200, {}, False),
        (403, None, False),
        (None, None, False),
    ],
)
def test_a_published_package_may_be_pushed_to_only_while_public(
    status: int | None, body: object, may_push: bool
) -> None:
    ok, why = _module().verdict_public(status, body)
    assert ok is may_push, why
    assert why


def test_every_image_this_release_ships_is_checked_public_before_and_after_its_push() -> None:
    """Which images are published is a licence decision, and it is stated twice in each job: the
    package's visibility before the push, and what an anonymous pull of the pushed digest must
    answer. ``oaf-engines-minimal`` bundles no third-party program and ``oaf-engines-engine-a``
    bundles an MIT-licensed one (oaf-engines#21), so both are public.

    Engine A's image was **private** while it shipped the vendor CLI, whose redistribution terms
    were unreviewed (decision D4). Retiring that CLI is what makes it publishable, so the two
    checks must have flipped together: a job left asking for *private* would refuse to push the
    image this change exists to publish, and -- worse in the other direction -- a job still
    asserting the pushed digest is **not** anonymously readable would fail on an image that is
    now meant to be. Both old spellings are asserted absent, because a stale one is the failure
    that reads as a licence decision nobody made."""
    workflow = (SCRIPT.parent.parent / "workflows" / "images.yml").read_text("utf-8")
    assert workflow.count("package_visibility.py --public oaf-engines-minimal") == 2
    assert workflow.count("package_visibility.py --public oaf-engines-engine-a") == 1
    # The private spellings, gone with the CLI that needed them.
    assert "package_visibility.py oaf-engines-engine-a" not in workflow
    assert '200) echo "the image is publicly readable"; exit 1' not in workflow
    # The job's after-push check, read from that job's own text onwards.
    engine_a = workflow[workflow.index("package_visibility.py --public oaf-engines-engine-a") :]
    assert '200) echo "anonymous pull allowed: public, as decided"' in engine_a
    assert "an anonymous pull of a published image was refused" in engine_a
    # And the notice the licences require is checked inside the image before it is pushed.
    assert "/opt/oaf/THIRD_PARTY_NOTICES.md" in engine_a
