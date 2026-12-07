# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""``clone_checkout``'s refusals before git runs: each is ``CheckoutFailed`` (so the engine reports
``git.checkout_failed``), never an ``OSError`` out of the box."""

from pathlib import Path

import pytest
from oaf_box.broker_access import DirectAccess
from oaf_kernel.contracts.m07_engines import Checkout
from pydantic import SecretStr

from oaf_engines.harness.checkout import CheckoutFailed, clone_checkout

TOKEN = SecretStr("brk-PLANTED-checkout-0001")


def _checkout(path: Path) -> Checkout:
    return Checkout(
        path=str(path),
        remote="http://127.0.0.1:9/c/con_x.github_git/acme/demo.git",
        ref="main",
        branch="oaf/run-0000001b",
    )


def test_a_file_at_the_checkout_path_is_a_failed_checkout(tmp_path: Path) -> None:
    (tmp_path / "repo").write_text("not a directory")
    with pytest.raises(CheckoutFailed):
        clone_checkout(
            _checkout(tmp_path / "repo"),
            workspace_path=str(tmp_path),
            broker_token=TOKEN,
            broker_access=DirectAccess(),
        )


def test_an_unreadable_checkout_directory_is_a_failed_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Listing the directory is refused (as for mode 000 when not root; simulated, so the test
    does not depend on the user it runs as)."""
    target = tmp_path / "repo"
    target.mkdir()

    def refused(self: Path) -> None:
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "iterdir", refused)
    with pytest.raises(CheckoutFailed):
        clone_checkout(
            _checkout(target),
            workspace_path=str(tmp_path),
            broker_token=TOKEN,
            broker_access=DirectAccess(),
        )


def test_a_non_empty_checkout_directory_is_a_failed_checkout(tmp_path: Path) -> None:
    target = tmp_path / "repo"
    target.mkdir()
    (target / "left-over").write_text("x")
    with pytest.raises(CheckoutFailed):
        clone_checkout(
            _checkout(target),
            workspace_path=str(tmp_path),
            broker_token=TOKEN,
            broker_access=DirectAccess(),
        )
