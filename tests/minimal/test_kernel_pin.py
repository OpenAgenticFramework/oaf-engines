# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Every kernel pin in ``pyproject.toml`` names one commit (oaf-engines, after #258's bump).

There are two: the ``[tool.uv.sources]`` ``rev`` and the ``[tool.uv] override-dependencies`` URL.
The override exists because oaf-box pins the kernel without this package's extras, and two git URLs
for one package cannot both be installed.

**They disagreed and nothing noticed.** The override sat at ``bc8b8d7`` while the ``rev`` moved to
``b2a3e907`` and then to ``9bd3aa18``. ``uv lock`` resolved the ``rev`` each time, so the images
carried the right kernel and the file said otherwise -- a lie no build failed on. Installing the
override's commit would have run a kernel with neither ``listRunOperations`` nor #258's schema
details, which reads as "the fix did not work".

**And the prose above the pin is a third claim about the same commit**, which went stale on its own:
it read "oaf-kernel main at b2a3e90" while the pin beside it was ``68b8e4c``, two bumps later. The
pin is read by ``uv`` and the sentence is read by people, and only one of them fails when they
disagree -- so the sentence is checked here too (oaf-engines#55).
"""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PYPROJECT = ROOT / "pyproject.toml"
LOCK = ROOT / "uv.lock"


def _kernel_pins() -> list[str]:
    """Every kernel revision named by a LIVE line of ``pyproject.toml``, as a list so repeats stay
    visible.

    **Comments are dropped and a non-commit revision still counts**, both from a review round. The
    first version matched any line, so a commented-out pin was read as a real one; and it required
    40 hex characters, so a tag or branch form -- ``@v0.8.0``, ``@main`` -- was invisible rather
    than failing, which is the wrong way for a pin check to be wrong.
    """
    live = [
        line for line in PYPROJECT.read_text().splitlines() if not line.lstrip().startswith("#")
    ]
    text = "\n".join(live)
    return re.findall(r"oaf-kernel(?:\.git@|[^\n]*?rev = \")([^\"\s,\]]+)", text)


def _live() -> str:
    """The file with comments removed -- whole-line **and inline**.

    Inline matters: a live TOML line ending ``# oaf-old.git@deadbee`` is a comment to TOML and was a
    pin to the URL pattern below, which is unanchored. A round found that.
    """
    kept = []
    for line in PYPROJECT.read_text().splitlines():
        if line.lstrip().startswith("#"):
            continue
        kept.append(re.sub(r"\s#.*$", "", line))
    return "\n".join(kept)


def _pins_by_package() -> dict[str, str]:
    """Every package this file pins by revision, from its live lines, as ``{package: sha}``.

    Both forms in use: ``[tool.uv.sources]``'s ``name = { … rev = "…" }`` on one line, and an
    ``override-dependencies`` URL's ``…<package>.git@<sha>``.

    **It is sensitive to how a pin is written**, and the extraction-count test below is what keeps
    that from being silent: a pin spelled another way is counted there and missing
    here, so it fails rather than disappearing. A round named that case.
    """
    live = _live()
    pins: dict[str, str] = {}
    for name, sha in re.findall(r'^(oaf-[a-z-]+) = \{[^\n]*?rev = "([^"]+)"', live, re.M):
        pins[name] = sha
    for name, sha in re.findall(r"(oaf-[a-z-]+)\.git@([0-9a-f]{7,40})", live):
        pins.setdefault(name, sha)
    return pins


def _comment_claims() -> list[tuple[str, str]]:
    """Every ``<package> main at <sha>`` a comment claims, as a **list** so repeats stay visible.

    A dict kept only the last claim per package, so a stale sentence earlier in the file vanished
    from the data and the check passed over it -- found by a round. Every claim is compared now.

    History lines read "On top of <sha> (…)" rather than "<package> main at <sha>", so they are not
    claims about the current pin and do not match. A second "main at" sentence for one package is a
    real fault and now fails.
    """
    comments = "\n".join(
        line for line in PYPROJECT.read_text().splitlines() if line.lstrip().startswith("#")
    )
    return re.findall(r"(oaf-[a-z-]+) main at ([0-9a-f]{7,40})", comments)


class KernelPin(unittest.TestCase):
    def test_every_kernel_pin_names_the_same_commit(self) -> None:
        """Counted as a list before being compared as a set.

        My first version asserted the SET had two entries, which is false exactly when the pins
        agree -- the passing case. Two identical pins collapse to one element, so a set's size says
        nothing about how many pins were found.
        """
        found = _kernel_pins()
        self.assertGreaterEqual(len(found), 2, f"expected both pins, found {found}")
        self.assertEqual(len(set(found)), 1, f"the kernel pins disagree: {sorted(set(found))}")

    def test_every_comment_names_the_commit_that_is_pinned(self) -> None:
        """The sentence a reader believes and the revision ``uv`` installs are one claim.

        This file already guards two pins against each other. This is the third copy, in prose, and
        it is the one that drifted: the comment said ``b2a3e90`` while the pin said ``68b8e4c``.

        **What this proves, exactly: the comment's text is a prefix of the pinned commit.** Not
        "the comment names the pinned commit" -- the comment is written in git's short form, and a
        7-character prefix is shared by any commit starting with those characters. An earlier
        version of this docstring claimed it "cannot name a *different* commit", which a round
        showed to be false, so the claim is narrowed rather than the check tightened: requiring
        40 characters in a sentence people read is the worse trade. The drift it does catch is
        the one that has happened twice -- a comment left naming an *older* pin, which shares no
        prefix with the new one.
        """
        pins, claims = _pins_by_package(), _comment_claims()
        self.assertTrue(pins, "no pin was found at all; this guard is checking nothing")

        # **Iterated over the PINS, which is the direction that keeps the promise.** The first
        # version iterated the claims, so a package pinned with no sentence was never checked, and
        # its "at least two claims" floor stopped meaning anything the moment a third package was
        # added. A round found both.
        for package, pinned in sorted(pins.items()):
            with self.subTest(pinned=package):
                mine = [sha for name, sha in claims if name == package]
                self.assertTrue(
                    mine, f"{package} is pinned at {pinned} and no comment says where it is"
                )
                # Every claim, not the last: a stale sentence above a correct one is what a dict
                # silently dropped.
                for claimed in mine:
                    self.assertTrue(
                        pinned.startswith(claimed),
                        f"a comment says {package} is at {claimed} and the pin is {pinned}",
                    )

        # The other direction too: a sentence about a package nothing pins is a leftover.
        for package, claimed in claims:
            with self.subTest(claimed=package):
                self.assertIn(
                    package, pins, f"a comment claims {package} at {claimed} but nothing pins it"
                )

    def test_every_revision_in_the_file_was_extracted(self) -> None:
        """Count what the file contains against what the patterns found.

        Without this, a pin spelled another way -- a table-form source with ``rev`` on its own line,
        say -- is invisible to BOTH directions above: nothing requires it to have a comment and
        nothing compares it. Counting turns that silence into a failure. oaf-kernel is pinned twice,
        by ``rev`` and by the override URL, which is why the expected count is one more than the
        number of packages.
        """
        live = _live()
        present = len(re.findall(r'rev = "', live)) + len(re.findall(r"\.git@[0-9a-f]{7,40}", live))
        self.assertEqual(
            len(_pins_by_package()) + 1,
            present,
            "a revision in this file was not extracted by the pin patterns; see the docstring",
        )

    def test_the_lock_resolved_that_commit(self) -> None:
        """So the file and what a box installs are the same claim."""
        pins = set(_kernel_pins())
        locked = set(re.findall(r"oaf-kernel\.git\?rev=([0-9a-f]{40})", LOCK.read_text()))
        self.assertTrue(locked, "the lock names no kernel rev; the probe is wrong")
        self.assertEqual(locked, pins, f"lock {sorted(locked)} vs pyproject {sorted(pins)}")


if __name__ == "__main__":
    unittest.main()
