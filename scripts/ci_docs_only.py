# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Decide whether a change is documentation-only, so CI can skip the expensive jobs (#698).

Usage:
    python3 -I scripts/ci_docs_only.py <base> <head>   # the decision; always exits 0
    python3 -I scripts/ci_docs_only.py --inventory     # the guard; exits non-zero on a fault

Prints one line per changed path (``light`` or ``heavy``, with the reason), then ``docs_only=true``
or ``docs_only=false``, and appends the same ``docs_only=`` line to ``$GITHUB_OUTPUT`` when it is
set. It always exits 0: the answer is the output, and any doubt is ``false``.

A path is light by EXTENSION: a ``*.md`` file, or a ``*.svg`` or ``*.png`` file under ``docs/``, and
none of the paths below. Any other file type is heavy wherever it is, including under ``docs/`` (a
YAML, JSON or script there may be something a check or the install reads -- ``docs/_config.yml`` is
the one such file here today). A change is documentation-only when it has at least one path and
every path is light.

**Which copy of this script runs.** CI never runs the pull request's own copy: the decision is made
from the file at the trusted base revision (``git show <base>:scripts/ci_docs_only.py``), so a pull
request cannot edit the classifier to skip its own checks. A base with no copy of the script
answers ``false``.

**Fail safe toward running.** Every way of not knowing answers ``false``, which runs everything: an
all-zero base (a new branch or a first push), a base or head git cannot find, a failed diff, an
empty diff, and any exception. A wrong ``false`` costs one run; a wrong ``true`` merges an untested
change -- and in this repository an untested change can reach an engine image, which is the piece
that cannot be swapped in place on a running install. So every uncertain case runs.

WHAT STAYS HEAVY ALTHOUGH IT IS DOCUMENTATION, AND HOW THE LIST WAS DERIVED
---------------------------------------------------------------------------
Derived for THIS repository, not copied from the glue repository's list, by:

* ``git ls-files '*.md'`` -- every markdown file in the tree and the directory it sits in;
* ``grep -rn docs tests measurements`` and ``grep -rnE '\\.md\\b|README' tests src`` -- every
  mention of a documentation path in a check;
* ``grep -n '^COPY' images/*/Dockerfile`` -- every file that is a BUILD INPUT of an image. A
  markdown file copied into an image is a shipped asset, not documentation, and this repository's
  images cannot be swapped in place on a running install.

**That last search is the one that found something, and it is the whole reason this list is not
empty:** ``images/minimal/Dockerfile`` and ``images/engine-a/Dockerfile`` both carry

    COPY pyproject.toml uv.lock README.md ./

ahead of ``uv sync --frozen``, so the repository's top-level ``README.md`` is a declared build input
of both engine images. It is in ``HEAVY_DOCS`` for that reason and no other: editing it rebuilds
images, and an engine image is the piece that cannot be swapped in place on a running install, so
the ``image`` job must run. Nothing else makes it special -- it is not read by a check, and the
same file in oaf-box, whose Dockerfiles do not copy it, is light there.

No markdown file under ``docs/`` is read by any check or copied into an image: ``docs/`` holds six
``*.md`` files and ``docs/_config.yml``, and nothing in ``tests/`` or ``measurements/`` opens any of
them. The markdown a check DOES read is under ``tests/``:
``tests/assistant_tools/descriptions/*.md``, read by
``tests/assistant_tools/test_workflow_tools.py``. It is covered by the directory rule below rather
than by a per-file entry.

The exceptions are whole DIRECTORIES where a markdown file may be a fixture, a template or
something a build reads (``HEAVY_MD_DIRS``), so a ``*.md`` outside ``docs/`` stays heavy there:

* ``.github/`` -- the composite action, ``dependabot.yml``, ``CODEOWNERS`` and
  ``.github/scripts/package_visibility.py``, which ``tests/test_package_visibility.py`` reads.
  The three prose templates are carved back out by ``LIGHT_DOCS``, by exact path.
* ``images/`` -- in ``images.yml``'s path filter, and the Dockerfiles ``test.yml``'s ``image`` job
  builds. An engine image cannot be swapped in place on a running install, so anything inside
  ``images/`` is treated as affecting an image.
* ``measurements/`` -- the measurement scripts, loaded and run by
  ``tests/test_measurements.py``; a markdown file beside them is part of that set
  (``measurements/results/`` already holds a recorded run).
* ``scripts/`` -- this file lives here; a markdown file beside it is something it reads.
* ``src/`` -- ``COPY src ./src`` in both Dockerfiles, and ``src/oaf_engines`` is the packaged wheel.
  A markdown file there is a shipped runtime asset, the way oaf-api's prompt files are: loaded with
  ``importlib.resources`` and baked into the image. There is none today; the rule is here so the
  first one cannot arrive classified light.
* ``tests/`` -- ``tests/assistant_tools/descriptions/*.md`` ARE read by the unit suite, so this is
  the entry with a live reader behind it rather than a precaution.

Paths and extensions are compared case-sensitively, so a ``.MD`` or ``.PNG`` file is heavy: git
paths are case-sensitive and an unexpected spelling is a reason to run, not to skip. Renames are
split into their two paths (``--no-renames``), so moving a heavy file into ``docs/`` is still heavy.
"""

import os
import re
import subprocess
import sys

#: Documentation paths that a check in THIS repository reads, or that an image build copies, so a
#: change to one must run everything. A trailing ``/`` makes an entry a directory prefix; anything
#: else is one exact path.
#:
#: ``README.md``: a build input of images/minimal/Dockerfile and images/engine-a/Dockerfile
#: (``COPY pyproject.toml uv.lock README.md ./``), so editing it rebuilds both engine images.
HEAVY_DOCS: tuple[str, ...] = ("README.md",)

#: Prose templates under ``.github/`` that no check reads, allowlisted BY EXACT PATH. ``.github/``
#: stays in ``HEAVY_MD_DIRS`` -- the safe direction -- and these three are carved out of it.
#:
#: Derived for THIS repository by ``git ls-files .github``, judging each tracked file, not by
#: copying another repository's list. Everything else under ``.github/`` is a workflow, a composite
#: action, ``dependabot.yml``, ``CODEOWNERS`` or a script, all heavy by extension already. Nothing
#: in ``scripts/``, ``tests/`` or any workflow opens any of the three (``grep -rn
#: 'ISSUE_TEMPLATE|pull_request_template'`` over ``.github/workflows``, ``scripts`` and ``tests``
#: returns nothing), and ``.github/CODEOWNERS`` does not name them either -- and a CODEOWNERS entry
#: would be a review requirement, not a check that reads the file, so it would not make one heavy.
#:
#: The count is three HERE. It is not three everywhere: oaf-kernel has a fourth,
#: ``ISSUE_TEMPLATE/kernel-release.md``, and a copied three-path list would have left it heavy. So
#: this list is enumerated per repository rather than shared.
#:
#: WHAT THIS BUYS, stated accurately. It does NOT make the duplicate-template pull requests that
#: every repository merged recently free: the duplicate deleted there was
#: ``.github/PULL_REQUEST_TEMPLATE.md``, the UPPER-CASE path, which no longer exists. There is no
#: entry for it, because an entry for an absent path is exactly the rot ``--inventory`` exists to
#: catch (``tests/test_ci_docs_only.py`` asserts every path here is tracked). What it buys is
#: future edits to the lower-case template that does exist, and to the two issue templates.
#:
#: Matched by EQUALITY, never by prefix. A prefix match would serve
#: ``pull_request_template.mdx`` as an allowlisted template before the extension rule ever ran, and
#: would also pass ``pull_request_template.md.bak`` and ``ISSUE_TEMPLATE/bug_report.md.old``. A
#: mutation of this to ``startswith`` survived in a sibling repository because none of its six
#: near-miss fixtures could tell equality from prefix; those three spellings are fixtures here.
LIGHT_DOCS = (
    ".github/pull_request_template.md",
    ".github/ISSUE_TEMPLATE/bug_report.md",
    ".github/ISSUE_TEMPLATE/feature_request.md",
)

DOCS_IMAGE_EXTS = (".svg", ".png")

#: Directories where a ``*.md`` file may be a fixture, a template, a shipped runtime asset or
#: something a build reads.
HEAVY_MD_DIRS = (".github/", "images/", "measurements/", "scripts/", "src/", "tests/")

_ZERO = re.compile(r"^0+$")
_SHA = re.compile(r"^[0-9a-f]{7,64}$")


def classify(path: str) -> tuple[bool, str]:
    """(light, reason) for one changed path."""
    for heavy in HEAVY_DOCS:
        if path == heavy or (heavy.endswith("/") and path.startswith(heavy)):
            return False, f"read by a check ({heavy})"
    # AFTER HEAVY_DOCS on purpose: if a check ever starts reading one of these templates, a single
    # line in HEAVY_DOCS makes it heavy again and this list does not have to change. Equality, not
    # a prefix -- see LIGHT_DOCS.
    if path in LIGHT_DOCS:
        return True, "prose template under .github/ that no check reads"
    if path.startswith("docs/") and path.endswith(DOCS_IMAGE_EXTS):
        return True, "image under docs/"
    if path.endswith(".md"):
        for heavy in HEAVY_MD_DIRS:
            if path.startswith(heavy):
                return False, f"markdown under {heavy}"
        return True, "markdown file"
    return False, "not documentation"


def decide(paths: list[str]) -> tuple[bool, list[str]]:
    """(docs_only, report lines). An empty change is not documentation-only."""
    if not paths:
        return False, ["heavy  <no changed paths: cannot tell, so run>"]
    lines, light_all = [], True
    for path in paths:
        light, reason = classify(path)
        light_all = light_all and light
        lines.append(f"{'light' if light else 'heavy'}  {path}  ({reason})")
    return light_all, lines


def changed_paths(base: str, head: str) -> list[str] | None:
    """The paths changed from the merge base of base and head to head.

    ``None`` when git cannot say, which the caller turns into ``docs_only=false``.
    """
    if not (_SHA.match(base) and _SHA.match(head)) or _ZERO.match(base):
        return None
    r = subprocess.run(
        ["git", "diff", "--no-renames", "--name-only", "-z", f"{base}...{head}"],
        capture_output=True,
    )
    if r.returncode != 0:
        sys.stderr.write(r.stderr.decode(errors="replace"))
        return None
    return [p for p in r.stdout.decode(errors="replace").split("\0") if p]


# ------------------------------------------------------------------------------------------- #
# The inventory guard (`--inventory`): a path nobody has classified yet
# ------------------------------------------------------------------------------------------- #
#
# `*.md` is light BY EXTENSION and `HEAVY_MD_DIRS` is a list of known-heavy prefixes, so markdown
# in a directory nobody has thought about falls through to light. A pull request adding
# `prompts/system.md` -- a runtime asset -- therefore reads as documentation-only.
#
# That fall-through is deliberate and must stay: rule 1 of the ticket is that markdown is light by
# extension, and an allowlist of light directories would make every NEW documentation directory
# heavy, which is the opposite failure. So the hole is closed by a GUARD, not by inverting the
# rules.
#
# `--inventory` classifies every tracked `*.md` path and fails on any that reads as light from
# outside the areas below. CI runs it in a step carrying **NO gate**, inside the required job that
# always runs. Gating it would switch the guard off by exactly the condition it exists to detect:
# the classifier would answer light, the suite would skip, and the inventory would never execute.
#
# It reads THIS tree's copy of the rules, not the base revision's -- unlike the decision above,
# whose whole point is to be untamperable. The question here is about the tree being proposed, and
# a pull request cannot relax the rules to dodge it: editing `scripts/ci_docs_only.py` or
# `tests/test_ci_docs_only.py` is a `*.py` change, heavy by extension, so the gate runs everything
# for it anyway.

#: Where a tracked markdown file may read as light with nobody having said so: the documentation
#: site, and the repository's own top-level files.
LIGHT_MD_AREAS = ("docs/",)


def in_a_light_area(path: str) -> bool:
    """May a markdown file at this path read as light without anybody having classified it?

    An allowlisted template HAS been classified -- by exact path, deliberately -- so it is not a
    stray. Membership again, never a prefix.
    """
    return path in LIGHT_DOCS or "/" not in path or path.startswith(LIGHT_MD_AREAS)


def stray_markdown(paths: list[str]) -> list[str]:
    """Paths that read as light from outside the light areas: unclassified, so a fault."""
    return sorted(p for p in paths if classify(p)[0] and not in_a_light_area(p))


def tracked_markdown() -> list[str] | None:
    """Every tracked ``*.md`` path, or ``None`` when git could not be asked."""
    r = subprocess.run(["git", "ls-files", "-z", "*.md"], capture_output=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr.decode(errors="replace"))
        return None
    return [p for p in r.stdout.decode(errors="replace").split("\0") if p]


def inventory() -> int:
    """Fail when a tracked markdown path reads as light from a place nobody has classified.

    Unlike the decision, this EXITS NON-ZERO on a fault -- and also when it could not look. An
    empty file list means the instrument failed, not that the tree is clean, so it is exit 2 and
    not a pass.
    """
    paths = tracked_markdown()
    if paths is None:
        print("could not list tracked markdown: git ls-files failed", file=sys.stderr)
        return 2
    if not paths:
        print("no tracked markdown at all: this check cannot have looked", file=sys.stderr)
        return 2
    stray = stray_markdown(paths)
    print(f"classified {len(paths)} tracked markdown paths, {len(stray)} unclassified")
    for path in stray:
        print(f"unclassified  {path}  (reads as light, outside docs/ and the top level)")
    if stray:
        print(
            "Each path above is in a directory nobody has classified. Add that directory to"
            " HEAVY_MD_DIRS if a check, a build or an image reads anything there, or add it to"
            " LIGHT_MD_AREAS if it is documentation -- and say which and why.",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv: list[str]) -> int:
    # The inventory guard is a different contract from the decision: it exits non-zero on a
    # fault. Handled before the catch-all below, which turns every error into `docs_only=false`
    # and exit 0.
    if argv[1:2] == ["--inventory"]:
        return inventory()
    docs_only = False
    try:
        if len(argv) != 3:
            print("usage: ci_docs_only.py <base> <head>", file=sys.stderr)
            print("heavy  <bad arguments: cannot tell, so run>")
        else:
            paths = changed_paths(argv[1], argv[2])
            if paths is None:
                print(f"heavy  <no usable range {argv[1]!r}...{argv[2]!r}: cannot tell, so run>")
            else:
                docs_only, lines = decide(paths)
                print("\n".join(lines))
    except Exception as exc:  # any doubt runs everything
        print(f"heavy  <error: {exc!r}: cannot tell, so run>")
        docs_only = False
    line = f"docs_only={'true' if docs_only else 'false'}"
    print(line)
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a") as f:
            f.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
