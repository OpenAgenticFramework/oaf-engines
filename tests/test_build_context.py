# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

""".dockerignore and the Dockerfiles agree about what the build context holds.

The repository root is the build context for two images, and ``.dockerignore`` is the only thing
that keeps the rest of the checkout out of it. The two lists have to stay disjoint: a ``COPY``
whose source is excluded fails the build with "file not found", and the failure arrives as a
broken image build rather than as anything a reader of either file would notice.

This file checks the pairing, not the exclusion. Whether excluding a directory *works* is
Docker's business; whether we have excluded something we then ask for is ours.

``images/coding-tool/Dockerfile`` is deliberately absent: ``scripts/coding_tool_live.sh`` builds it
from a temporary directory holding one generated ``coding-tool.yaml``, so the root
``.dockerignore`` never applies to it. Adding it here would assert a relationship that does not
exist.
"""

from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: The Dockerfiles whose build context is the repository root. Both are built as
#: ``docker build -f images/<name>/Dockerfile .`` -- the trailing dot is what puts them here.
ROOT_CONTEXT_DOCKERFILES = ("images/minimal/Dockerfile", "images/engine-a/Dockerfile")

#: Directories whose cost is the reason this file exists: version control and build caches, none
#: of which any image copies. Losing a line from .dockerignore is silent -- the build still works,
#: it is only slower and (on the classic builder) sends more -- so the line is asserted here.
MUST_BE_EXCLUDED = (".git", ".venv", "**/__pycache__")


def _patterns() -> list[str]:
    text = (ROOT / ".dockerignore").read_text("utf-8")
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _copy_sources(dockerfile: str) -> list[str]:
    """Every path a ``COPY`` reads from the build context, in one Dockerfile.

    ``COPY --from=<stage>`` reads from an earlier stage rather than the context and is skipped.
    Of the remaining tokens the last is the destination; the rest are context paths.
    """
    sources: list[str] = []
    for line in (ROOT / dockerfile).read_text("utf-8").splitlines():
        stripped = line.strip()
        if not stripped.startswith("COPY "):
            continue
        tokens = [t for t in stripped.split()[1:] if not t.startswith("--")]
        if "--from=" in stripped:
            continue
        sources.extend(tokens[:-1])
    return sources


def _is_excluded(path: str, patterns: list[str]) -> str | None:
    """The pattern that excludes ``path``, or None.

    A path is excluded when it, or any directory above it, matches a pattern -- excluding
    ``tests`` excludes ``tests/coding/gatekit.py`` with it. ``**/`` is matched on the basename,
    which is the only form this repository's file uses.
    """
    parts = Path(path).parts
    prefixes = ["/".join(parts[: i + 1]) for i in range(len(parts))]
    for pattern in patterns:
        bare = pattern.removeprefix("**/")
        for prefix in prefixes:
            if fnmatch(prefix, pattern) or fnmatch(Path(prefix).name, bare):
                return pattern
    return None


def test_no_dockerfile_copies_a_path_the_context_excludes() -> None:
    """The one mistake that breaks a build: asking for something we threw away."""
    patterns = _patterns()
    for dockerfile in ROOT_CONTEXT_DOCKERFILES:
        for source in _copy_sources(dockerfile):
            excluded_by = _is_excluded(source, patterns)
            assert excluded_by is None, (
                f"{dockerfile} copies {source!r}, which .dockerignore excludes via "
                f"{excluded_by!r}: the build would fail with 'file not found'"
            )


def test_the_expensive_directories_stay_excluded() -> None:
    patterns = _patterns()
    for entry in MUST_BE_EXCLUDED:
        assert entry in patterns, f".dockerignore no longer excludes {entry!r}"


def test_the_checker_can_tell_an_excluded_path_from_a_copied_one() -> None:
    """A control: the matcher above answers both ways, so a green result means something.

    Without this, ``_is_excluded`` returning None for everything -- a broken matcher -- reads
    exactly like a correctly disjoint pair of lists.
    """
    patterns = _patterns()
    assert _is_excluded("src", patterns) is None
    assert _is_excluded("pyproject.toml", patterns) is None
    assert _is_excluded("images/engine-a/licenses", patterns) is None
    assert _is_excluded("tests", patterns) == "tests"
    assert _is_excluded("tests/coding/gatekit.py", patterns) == "tests"
    assert _is_excluded("src/oaf_engines/__pycache__", patterns) == "**/__pycache__"
