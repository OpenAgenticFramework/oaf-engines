# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Every image a workflow here pushes names the commit it was built from.

glue's ``scripts/propose_release.py`` writes release.yaml's ``commit`` from the image's
``org.opencontainers.image.revision`` label and refuses an image without one, so an unlabelled
digest can never be pinned (OpenAgenticFramework#830). oaf-api and oaf-ui set the same labels
through ``docker/metadata-action``: revision is the commit, source the repository URL, version the
ref name.

Read structurally: each job of the workflow, each ``docker build`` command in it with its
continuation lines joined, and the order of the label check and the push inside the job. The
property is over every job that runs ``docker push``, not over a list of job names, so a job added
later that pushes without the labels fails here.
"""

import re
from pathlib import Path

import pytest

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
LABELS = (
    '--label "org.opencontainers.image.revision=$GITHUB_SHA"',
    '--label "org.opencontainers.image.source=$GITHUB_SERVER_URL/$GITHUB_REPOSITORY"',
    '--label "org.opencontainers.image.version=$GITHUB_REF_NAME"',
)
CHECK = re.compile(
    r"rev=\$\(docker image inspect --format "
    r"""'\{\{ index \.Config\.Labels "org\.opencontainers\.image\.revision" \}\}' """
    r'"(?P<ref>[^"]+)"\)\n'
    r'\s*test "\$rev" = "\$GITHUB_SHA" \|\|'
)


def jobs(text: str) -> dict[str, str]:
    """Job name -> its text, from the top-level ``jobs:`` mapping. Fails on a file without one."""
    body = re.split(r"(?m)^jobs:\n", text)
    assert len(body) == 2, "no top-level jobs: mapping"
    parts = re.split(r"(?m)^  ([a-z][a-z0-9_-]*):\n", body[1])
    return dict(zip(parts[1::2], parts[2::2], strict=True))


def commands(job: str, verb: str) -> list[str]:
    """Each shell command in ``job`` starting with ``verb``, continuation lines joined. Comment
    lines are dropped first, so prose that mentions a command is not one."""
    lines = [line for line in job.splitlines() if not line.lstrip().startswith("#")]
    joined = re.sub(r"\\\n\s*", " ", "\n".join(lines))
    return [
        line.strip()
        for line in joined.splitlines()
        if verb in line and not line.strip().startswith("#")
    ]


def pushing_jobs(workflow: str) -> dict[str, str]:
    found = {
        n: j
        for n, j in jobs((WORKFLOWS / workflow).read_text("utf-8")).items()
        if commands(j, "docker push ")
    }
    assert found, f"{workflow}: no job pushes an image, so this test checks nothing"
    return found


@pytest.mark.parametrize("workflow", ["images.yml"])
def test_every_pushed_image_is_built_with_the_provenance_labels(workflow: str) -> None:
    for name, job in pushing_jobs(workflow).items():
        builds = commands(job, "docker build ")
        assert builds, f"{workflow} {name}: pushes but builds nothing"
        for build in builds:
            for label in LABELS:
                assert label in build, f"{workflow} {name}: {label} missing"


@pytest.mark.parametrize("workflow", ["images.yml"])
def test_every_push_comes_after_its_revision_check(workflow: str) -> None:
    for name, job in pushing_jobs(workflow).items():
        checks = list(CHECK.finditer(job))
        assert checks, f"{workflow} {name}: pushes without asking the image its revision label"
        for push in re.finditer(r'(?m)^\s*docker push "(?P<ref>[^"]+)"', job):
            before = [
                c
                for c in checks
                if c.start() < push.start() and c.group("ref") == push.group("ref")
            ]
            assert before, (
                f"{workflow} {name}: {push.group('ref')} is pushed before its revision is checked"
            )
