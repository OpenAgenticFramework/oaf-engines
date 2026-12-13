# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Each coding engine's image and its engine agree about the CLI it ships.

Two files state the same facts — the package and version installed, the command the engine runs,
which image this is, where the CLI's cache lives — and a box only works when they match. The image
checks the *installed* CLI's version at build time, which is the check that matters; this file is
the one that catches the two **constants** drifting apart, which that build check cannot see: bump
the Dockerfile's pin alone and the build is green against a CLI the engine does not expect.
"""

import re
from pathlib import Path

import pytest

from oaf_engines.engine_a import cli as engine_a_cli
from oaf_engines.harness.main import ENGINE_A_IMAGE, IMAGE_ENV, OPENCODE_IMAGE
from oaf_engines.opencode import cli as opencode_cli

IMAGES = Path(__file__).resolve().parents[1] / "images"

CODING = [
    pytest.param("engine-a", ENGINE_A_IMAGE, engine_a_cli, id="engine-a"),
    pytest.param("engine-opencode", OPENCODE_IMAGE, opencode_cli, id="engine-opencode"),
]


def _dockerfile(directory: str) -> str:
    return (IMAGES / directory / "Dockerfile").read_text("utf-8")


def _args(text: str) -> dict[str, str]:
    """Every ``ARG name=value`` in the file, last one winning (they are repeated per stage)."""
    return dict(re.findall(r"(?m)^ARG\s+([A-Z_]+)=(\S+)\s*$", text))


def _env(text: str) -> dict[str, str]:
    return dict(re.findall(r"(?m)^\s*([A-Z_]+)=(\S+)", text))


@pytest.mark.parametrize(("directory", "image_name", "module"), CODING)
def test_the_image_installs_the_version_and_package_the_engine_names(
    directory: str, image_name: str, module: object
) -> None:
    args = _args(_dockerfile(directory))
    assert args["CLI_PACKAGE"] == module.CLI_PACKAGE  # type: ignore[attr-defined]
    assert args["CLI_VERSION"] == module.CLI_VERSION  # type: ignore[attr-defined]


@pytest.mark.parametrize(("directory", "image_name", "module"), CODING)
def test_the_build_fails_when_the_installed_cli_reports_another_version(
    directory: str, image_name: str, module: object
) -> None:
    """The pin is only a pin if the build checks it: a stage that installs the package and never
    asks the binary what it is would ship whatever the registry served."""
    text = _dockerfile(directory)
    joined = re.sub(r"\\\n\s*", " ", text)
    checks = [
        line
        for line in joined.splitlines()
        if "--version" in line
        and '= "${CLI_VERSION}"' in line
        and not line.lstrip().startswith("#")
    ]
    assert checks, f"{directory}: nothing compares the installed CLI's version with the pin"


@pytest.mark.parametrize(("directory", "image_name", "module"), CODING)
def test_the_image_says_which_image_it_is_so_the_self_test_checks_its_cli(
    directory: str, image_name: str, module: object
) -> None:
    """``--self-test`` checks the CLI and the absence of login state only for the image it is
    running in, which the image names in its own environment."""
    env = _env(_dockerfile(directory))
    assert env[IMAGE_ENV] == image_name


@pytest.mark.parametrize(("directory", "image_name", "module"), CODING)
def test_the_command_the_engine_runs_is_on_the_images_path(
    directory: str, image_name: str, module: object
) -> None:
    command = module.CLI_COMMAND  # type: ignore[attr-defined]
    assert f"/usr/local/bin/{command}\n" in _dockerfile(directory)


def test_the_opencode_image_prepares_the_cache_directory_the_engine_points_at() -> None:
    """On a read-only root the CLI cannot make the directories it makes at startup, so the image
    makes them. The engine uses that directory only when it is there (``cache_dir``), which is why
    the path is one constant in two files."""
    text = _dockerfile("engine-opencode")
    assert f"mkdir -p {opencode_cli.IMAGE_CACHE_DIR}/opencode/bin" in text


def test_the_opencode_image_ships_the_third_party_notice_and_names_its_licences() -> None:
    """The LGPL-2 notice is not a line in a commit message: it is a file in the image, at a path
    the image's own label names, and the licence label says what is in it."""
    notice = IMAGES / "engine-opencode" / "THIRD_PARTY_NOTICES.md"
    text = _dockerfile("engine-opencode")
    assert f"COPY --chown=root:root images/engine-opencode/{notice.name}" in text
    assert 'org.openagenticframework.third-party-notices="/opt/oaf/THIRD_PARTY_NOTICES.md"' in text
    [licences] = re.findall(r'org\.opencontainers\.image\.licenses="([^"]+)"', text)
    assert "MIT" in licences and "LGPL-2" in licences and "Apache-2.0" in licences

    body = notice.read_text("utf-8")
    # Every claim in it is checkable: the version it was checked against, upstream's licence text,
    # upstream's source, and the source of the component that is only LGPL-2.
    assert opencode_cli.CLI_VERSION in body
    assert "https://raw.githubusercontent.com/anomalyco/opencode/v1.19.6/LICENSE" in body
    assert "https://github.com/anomalyco/opencode" in body
    assert "https://github.com/oven-sh/bun/blob/main/LICENSE.md" in body
    assert "https://github.com/oven-sh/WebKit" in body
    assert "MIT" in body and "LGPL-2" in body


def test_only_the_opencode_image_of_the_two_coding_images_is_published() -> None:
    """opencode is MIT, so its image is public; the first CLI's licence review is still pending
    (decision D4), so that one says on itself that it must never be published."""
    opencode = _dockerfile("engine-opencode")
    engine_a = _dockerfile("engine-a")
    assert "PUBLIC" in opencode and "no credential" in opencode
    assert "org.openagenticframework.licence-review" in engine_a
    assert "org.openagenticframework.licence-review" not in opencode
