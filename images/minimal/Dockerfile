# The minimal engine's box image.
#
# One run of one agent lives in a container from this image: the harness reads /run/oaf, the engine
# takes its turn through the broker, and the container exits. It carries the engine and nothing
# else — no shell tooling it does not need, no build toolchain, and above all no credential.
#
# Three rules this file keeps, each from the repository's own list:
#
#  1. **No key in a layer, a file or a log** (repo rule "Never"). ``oaf-kernel`` and ``oaf-box`` are
#     public and fetched over https, so the build needs no key at all.
#  2. **The box runs unprivileged on a read-only root** (S4's hardening): UID 10001, no writable
#     path in the image, and no bytecode written at run time. The runner mounts the only writable
#     paths it needs as tmpfs (``/run/oaf``).
#  3. **The image can check itself** (S7): ``docker run --rm --read-only <image> --self-test``
#     prints ``ok`` — the package imports, the descriptor validates, and the engine's declared
#     contract matches the one the release ships.
#
# Every base is pinned **by digest**, not by tag. ``python:3.12-slim`` and uv's own tag both move,
# the builds run on a shared self-hosted runner with a warm cache and no ``--pull``, and the digest
# this build produces is written into the engine descriptor that M09 starts boxes from — so "which
# image is this descriptor about" has to be answerable from the source alone. Both digests are the
# multi-platform index, so they resolve on any architecture a runner has. Bump them deliberately,
# the way the pinned Actions in the workflows are bumped.
#
# Built and pushed by digest by .github/workflows/images.yml; the digest is written into the
# descriptor file, which is what M09 starts a box from (``get_engine``).
#
# **Two images from one file** (oaf-engines#31). The ``ingestion`` target is the knowledge
# ingestion box (``OAF_INGESTION_IMAGE`` in oaf-orchestrator): the same install, with oaf-box's
# ``knowledge_ingestion`` system task as its entry point. The minimal engine stays the **last**
# stage, so a build that names no target is still the minimal image.

# Both bases by digest: see the note under rule 3 below.
FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b AS build

# uv from its own image rather than a curl-to-shell install.
COPY --from=ghcr.io/astral-sh/uv:0.13.6@sha256:af22a52f5eafef3d78e551599d405c02df61919d18028f0cea8eda93bc9986d0 /uv /usr/local/bin/uv

# Bytecode is compiled here, at build time. The root is read-only at run time, so a box can never
# cache it, and without it every box start compiled the whole import tree from source: about 4 s
# of CPU per start on a fast host, measured, and more on a busy one.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/oaf/venv \
    UV_NO_CACHE=1

WORKDIR /src

RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*

# The lock first, so a change to the engine's own code does not re-resolve every dependency.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --no-editable

COPY src ./src
# ``--no-editable``: the default install points at /src, which this stage leaves behind. A box
# started from the image would then fail on ``import oaf_engines`` — which is what ``--self-test``
# caught when this line did not say it.
RUN uv sync --frozen --no-dev --no-editable


FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b AS runtime

LABEL org.opencontainers.image.title="oaf-engines minimal" \
      org.opencontainers.image.description="The OpenAgenticFramework minimal engine, one agent run per container" \
      org.opencontainers.image.source="https://github.com/OpenAgenticFramework/oaf-engines" \
      org.opencontainers.image.licenses="Apache-2.0"

# No bytecode written and no buffering: the root is read-only at run time (the build stage compiled
# it), and a box's output is read live.
# HOME is the workspace's (S10-3): the only writable place git may keep anything, and it exists
# only in a run that has a workspace.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/w/home \
    PATH="/opt/oaf/venv/bin:$PATH"

# git, for the run's checkout and the git.open_pull_request tool (S17). No ssh client and no
# credential helper: the box reaches the forge only through the broker's HTTP route.
RUN apt-get update \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/*

# A fixed UID and GID, so the runner can own /run/oaf's files to the box user by number (S4).
RUN groupadd --gid 10001 oaf \
 && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin oaf

COPY --from=build --chown=root:root /opt/oaf/venv /opt/oaf/venv

USER 10001:10001
WORKDIR /opt/oaf


# The knowledge ingestion box (oaf-box#5, oaf-engines#31): ``kind = "system"``, no engine spec;
# the task reads its input with ``getRun`` on its own run. Its parsers (pypdf; Word, spreadsheets,
# CSV and HTML from the standard library) and the embedding adapter's SDK must import here, or a
# set would fail only once a run reached it.
FROM runtime AS ingestion

LABEL org.opencontainers.image.title="oaf-engines ingestion" \
      org.opencontainers.image.description="OpenAgenticFramework knowledge ingestion, one system run per container"

RUN python -c "import oaf_box.ingestion.task, pypdf, openai"

ENTRYPOINT ["python", "-m", "oaf_box.ingestion.task"]


# The minimal engine: last, so it is the image a build with no ``--target`` produces.
FROM runtime AS minimal

ENTRYPOINT ["oaf-engine"]
