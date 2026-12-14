# Engine A's box image: the engine harness, engine A's adapter and the coding CLI it runs, opencode.
#
# One run of one agent lives in a container from this image: the harness reads /run/oaf, engine A
# starts opencode in the run's workspace with the step gate as its provider base URL and a per-box
# token only that gate accepts as its API key (the gate alone holds the broker token), and the
# container exits. Everything the minimal image's header says holds here too: no key in a layer, a
# file or a log (the private Python packages come through BuildKit's SSH mounts); UID 10001 on a
# read-only root; every base pinned by digest; ``--self-test`` prints ``ok``.
#
# **This image shipped the vendor CLI until 14 Dec 2026** (oaf-engines#21, and oaf-engines#49, which
# removed it). It ships opencode instead, and there is one coding image rather than one per CLI:
# anything else an operator wants is installed afterwards by one generic command (oaf-engines#41).
# The engine id the descriptor names changed with it, from ``engine_a.claude_code`` to
# ``engine_a.opencode``.
#
# What is different from the minimal image, and why:
#
#  1. **This image is PUBLIC**, which the vendor CLI's unreviewed redistribution terms did not
#     allow. opencode is MIT-licensed (its LICENSE, recorded with its URL in
#     THIRD_PARTY_NOTICES.md beside this file), so its image may be published and anyone who
#     installs the platform can pull it with no credential and use it with their own provider key.
#     The images workflow checks the package is public before it pushes and that an anonymous pull
#     of the pushed digest succeeds afterwards.
#  2. **The LGPL-2 notice.** opencode's binary is compiled with Bun, which statically links
#     JavaScriptCore and WebKit under the LGPL-2. THIRD_PARTY_NOTICES.md says so, points at the
#     upstream source of that component and says how a recipient relinks it; this image ships that
#     file at /opt/oaf/THIRD_PARTY_NOTICES.md and names both licences in its label.
#  3. **The CLI is installed at build time from upstream's public npm package at a pinned
#     version**, the same constant the adapter names (``oaf_engines.engine_a.cli.CLI_VERSION``),
#     and **the build fails if the installed CLI reports another version**. The platform package
#     is named explicitly rather than left to the wrapper's postinstall script, which picks a
#     build from the *builder's* CPU: an image is pulled by hosts we do not choose, so it carries
#     the baseline x86-64 build, which needs no AVX2.
#  4. **No login state.** The image carries no opencode login, settings or keychain: nothing under
#     any home directory, which ``--self-test`` checks (``engine_a.cli.login_state``). Each run's
#     CLI gets a new, empty HOME with every XDG directory inside it, and its whole configuration
#     comes from OPENCODE_CONFIG_CONTENT, so no file in the image or the workspace can name
#     another key, another address or another tool server.
#  5. **A prepared cache directory.** opencode makes its XDG directories at startup; the one it
#     may read from a read-only root is this image's, so the directories it would create there
#     exist already and a box does not fail its first second on a mkdir.
#
# Built and pushed by digest by .github/workflows/images.yml; the digest is written into the
# descriptor file entry for ``engine_a.opencode``.

# Upstream's package, in a stage of its own: node and npm stay behind and the runtime gets the one
# native binary. ``--ignore-scripts`` keeps the wrapper's postinstall from choosing a build from
# this builder's CPU; the platform package below is the choice this image makes instead.
FROM node:22-bookworm-slim@sha256:e9f565d32859f0cbfb52125eafe8be39390f24dac302dc3cdf566e8ba3ab21ee AS cli

ARG CLI_PACKAGE=opencode-ai
ARG CLI_VERSION=1.19.6
ARG CLI_PLATFORM_PACKAGE=opencode-linux-x64-baseline

RUN npm install --global --no-audit --no-fund --ignore-scripts \
      "${CLI_PACKAGE}@${CLI_VERSION}" "${CLI_PLATFORM_PACKAGE}@${CLI_VERSION}" \
 && npm cache clean --force \
 && cp "$(npm root --global)/${CLI_PLATFORM_PACKAGE}/bin/opencode" /opt/coding-cli \
 && chmod 0755 /opt/coding-cli \
 && test "$(HOME=/tmp/probe XDG_CONFIG_HOME=/tmp/probe/config \
            XDG_DATA_HOME=/tmp/probe/data XDG_STATE_HOME=/tmp/probe/state \
            XDG_CACHE_HOME=/tmp/probe/cache OPENCODE_DISABLE_AUTOUPDATE=1 \
            OPENCODE_DISABLE_MODELS_FETCH=1 /opt/coding-cli --version)" = "${CLI_VERSION}" \
 && rm -rf /tmp/probe


FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b AS build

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

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --no-editable

COPY src ./src
RUN uv sync --frozen --no-dev --no-editable


FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b AS runtime

ARG CLI_PACKAGE=opencode-ai
ARG CLI_VERSION=1.19.6
ARG CLI_PLATFORM_PACKAGE=opencode-linux-x64-baseline

LABEL org.opencontainers.image.title="oaf-engines engine A" \
      org.opencontainers.image.description="The OpenAgenticFramework engine A: opencode pointed at the credential broker, one agent run per container" \
      org.opencontainers.image.source="https://github.com/OpenAgenticFramework/oaf-engines" \
      org.opencontainers.image.licenses="Apache-2.0 AND MIT AND LGPL-2.0-only AND LGPL-2.1-only" \
      org.openagenticframework.coding-cli="${CLI_PACKAGE}@${CLI_VERSION}" \
      org.openagenticframework.third-party-notices="/opt/oaf/THIRD_PARTY_NOTICES.md"

# HOME is the workspace's, as in the minimal image; the CLI is given a HOME of its own per run.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/w/home \
    OAF_ENGINE_IMAGE=engine-a \
    PATH="/opt/oaf/venv/bin:$PATH"

# git for the checkout the harness may make, ripgrep for the CLI's search tool, procps for the
# shell commands an agent commonly runs. No ssh client and no credential helper.
RUN apt-get update \
 && apt-get install -y --no-install-recommends git ripgrep procps \
 && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 10001 oaf \
 && useradd --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin oaf

COPY --from=cli --chown=root:root /opt/coding-cli /usr/local/bin/opencode
COPY --from=build --chown=root:root /opt/oaf/venv /opt/oaf/venv
COPY --chown=root:root images/engine-a/THIRD_PARTY_NOTICES.md /opt/oaf/THIRD_PARTY_NOTICES.md
COPY --chown=root:root images/engine-a/licenses /opt/oaf/licenses

# The cache directory the engine points the CLI at on a read-only root: the subdirectories it makes
# at startup, made here instead. Nothing in it is written at run time.
RUN mkdir -p /opt/oaf/opencode-cache/opencode/bin /opt/oaf/opencode-cache/opencode/packages \
 && chmod -R a+rX /opt/oaf/opencode-cache

# The CLI the image ships is the pinned version, and the image itself carries no login: no home
# directory holds opencode state (both also checked by ``--self-test``).
RUN test "$(HOME=/tmp/probe XDG_CONFIG_HOME=/tmp/probe/config XDG_DATA_HOME=/tmp/probe/data \
            XDG_STATE_HOME=/tmp/probe/state XDG_CACHE_HOME=/tmp/probe/cache \
            OPENCODE_DISABLE_AUTOUPDATE=1 OPENCODE_DISABLE_MODELS_FETCH=1 \
            opencode --version)" = "${CLI_VERSION}" \
 && rm -rf /tmp/probe \
 && test ! -e /root/.local/share/opencode && test ! -e /root/.config/opencode

USER 10001:10001
WORKDIR /opt/oaf

ENTRYPOINT ["oaf-engine"]
