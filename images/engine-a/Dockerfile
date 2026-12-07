# Engine A's box image: the engine harness, engine A's adapter and the coding CLI it runs.
#
# One run of one agent lives in a container from this image: the harness reads /run/oaf, engine A
# starts the CLI in the run's workspace with the step gate as its base URL and a per-box token only
# that gate accepts as its API key (the gate alone holds the broker token), and the container exits. Everything the minimal image's header says holds here too:
# no key in a layer, a file or a log (the private Python packages come through BuildKit's SSH
# mounts); UID 10001 on a read-only root; every base pinned by digest; ``--self-test`` prints ``ok``.
#
# What is different, and why:
#
#  1. **The coding CLI is installed at build time from the vendor's public package at a pinned
#     version** (phase 3 Gaps 20, decision D4, option A). The version is the one ADR 0019's spike
#     measured working through the broker; it is the same constant the adapter names
#     (``oaf_engines.engine_a.cli.CLI_VERSION``), and the build fails if the installed CLI reports
#     another.
#  2. **The licence review is pending.** The CLI's terms for redistribution have not been reviewed
#     (decision D4; the review is on the go-public checklist). Until it is, this image is pushed
#     **only to the organisation's private GHCR**, never to a public registry, and the images
#     workflow fails if the pushed image can be pulled without a credential. The label below says
#     so on the image itself.
#  3. **No login state.** The image carries no CLI login, settings or keychain: nothing under any
#     home directory, which ``--self-test`` checks. Each run's CLI gets a new, empty HOME, and runs
#     with ``--bare``, so it authenticates only with its API-key setting: the gate's per-box token.
#
# Built and pushed by digest by .github/workflows/images.yml; the digest is written into the
# descriptor file entry for ``engine_a.claude_code``.

# The vendor's package, installed with npm in a stage of its own: node and npm stay behind, and the
# runtime gets the one native binary the package installs for this platform.
FROM node:22-bookworm-slim@sha256:e9f565d32859f0cbfb52125eafe8be39390f24dac302dc3cdf566e8ba3ab21ee AS cli

ARG CLI_PACKAGE=@anthropic-ai/claude-code
ARG CLI_VERSION=2.1.312

RUN npm install --global --no-audit --no-fund "${CLI_PACKAGE}@${CLI_VERSION}" \
 && npm cache clean --force \
 && cp "$(npm root --global)/${CLI_PACKAGE}/bin/claude.exe" /opt/coding-cli \
 && chmod 0755 /opt/coding-cli \
 && test "$(/opt/coding-cli --version | cut -d' ' -f1)" = "${CLI_VERSION}"


FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b AS build

COPY --from=ghcr.io/astral-sh/uv:0.13.6@sha256:af22a52f5eafef3d78e551599d405c02df61919d18028f0cea8eda93bc9986d0 /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=0 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/oaf/venv \
    UV_NO_CACHE=1

WORKDIR /src

RUN apt-get update \
 && apt-get install -y --no-install-recommends git openssh-client \
 && rm -rf /var/lib/apt/lists/*

# github's host key only; the deploy keys arrive through the SSH mounts (see images/minimal).
COPY .github/github_known_hosts /root/.ssh/known_hosts
RUN chmod 0700 /root/.ssh \
 && printf 'Host github.com oaf-box.github.com\n  StrictHostKeyChecking yes\n' >> /root/.ssh/config \
 && printf '%s\n' 'Host oaf-box.github.com' '  HostName github.com' '  HostKeyAlias github.com' \
      '  User git' '  IdentityAgent /run/oaf-box.sock' >> /root/.ssh/config

RUN printf '%s\n' \
      'if [ -S /run/oaf-box.sock ]; then' \
      '  export GIT_CONFIG_COUNT=1' \
      '  export GIT_CONFIG_KEY_0=url.ssh://git@oaf-box.github.com/OpenAgenticFramework/oaf-box.git.insteadOf' \
      '  export GIT_CONFIG_VALUE_0=ssh://git@github.com/OpenAgenticFramework/oaf-box.git' \
      'fi' > /root/oaf-box-alias.sh

COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=ssh --mount=type=ssh,id=box,target=/run/oaf-box.sock \
    . /root/oaf-box-alias.sh && uv sync --frozen --no-dev --no-install-project --no-editable

COPY src ./src
RUN --mount=type=ssh --mount=type=ssh,id=box,target=/run/oaf-box.sock \
    . /root/oaf-box-alias.sh && uv sync --frozen --no-dev --no-editable


FROM python:3.12-slim@sha256:5e2bdb1b0d542d5039cffb8181c65930093949194a65c365dfb1b0fe13a4fa5b AS runtime

ARG CLI_PACKAGE=@anthropic-ai/claude-code
ARG CLI_VERSION=2.1.312

LABEL org.opencontainers.image.title="oaf-engines engine A" \
      org.opencontainers.image.description="The OpenAgenticFramework engine A: a coding-agent CLI pointed at the credential broker, one agent run per container" \
      org.opencontainers.image.source="https://github.com/OpenAgenticFramework/oaf-engines" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.openagenticframework.coding-cli="${CLI_PACKAGE}@${CLI_VERSION}" \
      org.openagenticframework.licence-review="pending: the coding CLI's redistribution terms are not reviewed (decision D4, go-public checklist); private registry only, never publish this image publicly"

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

COPY --from=cli --chown=root:root /opt/coding-cli /usr/local/bin/claude
COPY --from=build --chown=root:root /opt/oaf/venv /opt/oaf/venv

# The image itself must carry no login: no home directory holds CLI state (``--self-test``).
RUN test ! -e /root/.claude && test ! -e /root/.claude.json

USER 10001:10001
WORKDIR /opt/oaf

ENTRYPOINT ["oaf-engine"]
