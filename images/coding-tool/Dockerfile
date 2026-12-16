# syntax=docker/dockerfile:1
# An ACP coding tool on top of a released engine-a image, built on the server that runs it.
#
# This image is never published: it carries a vendor's tool. The build context is a directory
# holding only the tool's settings file, coding-tool.yaml (`oaf-engine --print-coding-tool <name>`
# prints a known one). Build args:
#
#   BASE_IMAGE             the engine-a image, by digest
#   TOOL_PACKAGE           the npm package, e.g. @qwen-code/qwen-code
#   TOOL_VERSION           its pinned version; the build fails unless the tool says it is this one
#   TOOL_PLATFORM_PACKAGE  an extra package as name@version, or empty
ARG BASE_IMAGE

# The same node image engine-a's own CLI stage is pinned to.
FROM node:22-bookworm-slim@sha256:e9f565d32859f0cbfb52125eafe8be39390f24dac302dc3cdf566e8ba3ab21ee AS tool
ARG TOOL_PACKAGE
ARG TOOL_VERSION
ARG TOOL_PLATFORM_PACKAGE=
RUN test -n "${TOOL_PACKAGE}" && test -n "${TOOL_VERSION}" \
 && npm install --global --prefix /opt/coding-tool --no-audit --no-fund --ignore-scripts \
      "${TOOL_PACKAGE}@${TOOL_VERSION}" ${TOOL_PLATFORM_PACKAGE} \
 && npm cache clean --force

FROM ${BASE_IMAGE}
ARG TOOL_PACKAGE
ARG TOOL_VERSION
LABEL org.openagenticframework.coding-tool="${TOOL_PACKAGE}@${TOOL_VERSION}" \
      org.openagenticframework.publish="never"
USER root
COPY --from=tool --chown=root:root /usr/local/bin/node /usr/local/bin/node
COPY --from=tool --chown=root:root /opt/coding-tool /opt/coding-tool
COPY --chown=root:root coding-tool.yaml /opt/oaf/coding-tool.yaml
ENV OAF_CODING_TOOL=/opt/oaf/coding-tool.yaml \
    PATH="/opt/coding-tool/bin:$PATH"
# The image checks itself as a box would: the settings file loads, the tool is on PATH and is the
# pinned version, and no login of it is in the image's HOME or root's. As root, so every home can
# be looked in.
RUN oaf-engine --self-test
USER 10001:10001
WORKDIR /opt/oaf
ENTRYPOINT ["oaf-engine"]
