# oaf-engines

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Agent engines for [OpenAgenticFramework](https://openagenticframework.github.io/OpenAgenticFramework/): the minimal engine, coding-agent adapters, their engine descriptors and box images. It is the plug-in side of module M7. Engines run inside a run's box, call models through the credential broker, and report everything as run events.

## Where it fits

```mermaid
flowchart LR
  ORCH[oaf-orchestrator] --> RUN[oaf-runner]
  RUN --> ENG[oaf-engines in a box]
  ENG --> ORCH
  ENG --> RUN
  ENG --> API[oaf-api]
```

## Status

This repository implements the engine harness, the minimal engine, Engine A and the opencode
engine. The platform release manifest pins every engine image by digest.

**Testing the platform?** You do not build this repository. Install the whole platform from a
release with the [install guide](https://openagenticframework.github.io/OpenAgenticFramework/operations/install.html), and report problems on the
[main repository](https://github.com/OpenAgenticFramework/OpenAgenticFramework/issues) if you are not sure which component is at fault.

## Quick start

```sh
uv sync                      # fetches oaf-kernel over https: no key needed
uv run pytest -q             # unit and M07 conformance tests
```

A box image, and the check it runs on itself:

```sh
DOCKER_BUILDKIT=1 docker build -f images/minimal/Dockerfile -t oaf-engines-minimal .
docker run --rm --read-only oaf-engines-minimal --self-test   # prints: ok
DOCKER_BUILDKIT=1 docker build -f images/engine-a/Dockerfile -t oaf-engines-opencode .
docker run --rm --read-only oaf-engines-opencode --self-test  # also checks opencode is there and that no login state is in the image
```

`oaf-engines-minimal` and `oaf-engines-opencode` are both **public**: they can be pulled with no
credential. Engine A's image ships `/opt/oaf/THIRD_PARTY_NOTICES.md` for the MIT and LGPL-2
components in it.

Other coding tools that speak ACP (the Agent Client Protocol) run through one more engine,
`oaf_engines.acp`, described by a settings file per tool in `src/oaf_engines/acp/tools`. Their
images (`images/coding-tool`) are built on the server that runs them, on top of the engine-a image,
and we never publish an image that contains one. `scripts/coding_tool_live.sh <tool>` builds one
locally and checks it.

An engine does not run on its own: it runs in a box the orchestrator starts. Run the whole platform with `docker compose up` from the [glue repository](https://github.com/OpenAgenticFramework/OpenAgenticFramework); see [Getting started](https://openagenticframework.github.io/OpenAgenticFramework/getting-started.html).

## Documentation

- This component: <https://openagenticframework.github.io/oaf-engines/>
- The platform: <https://openagenticframework.github.io/OpenAgenticFramework/>
- In this repository: [`docs/SPEC.md`](docs/SPEC.md)

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Contributors sign the CLA described there.

## Security

See [SECURITY.md](SECURITY.md) for how to report a vulnerability.

## License

Apache License 2.0. Copyright (c) 2026 AInvirion LLC.
