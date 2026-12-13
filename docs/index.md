---
title: Home
nav_order: 1
---

# oaf-engines

`oaf-engines` holds the **agent engines** of [OpenAgenticFramework](https://openagenticframework.github.io/OpenAgenticFramework/): the code that turns an agent definition into work inside a run's sandbox (the "box"). It is module **M7**'s plug-ins and their box images. An engine does not serve any endpoint and owns no table; it runs inside a box, reads its instructions, calls a language model through the platform's credential broker, uses tools, and reports everything it does as run events.

## What it will contain

- **Engine harness** (phase 3). The box side of the engine interface: sends events to the orchestrator, reads queued inputs, loads the run specification, and picks the engine named by the descriptor.
- **The minimal engine** (phase 3). The platform's own agent loop over any configured model provider, with memory, knowledge, child agents, model fallback and long-lived input. The meta assistant runs on it.
- **Engine A** (phase 3, extended in phase 6). An adapter that runs the first coding-agent command-line tool, pointed at the credential broker, with a platform toolset. Phase 6 adds git workspaces, platform-run verification and a safe push.
- **Engine descriptors** (phase 3). A static, versioned data file per release: id, version, image digest, optional events, whether the engine can resume, supported settings and provider protocols.
- **The opencode engine** (phase 3). The first *open* coding engine: the same CLI-agnostic
  half as Engine A with opencode on top. opencode is MIT, so its image is public and anyone
  who installs the platform can run it with their own provider key.
- **Three box images** (phase 3), `minimal`, `engine-a` and `engine-opencode`, pushed by
  digest. `minimal` and `engine-opencode` are public; `engine-a` is not (its CLI's licence
  review is pending).
- **The assistant's workflow tools** (phase 4).

## Where it sits

```mermaid
flowchart LR
  ORCH[oaf-orchestrator] -- start_box with image digest --> RUN[oaf-runner]
  RUN --> BOX
  subgraph BOX[box for one agent run]
    ENG[oaf-engines<br/>harness and engine]:::me
    LIB[oaf-box tool library]
    ENG --> LIB
  end
  ENG -- events, inputs, ledger --> ORCH
  ENG -- model calls with broker token --> RUN
  ENG -- memory, knowledge, files --> API[oaf-api]
  ENG -.-> K[oaf-kernel interface and adapters]
  classDef me fill:#fde9a8,stroke:#b8860b,stroke-width:3px,color:#000
```

## Status

This repository implements the engine harness, the minimal engine and Engine A. The platform
release manifest pins both engine images by digest.

## Where to go next

- [How it works](how-it-works.md): the planned harness, the minimal engine's loop, engine A and the rules every engine keeps.
- [In the platform](platform.md): the modules it implements, who it talks to and its phases.
- [Development](development.md): what is in the repository today and how it will be built.
- [SPEC](SPEC.md): the full specification.
- [Platform home](https://openagenticframework.github.io/OpenAgenticFramework/), [how the platform works](https://openagenticframework.github.io/OpenAgenticFramework/how-it-works.html) and [all components](https://openagenticframework.github.io/OpenAgenticFramework/components.html).
