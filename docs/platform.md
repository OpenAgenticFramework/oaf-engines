---
title: In the platform
nav_order: 3
---

# In the platform

> Everything here is **planned**. No code exists yet; the connections below are the design.

## Modules it implements

| Module | Contract | What this repository does for it |
|---|---|---|
| M7 Engines | [M07](https://openagenticframework.github.io/OpenAgenticFramework/architecture/contracts/M07-engines.html) | The engine plug-ins (harness, minimal engine, engine A), their descriptors and images. The interface, descriptor schema, fake and conformance suite are in oaf-kernel. |
| M15 Meta assistant (part) | [M15](https://openagenticframework.github.io/OpenAgenticFramework/architecture/contracts/M15-meta-assistant.html) | The assistant runs on the minimal engine; in phase 4 this repository may hold its workflow tools. |

## Who uses it, and through what

| User | Through | For |
|---|---|---|
| [oaf-orchestrator](https://openagenticframework.github.io/oaf-orchestrator/) | descriptor lookup (via the kernel) and the image digest | Choosing the engine image, knowing which events it supplies and whether it can resume |
| [oaf-runner](https://openagenticframework.github.io/oaf-runner/) | container image | Starts the box that runs the engine |
| Any module that lists engines or validates settings, such as [oaf-api](https://openagenticframework.github.io/oaf-api/) | kernel functions over the descriptor file | Listing engines and validating agent settings |

## What the engine calls from inside the box

| Target | Through | For |
|---|---|---|
| [oaf-orchestrator](https://openagenticframework.github.io/oaf-orchestrator/) (M9) | HTTP via the API relay, run token and fencing | Append events, read inputs, begin and complete operations, pending actions for engine A, child runs |
| [oaf-runner](https://openagenticframework.github.io/oaf-runner/) broker (M10) | HTTP, provider route and broker token | Every model call, and in phase 6 the git routes |
| [oaf-api](https://openagenticframework.github.io/oaf-api/) | HTTP, run token | Memory and knowledge (M6), assistant turns (M15), files (M18), minted tokens (M3) |
| [oaf-box](https://openagenticframework.github.io/oaf-box/) | library import | The box agent, tool runner, ledger client and built-in tools |
| [oaf-kernel](https://openagenticframework.github.io/oaf-kernel/) | library import | Engine interface, provider adapters, fakes |

## Place in the roadmap

| Phase | What this repository delivers | State |
|---|---|---|
| 1, 2 | Nothing | n/a |
| 3 Agents | Harness, minimal engine, memory and knowledge, engine A, its measurements | Planned |
| 4 Workflows | The assistant's workflow tools | Planned |
| 5 Outside doors | Nothing new; the existing images run unchanged | n/a |
| 6 Software factory | Engine A git workspace, verification, output file and push | Planned |

See the [platform walk-through](https://openagenticframework.github.io/OpenAgenticFramework/how-it-works.html) and the [component list](https://openagenticframework.github.io/OpenAgenticFramework/components.html).
