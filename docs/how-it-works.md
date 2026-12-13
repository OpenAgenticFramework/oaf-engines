---
title: How it works
nav_order: 2
---

# How it works

> **Design, not code.** Nothing on this page is built. It describes what `oaf-engines` is specified to do, with the phase that delivers each part. Where this page and the contract differ, the [M7 contract](https://openagenticframework.github.io/OpenAgenticFramework/architecture/contracts/M07-engines.html) wins.

## What runs, and where (planned, phase 3)

There is no server here. A run's **box** is started by [oaf-runner](https://openagenticframework.github.io/oaf-runner/) on the orchestrator's request, using the image digest from this repository's engine descriptor. Inside the box, the harness starts, reads the run specification, and starts the engine the descriptor names. The engine never calls the runner and never starts boxes.

```mermaid
flowchart LR
  subgraph box[Box for one agent run]
    harness[harness<br/>EventSink, InputSource, load_spec]
    engine[minimal engine or engine A]
    lib[oaf-box tool library]
    toolset[engine A toolset<br/>local stdio tool server]
    cli[coding CLI, engine A only]
  end
  broker[oaf-runner broker]
  orch[oaf-orchestrator]
  api[oaf-api]
  llm[model provider]
  harness --> engine
  engine --> lib
  engine --> cli
  cli --> toolset
  engine -- base URL is the provider route, key is the broker token --> broker
  cli -- same --> broker
  broker --> llm
  harness -- run token and fencing --> orch
  engine -- run token --> api
  toolset -- run token --> api
```

## Packages (planned)

| Path | Responsibility | Phase |
|---|---|---|
| `src/oaf_engines/harness/` | event sink, input source, run specification loading, engine choice | 3 |
| `src/oaf_engines/minimal/` | loop, prompt, limits, tools; memory, knowledge, child agents, fallback | 3 |
| `src/oaf_engines/coding/` | the CLI-agnostic half of a coding-CLI engine: step gate and its provider protocols, platform toolset and its stdio server, the adapter, the stream items | 3 |
| `src/oaf_engines/engine_a/` | the per-CLI half: the CLI's invocation and settings, its stream mapping, and the engine's slug, version and descriptor; later git workspace, verification, JUnit reading, output file, push | 3, 6 |
| `src/oaf_engines/assistant_tools/` | the assistant's workflow tools (where they live is an open question in the spec) | 4 |
| `descriptors/engines.json` | the engine descriptors | 3 |
| `src/oaf_engines/opencode/` | the per-CLI half for opencode: its one configuration document, its arguments, its stream mapping, and the engine's slug, version and descriptor | 3 |
| `images/minimal`, `images/engine-a`, `images/engine-opencode` | the three box images | 3 |
| `measurements/` | engine A resume and event measurements | 3 |

## The minimal engine's loop

The minimal engine calls the model through the kernel's provider adapters, with the broker route as base URL and the broker token as API key. It never holds a provider key.

```mermaid
sequenceDiagram
  participant H as harness
  participant E as minimal engine
  participant P as provider via broker
  participant M as orchestrator
  participant T as tool library
  H->>E: start(spec, sink, inputs)
  E->>M: run.engine.started
  loop until answer or limit
    E->>P: stream_chat(prompt, pinned tools)
    P-->>E: text or tool calls
    E->>M: run.llm_call.completed
    alt read tool
      E->>T: execute(call)
    else write or act tool
      E->>M: beginOperation(step, item, tool pin, fencing)
      M-->>E: proceed, return_result, reconcile, await_approval or rejected
      E->>T: execute or reconcile as answered
      E->>M: completeOperation(fencing, outcome)
    end
    E->>M: run.tool_call.completed
    Note over E: a tool error goes back to the model as a tool result
  end
  E->>M: run.output.produced, run.engine.finished
```

Other behaviour in the specification: memory and knowledge search through the agent module of the API, awaited child agents as tools, a model fallback only when the frozen definition allows it and always as a separate recorded call, one repair turn for structured output, and long-lived runs that take queued inputs.

## Engine A

Engine A wraps the first coding-agent command-line tool named in the platform design. It starts the tool non-interactively, points it at the broker, gives it a platform toolset (report progress, ask a human, save an artifact, search knowledge) as a local stdio tool server, and maps its output stream to run events. In phase 6 it also prepares a git checkout, runs verification after the tool exits (the JUnit report decides green, never the model) and pushes without force, retrying with a rebase. Engine A's image stays in the private registry until the licensing decision on shipping a third-party tool is made.

## The opencode engine

`engine_a.opencode` is the same engine as Engine A with a different CLI on top: the step gate, the platform toolset, the stdio tool server and the adapter are shared (`src/oaf_engines/coding/`), and what is particular to opencode is its invocation module and its stream mapper. It reaches the model through the gate as an **OpenAI-compatible provider**, so its runs use the `openai_chat` protocol and the gate serves them on that protocol's rules; its whole configuration — the provider, the model, the tool server, the permissions, the instructions file — is one JSON document in `OPENCODE_CONFIG_CONTENT`, and a workspace that carries opencode configuration of its own (`.opencode`, `opencode.json`) is refused before the CLI starts, so no file in the image or in the run's workspace can name another address, another key or another tool server, or run a plugin. opencode is MIT-licensed, so its image is public and can be pulled with no credential; because its binary statically links an LGPL-2 component, the image ships a third-party notice that points at that component's source.

## The state every engine keeps

```mermaid
stateDiagram-v2
  [*] --> Started: run.engine.started, always first
  Started --> Working
  Working --> Working: llm calls, tool calls, progress, logs
  Working --> WaitingInBox: await_approval or ask_human, engine cannot resume
  WaitingInBox --> Working: answer arrives
  Working --> Finished: run.output.produced then run.engine.finished
  Working --> Failed: run.engine.failed with a code
  Working --> LimitReached: run.limit.reached
  Working --> Stopped: stop from the orchestrator
  Finished --> [*]
  Failed --> [*]
  LimitReached --> [*]
  Stopped --> [*]
```

A resumable engine (the minimal engine) does not wait in its box: the orchestrator stops the box and resumes in a fresh one. Engine A keeps its box while it waits, until a phase 3 measurement shows it can resume.

## Data it owns

None. Engines have no tables and serve no endpoint. The descriptor file is static data shipped with each release.

## Security boundaries it enforces

- **No secret in the box** beyond the run token and the broker token. The coding tool receives the provider route and the broker token, never a tenant key.
- **API credentials only.** Never a personal subscription login; the image carries no login state.
- **One approval gate, and it is the orchestrator's.** The engine calls `beginOperation` before every write or act tool and follows the answer. It never creates a tool approval and never retries an unknown outcome.
- **Fencing on every call**; the engine stops on a stale-fencing refusal.
- **Untrusted input** is reported the first time a run reads outside content, read tools included.
- **No silent model switch.**
- **Git (phase 6):** no token in the box (the broker injects it), never a force push, no co-author trailer in commits.
- Log lines are masked and no secret value appears in events or logs.

## Exact interfaces

- [M7 Engines contract](https://openagenticframework.github.io/OpenAgenticFramework/architecture/contracts/M07-engines.html)
- [M9 Orchestrator contract](https://openagenticframework.github.io/OpenAgenticFramework/architecture/contracts/M09-orchestrator.html), the events, inputs and ledger an engine uses
- [M15 Meta assistant contract](https://openagenticframework.github.io/OpenAgenticFramework/architecture/contracts/M15-meta-assistant.html)
- [ADR 0001, LLM provider layer](https://openagenticframework.github.io/OpenAgenticFramework/architecture/adr/0001-llm-provider-layer.html), [ADR 0013, durable execution](https://openagenticframework.github.io/OpenAgenticFramework/architecture/adr/0013-durable-execution.html), [ADR 0019, credential broker](https://openagenticframework.github.io/OpenAgenticFramework/architecture/adr/0019-credential-broker.html)
- [Platform rules](https://openagenticframework.github.io/OpenAgenticFramework/architecture/rules.html) and [rulings](https://openagenticframework.github.io/OpenAgenticFramework/architecture/rulings.html)
