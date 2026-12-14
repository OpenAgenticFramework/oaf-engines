# oaf-engines — specification

> Section numbers below ("6.10", "8.2") refer to the platform design. The design is
> summarised in the [architecture documents](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/README.md):
> one contract per module, plus the ADRs that decided each shape.


This repository's slice of the OpenAgenticFramework design. The glue repository is the source of truth;
this file points into it and says which parts bind code here. Where this file and a contract disagree,
**the contract wins** — say so on the issue. Every link goes to the glue repository's `main`.

## 1. Purpose and scope

`oaf-engines` holds **M7's engine plug-ins** — the code that turns an agent definition into work inside a
box — and their box images:

| Part | First phase | What it does |
|---|---|---|
| Engine harness | 3 | The box side of the M07 interface: `EventSink` and `InputSource` over M09's API with the claim's fencing, `load_spec()`, `main()` choosing the engine from the descriptor |
| The minimal engine (`minimal`) | 3 | The platform's own loop over any configured provider through the four kernel adapters; memory, knowledge, child agents, fallback, long-lived input. **The meta assistant runs on it** (design 6.7) |
| Coding-CLI base (`coding`) | 3 | The CLI-agnostic half of a coding-agent engine: the step gate (and the provider protocols it serves), the platform toolset and its stdio tool server, the adapter, and what a CLI's output stream becomes. A per-CLI engine is this plus a `CodingCli` |
| Engine A (`engine_a.<cli>`) | 3 | The per-CLI half for the first coding-agent CLI named in design 6.6, pointed at the broker: its invocation and settings, its stream mapping, and the engine's slug, version and descriptor; phase 6 adds git workspaces, platform-run verification and a safe push |
| The opencode engine (`engine_a.opencode`) | 3 | The per-CLI half for **opencode**, the first open coding CLI (oaf-engines#21): its one configuration document (`OPENCODE_CONFIG_CONTENT`), its arguments, its stream mapping, and the engine's slug, version and descriptor. MIT-licensed, so its image is public |
| Engine descriptors | 3 | A static, versioned data file shipped with each release: id, version, image digest, optional events, `can_resume`, supported settings and provider protocols, workspace and git needs |
| Images | 2 | `images/minimal` and `images/engine-a`, pushed by digest; each digest is written into its descriptor entry |
| The assistant on the minimal engine, with its workflow tools | 4 | an `assistant_conversation` run offers the signed `oaf/assistant` package's tools (oaf-box) and keeps its memory in the conversation; the three sample descriptions and the exit test (open question 1, ruled) |

The **engine interface itself**, the descriptor schema, `FakeEngine` and the conformance suite live in
`oaf-kernel` (P3-0d). `list_engines`, `get_engine` and `validate_settings` are pure functions in the
kernel over the descriptor file.

**It must not:**

- serve any endpoint or own any table (M07 owns none);
- decide approval or create a `tool_approval` pending action — M9's `beginOperation` is the one gate; the
  engine only reacts (C44);
- switch models silently — fall back only when the frozen definition allows it, as a separate recorded
  call (design 6.4, ADR 0001 rule 6);
- hold any secret beyond the run token and the broker token; never a provider key, never a subscription
  login (design 6.6);
- record usage of record — the broker does (ADR 0001 rule 7);
- run tools itself outside M5's in-box library (`oaf-box`), or call M10 (M9 starts the box with the image
  digest from `get_engine`).

## 2. Modules and design sections

| Topic | Design | Contract | ADRs |
|---|---|---|---|
| Engines, what every engine must report, long-lived runs, failed tool calls | [6.6](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/README.md) | [M07](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/contracts/M07-engines.md) | [0001](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/adr/0001-llm-provider-layer.md), [0019](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/adr/0019-credential-broker.md) |
| No silent model switch | [6.4](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/README.md) | [M04 section 2a](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/contracts/M04-providers.md) | [0001](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/adr/0001-llm-provider-layer.md) |
| Tool calls, the ledger, approvals | [6.5](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/README.md), [6.10](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/README.md) | [M09 *Operation ledger*](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/contracts/M09-orchestrator.md#operation-ledger), [M05 section 2](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/contracts/M05-tools.md#2-internal-interface) | [0013](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/adr/0013-durable-execution.md) |
| Memory and knowledge | [6.6](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/README.md) | [M06](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/contracts/M06-agents.md) | [0005](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/adr/0005-knowledge-retrieval.md) |
| The meta assistant on the minimal engine | [6.7](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/README.md) | [M15](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/contracts/M15-meta-assistant.md) | — |
| Remote runners | [6.10](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/README.md) | [M10](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/contracts/M10-runner.md) | [0017](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/adr/0017-remote-runner-protocol.md) |

## 3. Where this repository sits

```mermaid
flowchart LR
  subgraph box["Box for one agent run (image from this repository)"]
    harness["harness<br/>EventSink, InputSource, load_spec"]
    engine["MinimalEngine or EngineA"]
    lib["oaf-box tool library<br/>+ built-in tools"]
    toolset["engine A toolset<br/>(local stdio tool server)"]
    cli["coding CLI<br/>(engine A only)"]
  end
  broker["oaf-runner broker<br/>/c/route/ + API relay"]
  m9["oaf-orchestrator (M9)<br/>events, inputs, ledger, pending actions"]
  api["oaf-api<br/>M06 memory and knowledge, M18 files, M15"]
  llm["LLM provider"]

  harness --> engine
  engine --> lib
  engine --> cli
  cli --> toolset
  engine -- "kernel adapters<br/>(base URL = provider route,<br/>API key = broker token)" --> broker
  cli -- "base URL = in-box step gate,<br/>API key = per-box CLI token;<br/>the gate swaps in the broker token" --> broker
  broker --> llm
  harness -- "run token + fencing" --> m9
  engine -- "run token" --> api
  toolset -- "run token" --> api
```

M9 builds the `EngineRunSpec` from M06's frozen agent and the run, and starts the box with the image digest
from this repository's descriptor (`get_engine`). The engine never calls M10.

### The minimal engine's loop (P3-5)

```mermaid
sequenceDiagram
  participant H as harness
  participant E as MinimalEngine
  participant P as provider (via broker)
  participant M as M9 (ledger, events)
  participant T as tool library
  H->>E: start(spec, sink, inputs)
  E->>M: run.engine.started
  loop until answer or limit
    E->>P: stream_chat(prompt, pinned tools)
    P-->>E: text or tool calls
    E->>M: run.llm_call.completed
    alt read tool
      E->>T: execute(call)
    else write_act tool
      E->>M: beginOperation(step, item, tool pin, fencing, args_digest)
      M-->>E: proceed | return_result | reconcile | await_approval | rejected
      E->>T: execute or reconcile (as answered)
      E->>M: completeOperation(fencing, outcome)
    end
    E->>M: run.tool_call.completed (+ run.input.marked_untrusted on first outside result)
    Note over E: a tool error goes back to the model as a tool result
  end
  E->>M: run.output.produced, run.engine.finished (usage or unknown)
```

### Engine A (P3-6, P6-1g)

```mermaid
sequenceDiagram
  participant A as EngineA adapter
  participant G as git (via github_git route)
  participant C as coding CLI
  participant V as verification
  participant M as M9 / M18
  A->>G: prepare_checkout (phase 6)
  A->>C: start non-interactively: base URL = step gate, API key = per-box CLI token (gate swaps in the broker token)
  C-->>A: JSON stream → run.log.appended (+ the measured optional events)
  C->>A: toolset: report_progress, ask_human (form pending action), save_artifact, search_knowledge
  A->>V: run_verification (JUnit report decides green, never the model)
  A->>G: push_with_retry (never --force, rebase and re-verify on rejection)
  A->>M: run.output.produced {verification, git, output file}, run.engine.finished
```

### State this repository's engines must keep

```mermaid
stateDiagram-v2
  [*] --> Started: run.engine.started (always first)
  Started --> Working
  Working --> Working: llm calls, tool calls, progress, logs
  Working --> WaitingInBox: await_approval or ask_human (engine cannot resume)
  WaitingInBox --> Working: answer arrives; beginOperation again
  Working --> AcceptInput: long-lived run, next input
  AcceptInput --> Working: run.input.accepted(seq) before work
  Working --> Finished: run.output.produced then run.engine.finished
  Working --> Failed: run.engine.failed(code) e.g. engine.gave_up
  Working --> LimitReached: run.limit.reached(max_steps | max_spend | max_run_time)
  Working --> Stopped: stop(reason) from M9
  Finished --> [*]
  Failed --> [*]
  LimitReached --> [*]
  Stopped --> [*]
```

A resumable engine (`can_resume: true`, the minimal engine) does not wait in its box: M9 stops the box and
calls `resume(spec, snapshot, …)` in a fresh one. Engine A keeps its box, claim and credential while it
waits: P3-6a measured `can_resume` false for engine A's coding engine (M09 *Waiting*; M07 OQ 1,
`measurements/results/2026-11-18.txt`).

## 4. Interfaces

### Produces

| Thing | Shape | Contract |
|---|---|---|
| `Engine` implementations | `start(spec, sink, inputs) -> EngineOutcome`, `stop(reason)`, `resume(spec, snapshot, sink, inputs)` (only if `can_resume`) | [M07 section 2](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/contracts/M07-engines.md#2-internal-interface) |
| `EngineOutcome` | `finished(output, files, usage_known)`, `failed(code, message)`, `stopped(reason)`, `limit_reached(limit)` | M07 section 2 |
| `HarnessEventSink`, `HarnessInputSource` | `emit` returns only once M09 stored the event; `next()` returns the next queued input with its `seq` | M07 section 2 |
| Engine events (as M09 run events) | required: `run.engine.started`, `run.log.appended`, `run.output.produced`, `run.engine.finished`, `run.engine.failed`, `run.input.marked_untrusted` (when it happens), `run.limit.reached` (when it happens), `run.input.accepted` (long-lived); always allowed, sent before every model call and required of a resumable engine: `run.llm_call.started` (oaf-kernel#178); optional, declared: `run.llm_call.completed`, `run.tool_call.started` / `.completed`, `run.progress.reported` | [M07 *Engine events*](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/contracts/M07-engines.md#engine-events-written-through-m09-as-run-events-m09-owns-storage-names-and-delivery-adr-0015); payloads in [M09 section 4](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/contracts/M09-orchestrator.md#4-events) |
| Error codes in `run.engine.failed` | `engine.not_found`, `engine.setting_unsupported`, `engine.provider_unsupported`, `engine.cannot_resume`, `engine.gave_up`, `engine.limit_max_steps`, `engine.limit_max_spend`, `engine.llm_error`, `engine.output_invalid`, `engine.cli_exited`, `engine.child_failed`; phase 6 adds `git.checkout_failed`, `git.rebase_conflict`, `git.push_failed` | [M07 section 5](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/contracts/M07-engines.md#5-errors); phase 6 plan (Tasks 0, 1g) |
| Engine descriptors | per engine and version: id, version, image digest, `optional_events`, `can_resume`, supported settings, provider protocols, workspace / git needs | [M07 section 1](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/contracts/M07-engines.md#1-owns) |
| Images | `images/minimal` (minimal engine + `oaf-box` library and built-ins), `images/engine-a` (opencode at a pinned version; **public**, with its MIT and LGPL-2 third-party notice in the image) | M07 section 1 |
| Engine A phase 6 functions | `prepare_checkout`, `run_verification`, `push_with_retry`, `read_output_file` | phase 6 plan Task 1g; M07 amendment (`GitWorkspace`, `VerifySpec`, `output_file`) |
| The assistant's run (`assistant_conversation`) | its tools: the pins of the signed `oaf/assistant` package only, built with oaf-box's `assistant_tool_runner` (mount verified, installed code checked byte for byte; any failure is `engine.setting_unsupported` before a model call); the executor's one line per public call forwarded through the sink, no second pair from the engine; memory through `listAssistantTurns` / `appendAssistantTurns` | [M15 *Platform-provided tools*](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/contracts/M15-meta-assistant.md#platform-provided-tools); oaf-engines#5 |

### Consumes

| From | Operations | Why |
|---|---|---|
| Kernel (P3-0d) | `Engine`, `EventSink`, `InputSource`, `EngineRunSpec`, `EngineDescriptor`, the conformance suite, `FakeEngine` | the interface this repository implements |
| Kernel adapters (P1-23) | `LLMProvider.chat`, `.stream_chat`, `.structured`, `.embed` | LLM calls through the provider broker route with the broker token |
| `oaf-box` (P2-1b, P3-1b) | the box agent (run token, API client with fencing), `BoxToolRunner.execute` / `reconcile`, the ledger client, the built-in package | tools and the platform API |
| M09 | `appendRunEvents`, `listRunInputs`, `beginOperation`, `completeOperation`, `getOperation`, `createPendingAction` (engine A's "ask the human" only), `getPendingAction`, `startRun` (`parent_run_id`, `awaited=true`), `getRun` | events, inputs, the ledger, child runs |
| M06 | `listThreadMessages`, `appendThreadMessages`, `listAgentNotes`, `saveAgentNote`, `searchKnowledge` | memory and knowledge (R13: the run token reaches them) |
| M15 | `appendAssistantTurns`, `listAssistantTurns`; phase 4: M08 public operations through the on-behalf-of credential | the assistant's conversation memory; workflow tools |
| M18 | `createFile`, `uploadFileContent` | engine A's `save_artifact`; workspace files kept by the run |
| M03 | `mintRunCredential` | a fresh minted token when a tool needs one |
| M10 broker | provider route `/c/<route>/`; phase 6: `github_git`, `github_api` routes | every outside call |

## 5. Data and security rules

`oaf-engines` owns **no tables**. The descriptor file is static data shipped with the release.

1. **No secret in the box** beyond the run token and the broker token. Engine A's CLI gets the step gate
   as its base URL and a per-box token only that gate accepts as its API key; the gate holds the broker
   token and swaps it in toward the provider route — never a tenant key, never the broker token in the
   CLI's environment. A test scans the CLI's
   environment and config files; the phase 3 exit test scans the box filesystem, environment and process
   memory mid-run.
   **Nor within the shell's reach** (oaf-engines#133): the agent's shell runs as the box user, the owner of
   `/run/oaf`, and the box cannot switch UID. So the harness makes itself non-dumpable before it reads
   anything, removes `run_token`, `fencing` and `spec.json` once read, and is not PID 1: PID 1 is a reaper
   with only `PATH`, `LANG`, `LC_ALL` and `TZ` in its environment, kept dumpable for the workspace
   snapshot's `/proc/1/root/w`, and the harness waits on a pipe until that reaper is running, so it starts
   nothing while PID 1 still holds the token (`harness.seal`, `tests/harness/test_seal.py`). **No program
   the harness starts holds the broker token** either: a git command (the checkout, and oaf-box's
   `git.open_pull_request`) and a package tool with routes each run inside a lease of the harness's
   broker proxy (`harness.broker`, oaf-box `BrokerProxy`). The proxy is a loopback thread of the
   non-dumpable harness. The child gets a token of its own and the proxy's URL for each of its routes.
   The proxy accepts that token only for those routes (for git, only the run's repository on its route)
   and only until the call ends, when it also shuts any request still in flight. It forwards only to the
   spec's broker (`spec_broker`), and it swaps in the broker token on the way there
   (`tests/harness/test_broker_proxy.py`; oaf-box `tests/library/test_children_hold_no_broker_token.py`). **Left over:** while a call runs, its lease
   token is readable in the child's environment, so the shell can use it through the proxy for that
   call's routes until the call ends. That is never the broker token and never another route. A setting
   planted in the checkout's own git config can send git elsewhere, but only with the lease token. A
   separate UID for the shell (option C on the issue) is the boundary that would close this.
2. **Only API credentials** for a coding engine: a provider API key or Bedrock, through the broker.
   **Never a personal subscription login**: the image carries no login state and the adapter clears any
   (`test_engine_a_refuses_subscription_login_settings`;
   `tests/opencode/test_adapter.py::test_no_login_and_no_other_configuration_reaches_the_cli`). Vertex is
   refused in phase 3 (`engine.provider_unsupported`; phase 3 Gaps 6). For opencode the whole
   configuration is one document the engine builds (`OPENCODE_CONFIG_CONTENT`), a workspace that
   carries opencode configuration is refused before the CLI starts, and its model catalogue is not fetched, so the only provider it has is the step
   gate and the only key is this box's own token.
3. **Git credentials never enter the box** (phase 6 Gaps G1): the token is minted and injected by the broker
   on the `github_git` / `github_api` routes. No token in the workspace git config or environment.
4. **Never force-push** (phase 6 Gaps G5): the CLI's own push is denied; the adapter pushes without force
   and without `+refspec`.
5. **Tests decide green, not the model** (phase 6 Gaps G6): verification runs after the CLI and reads the
   JUnit report.
6. **Mask every log line** (ADR 0016 point 9); no secret value in events or logs
   (`test_no_secret_value_in_events_or_logs`).
7. **Report untrusted input** the first time a run reads outside content — read tools included (M07 rule
   7, C65).
8. **Fencing on every call**: events, inputs and ledger calls carry the claim's fencing; stop on
   `run_operation.stale_fencing`.
9. **Remote runners** get only brokered and minted credentials; an engine never relies on an injected one
   there (ADR 0017).
10. **Commits carry no co-author trailer** from the CLI (`test_commit_messages_have_no_co_author_trailer`).

## 6. Non-functional requirements

| Item | Value | Source |
|---|---|---|
| Agent `max_steps` default | 50 (per agent, editable) | phase 3 Gaps 4; decisions (c) |
| Run time | 15 min one-shot, 24 h long-lived (per agent), under the installation default 3,600 s and maximum 7 days | phase 3 Gaps 4, 29 |
| `max_spend` | none by default; the broker refuses at the limit → `limit_reached(max_spend)` | phase 3 Gaps 4; ADR 0001 rule 7 |
| Idle pause (long-lived) | 10 min | phase 3 Gaps 4 |
| Assistant steps per input | 200 | phase 3 Gaps 4; decisions (c) |
| Structured output | one repair turn, then `engine.output_invalid` | ADR 0001 rule 4 |
| Knowledge | `top_k` 8, `token_budget` 4,000 tokens by default | phase 3 Gaps 2 |
| Awaited children | capped at the parent's remaining spend and time (M9 does it) | phase 3 Gaps 18 |
| Push retries | `max_attempts` from the spec; the test uses 3 | phase 6 Task 1g |
| Event payload | ≤ 64 KiB | decisions (c) |
| Broker added time (context) | p95 ≤ 10 ms hit, ≤ 40 ms miss | ADR 0019 rule 7 |

## 7. Decisions that bind this repository

| Id | One line |
|---|---|
| [ADR 0001](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/adr/0001-llm-provider-layer.md) | Kernel adapters used in the box through the broker; fallback owned by the engine as a separate call; usage of record is the broker's; opaque parts replayed only to their model |
| [ADR 0005](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/adr/0005-knowledge-retrieval.md) | Rule 8: the engine embeds queries and calls M06 search; text-only search is reported to the run view |
| [ADR 0013](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/adr/0013-durable-execution.md) | Write/act calls go through M9's ledger; fencing reaches the box |
| [ADR 0017](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/adr/0017-remote-runner-protocol.md) | The same engine runs on remote runners, never with injected credentials |
| [ADR 0019](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/architecture/adr/0019-credential-broker.md) | Broker routes and the broker-only token; engine A's CLI pointed at its route (measured in the spike) |
| C43, C44, C65 | A run credential lives one claim and the spec carries its fencing; one approval gate in M9; every engine reports untrusted input |
| R12, R13, R14, R20 | The assistant's on-behalf-of credential; run token reaches memory and knowledge; approved actions performed by the run |
| R22 | The broker reaches only providers in the run's scope |
| Phase 3 Gaps 6, 17, 19, 20 | Vertex refused; which knowledge is untrusted; engine A's toolset as a local stdio tool server; the CLI installed at build from the vendor's public package, private registry only (decision D4) |
| Phase 6 Gaps G1, G5, G6, G7, G8 | Brokered git credentials; never force-push; platform-run verification; `output_file`; encrypting CNI for the box → broker hop (Task 4e fallback adds a sidecar only in engine A pods) |
| [Decision D4](https://github.com/OpenAgenticFramework/OpenAgenticFramework/blob/main/docs/overview/decisions.md) | Shipping a third-party CLI in the engine A image — option A: installed at build from the vendor's public package at a pinned version; private registry only until the licence review on the go-public checklist |

## 8. Open questions touching this repository

1. **Where the assistant's tools live. Ruled (oaf-engines#5, option A):** in oaf-box's signed
   `oaf/assistant` package, the workflow tools beside phase 3's, so its byte-for-byte check covers
   them. This repository keeps the engine wiring, the three sample descriptions and the exit test.
2. **M07 OQ 1 — engine A `can_resume` and optional events. Answered by P3-6a** (oaf-engines#4,
   `measurements/results/2026-11-18.txt`): `engine_a.claude_code@0.1.0` declares
   `run.llm_call.completed`, `run.progress.reported` and `run.tool_call.started` / `.completed`, and
   `can_resume: false`, so every wait holds a box and a live credential. The CLI keeps its session
   under `HOME`, outside the workspace M10 snapshots, so a fresh box has nothing to continue; given its
   transcript it does continue, but it accepts a truncated, partly unreadable or edited transcript
   without complaint, so a resumable engine A needs the transcript in the snapshot and a digest the
   engine holds outside the box (a new engine version).
   P3-6 fixed the slug as `engine_a.claude_code`, and oaf-engines#21 (14 Dec 2026) **retired that id
   and replaced it with `engine_a.opencode@0.1.0`**, which carries the same answers, measured the same
   way through the shared half (`tests/conformance/test_engine_a_conformance.py`). Engine A ships one
   coding CLI in one image; an agent published against the retired id no longer starts, which is the
   one contract this broke, and `minimal` is still the default engine. A CLI's model calls
   go through the engine's in-box step gate (base URL), which forwards them unchanged to the provider
   broker route, sends `run.llm_call.started` before each, refuses any past `max_steps`, any model but the
   pinned one, and any call asking for more than one answer (`n` above 1 on `openai_chat`: it would be
   several answers for one step); `start` reads the run's record, so a box started again after a lost one keeps the budget
   and never repeats a write or a toolset effect.
3. **Descriptor file path and how the kernel reads it.** Settled for the slice. Ruling S0-7: a reader
   is given the path in **`OAF_ENGINES_DESCRIPTOR`**, set by the compose generator, and the
   orchestrator reads the release's `engines.json` from there. The file itself ships as **package
   data**, `src/oaf_engines/descriptors/engines.json`, exposed by `oaf_engines.descriptor_path()`
   (which honours that variable first): M07 section 1 asks for a file importable without engine code,
   and a path at the repository root is in neither the wheel nor the box image. `list_engines(path)`
   takes the path, as the kernel's own note on it says.
4. **How this repository depends on `oaf-box`.** Settled by S17 (oaf-engines#15): a git dependency in
   `pyproject.toml` pinned by **revision**, the same pattern as the kernel pin, installed into
   `images/minimal` by the same `uv sync`. The minimal engine runs every tool call through its
   `BuiltinToolRunner` and offers the model the schemas of its `builtin_tools.json`. Both pins are
   public and fetched over https.
5. **M07 OQ 2 — Vertex for engine A.** Refused in phase 3; needs a Vertex injection kind to change.
6. **Engine B** (later): a new plug-in, no change to the rest of the platform. A second coding
   CLI is smaller than that: the CLI-agnostic half of engine A is `oaf_engines.coding`
   (oaf-engines#19), so a new CLI is an invocation module, a stream mapper and a subclass
   naming its slug and descriptor, with no gate, toolset or adapter copied. The step gate
   already serves more than one provider protocol; a CLI's own engine declares which of them
   its runs may use.
7. **Kubernetes box → broker encryption** (phase 6 Gaps G8): if the encrypting CNI fails on DigitalOcean,
   Task 4e adds a mutual-TLS sidecar to engine A pods.
