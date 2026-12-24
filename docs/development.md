---
title: Development
nav_order: 4
---

# Development

## Repository layout

`src/` holds the harness and engines. `images/` holds the Dockerfiles. Tests live in `tests/`.

## Local checks

Use Python 3.12 and uv. The lockfile fetches the organisation's own dependencies from GitHub over
https, so no GitHub account or SSH key is needed.

```bash
uv sync --frozen
uv run pytest -q
```


## Design rules

These hold for every change in this repository. A change that cannot keep one of them is a design question, not a patch.

1. **No secret ever enters a box** beyond the run token and the broker token. Engine A's CLI gets the
   engine's step gate as its base URL and a per-box token only that gate accepts as its API key; the
   gate alone holds the broker token and swaps it in toward the provider route. Never a tenant key,
   and never the broker token in the CLI's environment.
2. **Never a subscription login.** The engine A image carries no login state; the adapter clears any.
   Only API-key or Bedrock providers (Vertex is `engine.provider_unsupported`).
3. **One approval gate, and it is M9's.** Call `beginOperation` before every write/act tool call and
   follow its answer; never create a `tool_approval` pending action; never retry an unknown outcome.
4. **No silent model switch.** Call the pinned model; fall back only when the frozen definition allows it,
   as a separate recorded call with `fallback_of`.
5. **Required events, in order**: `run.engine.started` first, exactly one of `run.engine.finished` or
   `run.engine.failed` last; optional events only when the descriptor declares them.
6. **Failed tool calls go back to the agent** as tool results; the run fails only on `engine.gave_up`,
   `engine.page_not_read` or a limit.
7. **Report `run.input.marked_untrusted`** the first time a run reads outside content, read tools included.
8. **Fencing on every call**; stop on `run_operation.stale_fencing`.
9. **Git (phase 6): no token in the box, never `--force` or `+refspec`, the JUnit report decides green**,
   and no co-author trailer in commits.
10. **The descriptor is a contract.** Changing `can_resume`, optional events or supported settings needs a
    measurement or a new engine version; published agents pin engine versions.
