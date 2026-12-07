# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Knowledge for the minimal engine (ADR 0005; M07 *The minimal engine*; phase 3 Task 5a).

Each user turn searches the agent's pinned set with the turn's text (``searchKnowledge``) and puts
what came back, with its source names, in front of that turn. A search that could not use vectors
says so in the run view, once per run and with its reason (ADR 0005 rule 4): the line is
``run.log.appended``, so a builder reading the run sees why answers may be weaker.

Two limits of the platform as it stands, each a ruling recorded in the pull request:

* **The query is not embedded yet.** Embedding it needs the set's embedding model, which the run
  spec does not carry; the search is sent without ``query_vector`` and M06 answers text only, with
  its reason — which this engine then reports, so nothing is hidden.
* **``prompt`` mode searches like ``indexed``.** Inlining a small set whole needs a way for a run to
  read the set, which M06 does not offer a run credential; until it does, both modes search each
  turn.

Retrieved chunks are outside content (6.10): the first search that returns any reports
``run.input.marked_untrusted`` (rule 7). ``SearchChunk`` does not say whether its source was a
file, a URL or text a builder typed, so every retrieved chunk is treated as a file's — the
conservative reading, since marking can only make approval stricter.
"""

from oaf_kernel.contracts.m06_agents import SearchResult

__all__ = ["TEXT_ONLY_LINE", "TOKEN_BUDGET", "TOP_K", "knowledge_block"]

#: How many chunks one search returns, and the token budget they share.
TOP_K = 8
TOKEN_BUDGET = 4000

#: The run view's line for a text-only search (the same words the kernel's fake engine uses).
TEXT_ONLY_LINE = (
    "Knowledge search used text only ({reason}): vectors were not used for this search."
)


def knowledge_block(result: SearchResult) -> str | None:
    """The chunks a search returned, as text in front of the turn; ``None`` when there were none."""
    if not result.chunks:
        return None
    lines = ["Knowledge that may help (each passage names its source):"]
    for chunk in result.chunks:
        lines.append(f"[{chunk.source_name}] {chunk.text}")
    return "\n\n".join(lines)
