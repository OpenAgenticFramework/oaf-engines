# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""The CLI-agnostic half of a coding-agent engine (design 6.6, M07 *Engine A*).

A coding-agent engine is two halves, and this is the one that does not change when the CLI does:

=========================  ===================================================================
``coding.adapter``         ``CodingCliEngine``: the run itself — the refusals before anything
                           starts, the step budget across boxes, the toolset's effects and
                           their markers, the outcome and the one repair turn
``coding.gate``            the step gate: the only way a CLI reaches the run's provider route,
                           a step before every model call, none past ``max_steps``, no model
                           but the pinned one, the broker token swapped in
``coding.protocols``       the provider protocols the gate can serve, as data
``coding.toolset``         the engine's side of the platform toolset and the platform calls
                           behind it
``coding.toolset_server``  the toolset as a local stdio tool server, started by the CLI
``coding.stream``          what a CLI's output stream becomes, whichever CLI wrote it
``coding.cli``             the seam: what the base needs of one CLI (``CodingCli``), and the
                           process that runs it
=========================  ===================================================================

The per-CLI half is an engine module pair like ``engine_a.cli`` and ``engine_a.stream_map``, plus a
subclass naming its slug, version and descriptor (``engine_a.adapter``). Nothing here names a CLI,
a vendor setting or a stream format.

Nothing is imported eagerly: the box's worker imports the engine the run pins and no other
(``tests/harness/test_light_start.py``), and this package is reached through that engine.
"""

__all__: list[str] = []
