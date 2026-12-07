# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 AInvirion - Xpertians

"""Runs a built workflow graph on a test's input, to check the tests written for each sample.

This is a stand-in for M09 executing the graph, narrowed to the platform's own kinds the three
sample workflows use, and it keeps the platform's split (ADR 0003): every expression is evaluated by
the kernel's expression library (``CelExpressionLibrary``, the one evaluator), and the box's data
nodes are applied by oaf-box's own ``data_nodes`` functions to the settings resolved here. The
kinds:

* ``trigger.*``: the test's ``input["items"]`` leave on ``main``;
* ``data.set``, ``data.map``, ``data.filter``: per item, through oaf-box's functions;
* ``data.sort``, ``data.aggregate``: once for all items, the per-item settings resolved per item;
* ``logic.if``: each item out of ``true`` or ``false`` by its condition.

An edge with a mapping hands the next node the mapping's fields as the item. A node with no input
items is skipped, and so is everything after it (Phase 4 constraints). The run's output is
``{node_id: the node's output items}`` for every node that ran, which the shared test format
(``oaf_kernel.testformat``) checks: a path is ``<node>.<index>.<field>``.
"""

from datetime import UTC, datetime
from graphlib import TopologicalSorter
from typing import Any

from oaf_box.executor import data_nodes
from oaf_kernel.contracts.m08_workflows import Edge, Node, WorkflowGraph
from oaf_kernel.expressions import CelExpressionLibrary, RunScope, Scope

__all__ = ["UnsupportedKind", "run_graph"]

Item = dict[str, Any]
_STARTED = datetime(2026, 11, 19, 8, 0, tzinfo=UTC)


class UnsupportedKind(Exception):
    """A node of a kind this stand-in does not run."""


def _scope(item: Item | None, ran: dict[str, list[Item]], items: list[Item] | None = None) -> Scope:
    return Scope(
        item=item,
        items=items,
        node=ran,
        run=RunScope(id="run_test", workflow_version=None, started_at=_STARTED),
    )


def _evaluate(lib: CelExpressionLibrary, text: str, scope: Scope) -> Any:
    return lib.evaluate(lib.parse(text), scope)


def _mapping(lib: CelExpressionLibrary, mapping: Any, scope: Scope) -> dict[str, Any]:
    fields = mapping.get("fields") if isinstance(mapping, dict) else None
    if not isinstance(fields, dict):
        raise UnsupportedKind("a mapping without fields")
    return {name: _evaluate(lib, text, scope) for name, text in fields.items()}


def _resolved(
    lib: CelExpressionLibrary, node: Node, item: Item, ran: dict[str, list[Item]]
) -> Item:
    """``node``'s settings for one item, every expression slot evaluated."""
    scope = _scope(item, ran)
    settings = dict(node.settings)
    slug = node.kind.slug
    if slug in ("data.set", "data.map"):
        return {"fields": _mapping(lib, settings["fields"], scope)}
    if slug == "data.filter":
        return {"keep": _evaluate(lib, settings["keep"], scope)}
    if slug == "data.sort":
        return {
            "key": _evaluate(lib, settings["key"], scope),
            "order": settings.get("order", "asc"),
        }
    if slug == "data.aggregate":
        out: Item = {"op": settings["op"]}
        for name in ("value", "group_by"):
            if name in settings:
                out[name] = _evaluate(lib, settings[name], scope)
        return out
    if slug == "logic.if":
        return {"condition": _evaluate(lib, settings["condition"], scope)}
    raise UnsupportedKind(slug)


def _inputs(
    lib: CelExpressionLibrary,
    node: Node,
    edges: list[Edge],
    outputs: dict[tuple[str, str], list[Item]],
    ran: dict[str, list[Item]],
) -> list[Item]:
    items: list[Item] = []
    for edge in edges:
        if edge.to_node != node.id:
            continue
        for item in outputs.get((edge.from_node, edge.from_port), []):
            if edge.mapping is not None:
                item = _mapping(lib, edge.mapping.model_dump(), _scope(item, ran))
            items.append(item)
    return items


def run_graph(
    graph: WorkflowGraph, test_input: dict[str, Any], lib: CelExpressionLibrary
) -> dict[str, list[Item]]:
    nodes = {n.id: n for n in graph.nodes}
    order = TopologicalSorter(
        {n.id: {e.from_node for e in graph.edges if e.to_node == n.id} for n in graph.nodes}
    ).static_order()
    outputs: dict[tuple[str, str], list[Item]] = {}
    ran: dict[str, list[Item]] = {}
    for node_id in order:
        node = nodes[node_id]
        slug = node.kind.slug
        if slug.startswith("trigger."):
            produced = {"main": [dict(i) for i in test_input.get("items", [])]}
        else:
            items = _inputs(lib, node, list(graph.edges), outputs, ran)
            if not items:
                continue  # no input items: skipped, and so is everything after it
            settings = [_resolved(lib, node, item, ran) for item in items]
            if slug in data_nodes.PER_ITEM_KINDS:
                apply = data_nodes.PER_ITEM_KINDS[slug]
                produced = {
                    "main": [o for i, s in zip(items, settings, strict=True) for o in apply(i, s)]
                }
            elif slug == "data.sort":
                produced = {"main": data_nodes.sort_items(items, settings)}
            elif slug == "data.aggregate":
                produced = {"main": data_nodes.aggregate(items, settings)}
            elif slug == "logic.if":
                produced = {
                    "true": [
                        i for i, s in zip(items, settings, strict=True) if s["condition"] is True
                    ],
                    "false": [
                        i
                        for i, s in zip(items, settings, strict=True)
                        if s["condition"] is not True
                    ],
                }
            else:  # pragma: no cover - _resolved refused it first
                raise UnsupportedKind(slug)
        for port, items_out in produced.items():
            outputs[(node_id, port)] = items_out
        ran[node_id] = [i for items_out in produced.values() for i in items_out]
    return ran
