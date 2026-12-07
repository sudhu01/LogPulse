"""Knowledge graph query tool: get_subgraph (D1.7.1)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from logpulse.graph.query import get_subgraph as _graph_get_subgraph
from logpulse.tools.context import ToolContext, get_default_context
from logpulse.tools.guardrails import (
    MAX_GRAPH_HOPS,
    MAX_GRAPH_NODES,
    clamp_limit,
    parse_time_range,
    sanitize_value,
)


def get_subgraph(
    entity: str,
    hops: int = 1,
    time_window: Any = None,
    edge_types: Iterable[str] | None = None,
    max_nodes: int = MAX_GRAPH_NODES,
    dataset: str | None = None,
    *,
    ctx: ToolContext | None = None,
) -> dict[str, Any]:
    """Return a compact, weight-ranked subgraph around `entity`, capped at <= 50 nodes."""
    context = ctx or get_default_context()
    eff_hops = max(0, min(int(hops), MAX_GRAPH_HOPS))
    eff_max_nodes = clamp_limit(max_nodes, default=MAX_GRAPH_NODES, cap=MAX_GRAPH_NODES, minimum=1)

    tw_arg: tuple[Any, Any] | None = None
    if time_window is not None:
        start_dt, end_dt = parse_time_range(time_window)
        if start_dt is not None and end_dt is not None:
            tw_arg = (start_dt, end_dt)

    raw = _graph_get_subgraph(
        context.graph,
        entity,
        hops=eff_hops,
        time_window=tw_arg,
        edge_types=list(edge_types) if edge_types is not None else None,
        max_nodes=eff_max_nodes,
        dataset=dataset,
    )

    # Rename display `label` -> `name` on nodes so no tool output ever contains a `label` key.
    nodes: list[dict[str, Any]] = []
    for node in raw.get("nodes", []):
        converted = dict(node)
        if "label" in converted:
            converted["name"] = converted.pop("label")
        nodes.append(converted)

    raw["nodes"] = nodes
    return sanitize_value(raw)
