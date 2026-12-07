"""Bounded, weight-ranked subgraph query over the knowledge graph (D1.5.4)."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

import networkx as nx

from logpulse.evidence.models import TimeWindow


def _parse_iso(ts: Any) -> datetime | None:
    if ts is None:
        return None
    if isinstance(ts, datetime):
        return ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)
    if isinstance(ts, str):
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return None


def _normalize_time_window(
    time_window: TimeWindow | tuple[datetime | str, datetime | str] | dict[str, Any] | None,
) -> TimeWindow | None:
    if time_window is None:
        return None
    if isinstance(time_window, TimeWindow):
        return time_window
    if isinstance(time_window, dict):
        return TimeWindow(
            start=_parse_iso(time_window["start"]),  # type: ignore[arg-type]
            end=_parse_iso(time_window["end"]),  # type: ignore[arg-type]
        )
    start_raw, end_raw = time_window
    start_dt = _parse_iso(start_raw)
    end_dt = _parse_iso(end_raw)
    if start_dt is None or end_dt is None:
        raise ValueError("Invalid time_window tuple")
    return TimeWindow(start=start_dt, end=end_dt)


def _edge_matches_window(edge_data: dict[str, Any], window: TimeWindow | None) -> bool:
    if window is None:
        return True
    first = _parse_iso(edge_data.get("first_seen"))
    last = _parse_iso(edge_data.get("last_seen"))
    if first is None and last is None:
        # Structural edges such as `contains` have no timestamp; keep them
        return True
    start = first or last
    end = last or first
    assert start is not None and end is not None
    if end < start:
        end = start
    return TimeWindow(start=start, end=end).overlaps(window)


def resolve_entity(graph: nx.MultiDiGraph, entity: str, *, dataset: str | None = None) -> str | None:
    """Resolve an entity string (exact canonical ID or shorthand label) to a node ID in `graph`."""
    query = entity.strip()
    if query in graph:
        return query

    # Direct anomaly prefix shortcut (e.g. "A-bgl-000112")
    if f"anomaly:{query}" in graph:
        return f"anomaly:{query}"

    # Search by label / suffix match
    q_lower = query.lower()
    # Handle "tpl:E142" or "E142" shorthand
    tpl_alt = q_lower[4:] if q_lower.startswith("tpl:") else q_lower

    candidates: list[tuple[int, str]] = []
    for nid, data in graph.nodes(data=True):
        if dataset and data.get("dataset") and str(data["dataset"]).lower() != dataset.lower():
            continue
        label = str(data.get("label", "")).lower()
        nid_lower = str(nid).lower()
        if label == q_lower or label == tpl_alt:
            candidates.append((0, nid))
        elif nid_lower.endswith(f":{q_lower}") or nid_lower.endswith(f":{tpl_alt}"):
            candidates.append((1, nid))

    if not candidates:
        return None
    candidates.sort(key=lambda pair: (pair[0], -graph.degree(pair[1]), pair[1]))
    return candidates[0][1]


def get_subgraph(
    graph: nx.MultiDiGraph,
    entity: str,
    *,
    hops: int = 1,
    time_window: TimeWindow | tuple[datetime | str, datetime | str] | dict[str, Any] | None = None,
    edge_types: Iterable[str] | None = None,
    max_nodes: int = 50,
    dataset: str | None = None,
) -> dict[str, Any]:
    """Return a compact, JSON-serializable neighborhood around `entity`, ranked by edge weight (D1.5.4).

    Guarantees at most `max_nodes` nodes are returned (default 50).
    """
    if max_nodes < 1:
        raise ValueError("max_nodes must be >= 1")
    if hops < 0:
        raise ValueError("hops must be >= 0")

    center = resolve_entity(graph, entity, dataset=dataset)
    if center is None:
        return {
            "center": entity,
            "found": False,
            "nodes": [],
            "edges": [],
            "truncated": False,
            "total_reachable": 0,
        }

    allowed_edges = {e.lower().strip() for e in edge_types} if edge_types is not None else None
    tw = _normalize_time_window(time_window)

    # Bidirectional BFS up to `hops` over filtered edges
    hop_dist: dict[str, int] = {center: 0}
    node_weight_score: dict[str, float] = {center: float("inf")}
    filtered_edges: list[tuple[str, str, str, dict[str, Any]]] = []
    seen_edge_keys: set[tuple[str, str, str]] = set()

    queue: deque[str] = deque([center])
    while queue:
        curr = queue.popleft()
        d = hop_dist[curr]
        if d >= hops:
            continue

        # Outgoing and incoming edges
        incident = [
            (u, v, str(k), data)
            for u, v, k, data in graph.out_edges(curr, keys=True, data=True)
        ] + [
            (u, v, str(k), data)
            for u, v, k, data in graph.in_edges(curr, keys=True, data=True)
        ]

        for u, v, k, data in incident:
            etype = str(data.get("edge_type", k)).lower()
            if allowed_edges is not None and etype not in allowed_edges:
                continue
            if not _edge_matches_window(data, tw):
                continue

            ekey = (u, v, etype)
            if ekey not in seen_edge_keys:
                seen_edge_keys.add(ekey)
                filtered_edges.append((u, v, etype, data))

            neighbor = v if u == curr else u
            w = float(data.get("weight", 1.0))
            if neighbor != center:
                node_weight_score[neighbor] = node_weight_score.get(neighbor, 0.0) + w

            if neighbor not in hop_dist:
                hop_dist[neighbor] = d + 1
                queue.append(neighbor)

    total_reachable = len(hop_dist)

    # Rank nodes: center first, then closer hops, then higher edge weight, then anomaly score
    def _rank_key(nid: str) -> tuple[int, float, float, str]:
        if nid == center:
            return (0, float("-inf"), float("-inf"), nid)
        ndata = graph.nodes[nid]
        anom_bonus = float(ndata.get("score", 0.0)) if ndata.get("node_type") == "anomaly" else 0.0
        return (hop_dist[nid], -node_weight_score.get(nid, 0.0), -anom_bonus, nid)

    ranked_nodes = sorted(hop_dist.keys(), key=_rank_key)
    kept_nodes = ranked_nodes[:max_nodes]
    kept_set = set(kept_nodes)
    truncated = total_reachable > max_nodes

    # Collect all matching edges induced by `kept_set`, sorted by weight descending
    kept_edges: list[dict[str, Any]] = []
    induced_seen: set[tuple[str, str, str]] = set()
    for u in kept_nodes:
        for _, v, k, data in graph.out_edges(u, keys=True, data=True):
            if v not in kept_set:
                continue
            etype = str(data.get("edge_type", k)).lower()
            if allowed_edges is not None and etype not in allowed_edges:
                continue
            if not _edge_matches_window(data, tw):
                continue
            ekey = (u, v, etype)
            if ekey in induced_seen:
                continue
            induced_seen.add(ekey)
            edge_obj: dict[str, Any] = {
                "source": u,
                "target": v,
                "type": etype,
                "weight": round(float(data.get("weight", 1.0)), 4),
            }
            if "count" in data:
                edge_obj["count"] = int(data["count"])
            if data.get("first_seen"):
                edge_obj["first_seen"] = data["first_seen"]
            if data.get("last_seen"):
                edge_obj["last_seen"] = data["last_seen"]
            kept_edges.append(edge_obj)

    kept_edges.sort(key=lambda e: (-e["weight"], e["source"], e["target"], e["type"]))

    node_payloads: list[dict[str, Any]] = []
    for nid in kept_nodes:
        ndata = dict(graph.nodes[nid])
        compact: dict[str, Any] = {
            "id": nid,
            "type": ndata.get("node_type", "unknown"),
            "label": ndata.get("label", nid),
            "hop": hop_dist[nid],
        }
        for opt_key in (
            "dataset",
            "event_class",
            "template",
            "detector",
            "detectors",
            "score",
            "signal",
            "summary",
            "count",
        ):
            if opt_key in ndata and ndata[opt_key] is not None:
                compact[opt_key] = ndata[opt_key]
        node_payloads.append(compact)

    return {
        "center": center,
        "found": True,
        "hops": hops,
        "nodes": node_payloads,
        "edges": kept_edges,
        "truncated": truncated,
        "total_reachable": total_reachable,
    }
