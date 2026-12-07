"""Knowledge graph builder over events, templates, and anomalies (D1.5.1-5.3)."""

from __future__ import annotations

import logging
import pickle
from collections import Counter
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import networkx as nx
import polars as pl

from logpulse.config import LogPulseConfig, get_config
from logpulse.evidence.models import Anomaly
from logpulse.evidence.store import EvidenceStore
from logpulse.explain.shap_explain import parse_template_id_from_feature

logger = logging.getLogger(__name__)

_INVALID_LOCATIONS = frozenset({"", "null", "none", "unknown", "unknown_location", "-"})


def _is_valid_entity(value: Any) -> bool:
    if value is None:
        return False
    s = str(value).strip()
    return s.lower() not in _INVALID_LOCATIONS


def _iso_or_none(val: Any) -> str | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        dt = val.replace(tzinfo=UTC) if val.tzinfo is None else val.astimezone(UTC)
        return dt.isoformat()
    return str(val)


def make_node_id(node_type: str, entity_id: Any, dataset: str | None = None) -> str:
    """Build a canonical graph node ID.

    Examples:
      - `bgl:rack:R23`
      - `bgl:node:R23-M1-N8-I:J18-U11`
      - `bgl:template:142`
      - `openstack:service:nova-compute`
      - `openstack:instance:544fd51c-...`
      - `anomaly:A-bgl-000112`
    """
    nt = node_type.lower().strip()
    if nt == "host":
        nt = "node"
    eid = str(entity_id).strip()
    if nt == "anomaly":
        return f"anomaly:{eid}"
    if dataset:
        return f"{dataset.lower().strip()}:{nt}:{eid}"
    return f"{nt}:{eid}"


def _add_or_update_edge(
    graph: nx.MultiDiGraph,
    src: str,
    dst: str,
    edge_type: str,
    *,
    weight: float = 1.0,
    count: int | None = None,
    first_seen: str | None = None,
    last_seen: str | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Add or aggregate a typed edge keyed by `edge_type` in the MultiDiGraph."""
    if graph.has_edge(src, dst, key=edge_type):
        attrs = graph[src][dst][edge_type]
        attrs["weight"] = float(attrs.get("weight", 0.0)) + float(weight)
        if count is not None:
            attrs["count"] = int(attrs.get("count", 0)) + int(count)
        if first_seen and (not attrs.get("first_seen") or first_seen < attrs["first_seen"]):
            attrs["first_seen"] = first_seen
        if last_seen and (not attrs.get("last_seen") or last_seen > attrs["last_seen"]):
            attrs["last_seen"] = last_seen
        if extra:
            attrs.update(extra)
    else:
        attrs = {
            "edge_type": edge_type,
            "weight": float(weight),
        }
        if count is not None:
            attrs["count"] = int(count)
        if first_seen is not None:
            attrs["first_seen"] = first_seen
        if last_seen is not None:
            attrs["last_seen"] = last_seen
        if extra:
            attrs.update(extra)
        graph.add_edge(src, dst, key=edge_type, **attrs)


def _add_templates_to_graph(graph: nx.MultiDiGraph, templates_df: pl.DataFrame, dataset: str) -> None:
    if templates_df.is_empty():
        return
    for row in templates_df.iter_rows(named=True):
        tid = int(row["template_id"])
        ds = str(row.get("dataset") or dataset)
        nid = make_node_id("template", tid, ds)
        graph.add_node(
            nid,
            node_type="template",
            dataset=ds,
            label=f"E{tid}",
            template_id=tid,
            template=str(row.get("template") or "")[:200],
            event_class=str(row.get("event_class") or "info"),
            count=int(row.get("count") or 0),
            first_seen=_iso_or_none(row.get("first_seen")),
            last_seen=_iso_or_none(row.get("last_seen")),
        )


def _populate_from_duckdb_events(
    graph: nx.MultiDiGraph,
    con: duckdb.DuckDBPyConnection,
    table_expr: str,
    dataset: str,
) -> None:
    """Aggregate nodes and edges directly in DuckDB so 4.75M-row BGL builds in seconds."""
    desc = con.execute(f"DESCRIBE SELECT * FROM {table_expr}").fetchall()
    cols = {row[0] for row in desc if row[0].lower() != "label"}

    where_ds = f"WHERE dataset = '{dataset}'" if "dataset" in cols else ""

    # 1. BGL location hierarchy: rack -> midplane -> nodecard -> node (contains)
    if {"rack", "midplane", "nodecard", "host"}.issubset(cols):
        hier_sql = f"""
            SELECT DISTINCT rack, midplane, nodecard, host
            FROM {table_expr}
            {where_ds}
        """
        for rack, midplane, nodecard, host in con.execute(hier_sql).fetchall():
            rack_nid = None
            mid_nid = None
            card_nid = None
            node_nid = None

            if _is_valid_entity(rack):
                rack_nid = make_node_id("rack", rack, dataset)
                graph.add_node(rack_nid, node_type="rack", dataset=dataset, label=str(rack))
            if _is_valid_entity(midplane):
                mid_nid = make_node_id("midplane", midplane, dataset)
                graph.add_node(mid_nid, node_type="midplane", dataset=dataset, label=str(midplane))
            if _is_valid_entity(nodecard):
                card_nid = make_node_id("nodecard", nodecard, dataset)
                graph.add_node(card_nid, node_type="nodecard", dataset=dataset, label=str(nodecard))
            if _is_valid_entity(host):
                node_nid = make_node_id("node", host, dataset)
                graph.add_node(node_nid, node_type="node", dataset=dataset, label=str(host))

            if rack_nid and mid_nid:
                _add_or_update_edge(graph, rack_nid, mid_nid, "contains", weight=1.0)
            if mid_nid and card_nid:
                _add_or_update_edge(graph, mid_nid, card_nid, "contains", weight=1.0)
            if card_nid and node_nid:
                _add_or_update_edge(graph, card_nid, node_nid, "contains", weight=1.0)
            elif rack_nid and node_nid and not mid_nid and not card_nid:
                _add_or_update_edge(graph, rack_nid, node_nid, "contains", weight=1.0)

    # 2. service -> template (emits)
    if {"service", "template_id"}.issubset(cols):
        ts_agg = "MIN(ts), MAX(ts)" if "ts" in cols else "NULL, NULL"
        svc_sql = f"""
            SELECT service, template_id, COUNT(*) AS cnt, {ts_agg}
            FROM {table_expr}
            {where_ds}
            GROUP BY service, template_id
        """
        for service, tid, cnt, first_ts, last_ts in con.execute(svc_sql).fetchall():
            if not _is_valid_entity(service) or tid is None:
                continue
            svc_nid = make_node_id("service", service, dataset)
            tpl_nid = make_node_id("template", int(tid), dataset)
            if svc_nid not in graph:
                graph.add_node(svc_nid, node_type="service", dataset=dataset, label=str(service))
            if tpl_nid not in graph:
                graph.add_node(
                    tpl_nid,
                    node_type="template",
                    dataset=dataset,
                    label=f"E{int(tid)}",
                    template_id=int(tid),
                )
            _add_or_update_edge(
                graph,
                svc_nid,
                tpl_nid,
                "emits",
                weight=float(cnt),
                count=int(cnt),
                first_seen=_iso_or_none(first_ts),
                last_seen=_iso_or_none(last_ts),
            )

    # 3. node/host -> template (emits)
    if {"host", "template_id"}.issubset(cols):
        ts_agg = "MIN(ts), MAX(ts)" if "ts" in cols else "NULL, NULL"
        host_sql = f"""
            SELECT host, template_id, COUNT(*) AS cnt, {ts_agg}
            FROM {table_expr}
            {where_ds}
            GROUP BY host, template_id
        """
        for host, tid, cnt, first_ts, last_ts in con.execute(host_sql).fetchall():
            if not _is_valid_entity(host) or tid is None:
                continue
            node_nid = make_node_id("node", host, dataset)
            tpl_nid = make_node_id("template", int(tid), dataset)
            if node_nid not in graph:
                graph.add_node(node_nid, node_type="node", dataset=dataset, label=str(host))
            if tpl_nid not in graph:
                graph.add_node(
                    tpl_nid,
                    node_type="template",
                    dataset=dataset,
                    label=f"E{int(tid)}",
                    template_id=int(tid),
                )
            _add_or_update_edge(
                graph,
                node_nid,
                tpl_nid,
                "emits",
                weight=float(cnt),
                count=int(cnt),
                first_seen=_iso_or_none(first_ts),
                last_seen=_iso_or_none(last_ts),
            )

    # 4. service -> instance (manages, OpenStack nova-compute / nova-api etc.)
    if {"service", "instance_id"}.issubset(cols):
        ts_agg = "MIN(ts), MAX(ts)" if "ts" in cols else "NULL, NULL"
        cond = f"{where_ds} AND instance_id IS NOT NULL" if where_ds else "WHERE instance_id IS NOT NULL"
        inst_sql = f"""
            SELECT service, instance_id, COUNT(*) AS cnt, {ts_agg}
            FROM {table_expr}
            {cond}
            GROUP BY service, instance_id
        """
        for service, inst_id, cnt, first_ts, last_ts in con.execute(inst_sql).fetchall():
            if not _is_valid_entity(service) or not _is_valid_entity(inst_id):
                continue
            svc_nid = make_node_id("service", service, dataset)
            inst_nid = make_node_id("instance", inst_id, dataset)
            if svc_nid not in graph:
                graph.add_node(svc_nid, node_type="service", dataset=dataset, label=str(service))
            if inst_nid not in graph:
                graph.add_node(inst_nid, node_type="instance", dataset=dataset, label=str(inst_id))
            _add_or_update_edge(
                graph,
                svc_nid,
                inst_nid,
                "manages",
                weight=float(cnt),
                count=int(cnt),
                first_seen=_iso_or_none(first_ts),
                last_seen=_iso_or_none(last_ts),
            )


def attach_anomalies(graph: nx.MultiDiGraph, anomalies: Iterable[Anomaly]) -> nx.MultiDiGraph:
    """Attach anomaly nodes with `observed_on` (scope) and `involves` (templates) edges (D1.5.3)."""
    for anom in anomalies:
        aid = anom.anomaly_id or f"anon-{id(anom)}"
        anom_nid = make_node_id("anomaly", aid)
        start_iso = anom.window.start.isoformat()
        end_iso = anom.window.end.isoformat()

        graph.add_node(
            anom_nid,
            node_type="anomaly",
            dataset=anom.dataset,
            label=aid,
            anomaly_id=aid,
            detector=anom.detector,
            detectors=list(anom.detectors),
            score=float(anom.score),
            signal=anom.signal,
            summary=anom.summary[:200],
            first_seen=start_iso,
            last_seen=end_iso,
        )

        # observed_on -> scope entity
        scope_type = anom.scope.type.lower().strip()
        scope_nid = make_node_id(scope_type, anom.scope.id, anom.dataset)
        if scope_nid not in graph:
            normalized_type = "node" if scope_type == "host" else scope_type
            graph.add_node(
                scope_nid,
                node_type=normalized_type,
                dataset=anom.dataset,
                label=anom.scope.id,
            )
        _add_or_update_edge(
            graph,
            anom_nid,
            scope_nid,
            "observed_on",
            weight=max(float(anom.score), 0.1),
            first_seen=start_iso,
            last_seen=end_iso,
        )

        # involves -> templates referenced in attributions or metadata
        involved_tids: dict[int, float] = {}
        for attr in anom.attributions:
            tid = attr.template_id
            if tid is None:
                tid = parse_template_id_from_feature(attr.feature)
            if tid is not None and tid >= 0:
                w = abs(float(attr.shap)) if attr.shap is not None else max(abs(float(attr.value)), 0.1)
                involved_tids[tid] = max(involved_tids.get(tid, 0.0), w)

        for tr in anom.metadata.get("offending_transitions", []):
            if isinstance(tr, dict):
                for key in ("prev_template", "next_template"):
                    tid_val = tr.get(key)
                    if isinstance(tid_val, int) and tid_val >= 0:
                        involved_tids.setdefault(tid_val, float(tr.get("nll", 1.0)))

        for rt in anom.metadata.get("top_rare_templates", []):
            if isinstance(rt, dict) and isinstance(rt.get("template_id"), int):
                involved_tids.setdefault(rt["template_id"], float(rt.get("contribution", 1.0)))

        for tid, w in involved_tids.items():
            tpl_nid = make_node_id("template", tid, anom.dataset)
            if tpl_nid not in graph:
                graph.add_node(
                    tpl_nid,
                    node_type="template",
                    dataset=anom.dataset,
                    label=f"E{tid}",
                    template_id=tid,
                )
            _add_or_update_edge(
                graph,
                anom_nid,
                tpl_nid,
                "involves",
                weight=max(float(w), 0.1),
                first_seen=start_iso,
                last_seen=end_iso,
            )

    return graph


def build_graph_from_frames(
    events_by_dataset: dict[str, pl.DataFrame],
    *,
    templates_by_dataset: dict[str, pl.DataFrame] | None = None,
    anomalies: Iterable[Anomaly] | None = None,
) -> nx.MultiDiGraph:
    """Build a knowledge graph directly from in-memory Polars DataFrames (ideal for tests & notebooks)."""
    graph = nx.MultiDiGraph()
    con = duckdb.connect(":memory:")
    try:
        for ds, ev_df in events_by_dataset.items():
            if templates_by_dataset and ds in templates_by_dataset:
                _add_templates_to_graph(graph, templates_by_dataset[ds], ds)
            if ev_df.is_empty():
                continue
            # Strip any accidental label column before registering
            safe_df = ev_df.drop([c for c in ev_df.columns if c.lower() == "label"])
            view_name = f"events_{ds}"
            con.register(view_name, safe_df.to_arrow())
            _populate_from_duckdb_events(graph, con, view_name, ds)
    finally:
        con.close()

    if anomalies is not None:
        attach_anomalies(graph, anomalies)
    return graph


def _resolve_events_table(processed_dir: Path, dataset: str) -> Path | None:
    candidates = [
        processed_dir / "events" / f"dataset={dataset}" / "events.parquet",
        processed_dir / "events" / f"dataset={dataset}",
        processed_dir / dataset / "events.parquet",
        processed_dir / f"events_{dataset}.parquet",
        processed_dir / "events.parquet",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _resolve_templates_table(processed_dir: Path, dataset: str) -> Path | None:
    candidates = [
        processed_dir / "templates" / f"dataset={dataset}" / "templates.parquet",
        processed_dir / "templates" / f"dataset={dataset}",
        processed_dir / dataset / "templates.parquet",
        processed_dir / f"templates_{dataset}.parquet",
        processed_dir / "templates.parquet",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def build_graph(
    *,
    datasets: Iterable[str] = ("bgl", "openstack"),
    config: LogPulseConfig | None = None,
    store: EvidenceStore | None = None,
    save: bool = True,
) -> nx.MultiDiGraph:
    """Build the Day 1 knowledge graph from processed Parquet files and the evidence store (D1.5)."""
    cfg = config or get_config()
    cfg.ensure_dirs()
    graph = nx.MultiDiGraph()

    con = duckdb.connect(":memory:")
    try:
        for ds in datasets:
            tpl_path = _resolve_templates_table(cfg.processed_dir, ds)
            if tpl_path is not None:
                tpl_df = (
                    pl.concat([pl.read_parquet(f) for f in sorted(tpl_path.glob("*.parquet"))])
                    if tpl_path.is_dir()
                    else pl.read_parquet(tpl_path)
                )
                if "dataset" in tpl_df.columns:
                    tpl_df = tpl_df.filter(pl.col("dataset") == ds)
                _add_templates_to_graph(graph, tpl_df, ds)

            ev_path = _resolve_events_table(cfg.processed_dir, ds)
            if ev_path is not None:
                glob_target = (
                    str(ev_path / "**" / "*.parquet") if ev_path.is_dir() else str(ev_path)
                ).replace("\\", "/")
                _populate_from_duckdb_events(graph, con, f"read_parquet('{glob_target}')", ds)
    finally:
        con.close()

    evidence_store = store or EvidenceStore(cfg.evidence_dir)
    anomalies = evidence_store.list_anomalies()
    if anomalies:
        attach_anomalies(graph, anomalies)

    summary = graph_summary(graph)
    logger.info(
        "Built knowledge graph: %d nodes (%s), %d edges (%s)",
        summary["total_nodes"],
        summary["nodes_by_type"],
        summary["total_edges"],
        summary["edges_by_type"],
    )

    if save:
        save_graph(graph, cfg.graph_path)
    return graph


def graph_summary(graph: nx.MultiDiGraph) -> dict[str, Any]:
    """Return node and edge counts broken down by type."""
    node_counts: Counter[str] = Counter()
    for _, data in graph.nodes(data=True):
        node_counts[str(data.get("node_type", "unknown"))] += 1

    edge_counts: Counter[str] = Counter()
    for _, _, key, data in graph.edges(keys=True, data=True):
        edge_counts[str(data.get("edge_type", key))] += 1

    return {
        "total_nodes": graph.number_of_nodes(),
        "total_edges": graph.number_of_edges(),
        "nodes_by_type": dict(node_counts),
        "edges_by_type": dict(edge_counts),
    }


def save_graph(graph: nx.MultiDiGraph, path: Path | str) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as fh:
        pickle.dump(graph, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return out


def load_graph(path: Path | str) -> nx.MultiDiGraph:
    with Path(path).open("rb") as fh:
        g = pickle.load(fh)
    if not isinstance(g, nx.MultiDiGraph):
        raise TypeError(f"Expected NetworkX MultiDiGraph in {path}, got {type(g)!r}")
    return g
