"""Tests for D1.5: Basic knowledge graph construction, anomaly attachment, and bounded get_subgraph."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl

from logpulse.evidence.models import Anomaly, Attribution, Scope, TimeWindow
from logpulse.graph import (
    build_graph_from_frames,
    get_subgraph,
    graph_summary,
    load_graph,
    make_node_id,
    save_graph,
)


def _build_sample_graph():
    t0 = datetime(2005, 6, 4, 0, 20, 0, tzinfo=UTC)
    bgl_events = pl.DataFrame(
        {
            "event_id": [1, 2, 3, 4],
            "dataset": ["bgl"] * 4,
            "ts": [t0, t0 + timedelta(minutes=1), t0 + timedelta(minutes=2), t0 + timedelta(hours=3)],
            "service": ["APP", "APP", "KERNEL", "KERNEL"],
            "host": [
                "R23-M1-N8-I:J18-U11",
                "R23-M1-N8-I:J18-U11",
                "R23-M1-N8-I:J18-U12",
                "UNKNOWN_LOCATION",
            ],
            "rack": ["R23", "R23", "R23", "NULL"],
            "midplane": ["R23-M1", "R23-M1", "R23-M1", None],
            "nodecard": ["R23-M1-N8", "R23-M1-N8", "R23-M1-N8", None],
            "level": ["ERROR", "ERROR", "INFO", "INFO"],
            "template_id": [142, 142, 10, 10],
        }
    )

    t_os = datetime(2017, 5, 14, 19, 39, 0, tzinfo=UTC)
    os_events = pl.DataFrame(
        {
            "event_id": [101, 102],
            "dataset": ["openstack", "openstack"],
            "ts": [t_os, t_os + timedelta(seconds=15)],
            "service": ["nova-compute", "nova-api"],
            "host": ["nova-compute:2931", "nova-api:25746"],
            "rack": [None, None],
            "midplane": [None, None],
            "nodecard": [None, None],
            "level": ["INFO", "INFO"],
            "template_id": [31, 12],
            "instance_id": ["544fd51c-4db6-4780-b044-29d7f040c8c3", None],
        }
    )

    bgl_templates = pl.DataFrame(
        {
            "template_id": [142, 10],
            "dataset": ["bgl", "bgl"],
            "template": ["ciod: failed to read message prefix", "heartbeat ok"],
            "count": [2, 2],
            "first_seen": [t0, t0],
            "last_seen": [t0 + timedelta(minutes=1), t0 + timedelta(hours=3)],
            "services": [["APP"], ["KERNEL"]],
            "event_class": ["error", "info"],
        }
    )

    anomalies = [
        Anomaly(
            anomaly_id="A-bgl-000112",
            dataset="bgl",
            detector="iforest_window",
            scope=Scope(type="rack", id="R23"),
            window=TimeWindow(start=t0, end=t0 + timedelta(minutes=5)),
            score=0.81,
            threshold=0.5,
            signal="template_mix",
            summary="Template E142 burst on R23",
            attributions=[Attribution(feature="tpl:E142", value=412.0, baseline=11.0, shap=0.34, template_id=142)],
            log_ids=[1, 2],
        ),
        Anomaly(
            anomaly_id="A-os-000007",
            dataset="openstack",
            detector="markov_sequence",
            scope=Scope(type="instance", id="544fd51c-4db6-4780-b044-29d7f040c8c3"),
            window=TimeWindow(start=t_os, end=t_os + timedelta(minutes=2)),
            score=0.91,
            threshold=0.5,
            signal="sequence_transition",
            summary="Unexpected VM transition",
            attributions=[Attribution(feature="transition:E31->E99", value=5.2, baseline=0.005, template_id=31)],
            log_ids=[101],
        ),
    ]

    return build_graph_from_frames(
        {"bgl": bgl_events, "openstack": os_events},
        templates_by_dataset={"bgl": bgl_templates},
        anomalies=anomalies,
    )


def test_graph_structure_edges_and_pickle_roundtrip(tmp_path: Path) -> None:
    g = _build_sample_graph()
    summary = graph_summary(g)

    assert summary["nodes_by_type"]["rack"] == 1
    assert summary["nodes_by_type"]["midplane"] == 1
    assert summary["nodes_by_type"]["nodecard"] == 1
    assert summary["nodes_by_type"]["instance"] == 1
    assert summary["nodes_by_type"]["anomaly"] == 2

    # NULL / UNKNOWN_LOCATION must not create hierarchy nodes
    assert make_node_id("rack", "NULL", "bgl") not in g
    assert make_node_id("node", "UNKNOWN_LOCATION", "bgl") not in g

    # Verify hierarchy contains edges
    rack_nid = make_node_id("rack", "R23", "bgl")
    mid_nid = make_node_id("midplane", "R23-M1", "bgl")
    card_nid = make_node_id("nodecard", "R23-M1-N8", "bgl")
    node_nid = make_node_id("node", "R23-M1-N8-I:J18-U11", "bgl")
    assert g.has_edge(rack_nid, mid_nid, key="contains")
    assert g.has_edge(mid_nid, card_nid, key="contains")
    assert g.has_edge(card_nid, node_nid, key="contains")

    # Verify emits and manages edges
    app_nid = make_node_id("service", "APP", "bgl")
    tpl142_nid = make_node_id("template", 142, "bgl")
    assert g.has_edge(app_nid, tpl142_nid, key="emits")
    assert g[app_nid][tpl142_nid]["emits"]["count"] == 2

    cmp_nid = make_node_id("service", "nova-compute", "openstack")
    inst_nid = make_node_id("instance", "544fd51c-4db6-4780-b044-29d7f040c8c3", "openstack")
    assert g.has_edge(cmp_nid, inst_nid, key="manages")

    # Verify anomaly observed_on & involves edges
    anom_nid = make_node_id("anomaly", "A-bgl-000112")
    assert g.has_edge(anom_nid, rack_nid, key="observed_on")
    assert g.has_edge(anom_nid, tpl142_nid, key="involves")

    # Pickle round-trip
    out = save_graph(g, tmp_path / "graph.pkl")
    loaded = load_graph(out)
    assert loaded.number_of_nodes() == g.number_of_nodes()
    assert loaded.number_of_edges() == g.number_of_edges()


def test_get_subgraph_reachability_filtering_and_max_nodes_cap() -> None:
    g = _build_sample_graph()
    t0 = datetime(2005, 6, 4, 0, 20, 0, tzinfo=UTC)

    # Shorthand entity lookup for rack R23 reaches anomaly A-bgl-000112 and midplane R23-M1
    sub = get_subgraph(g, "R23", hops=1)
    assert sub["found"] is True
    node_ids = {n["id"] for n in sub["nodes"]}
    assert "anomaly:A-bgl-000112" in node_ids
    assert "bgl:midplane:R23-M1" in node_ids

    # Edge-type filter: only `observed_on` from R23
    sub_obs = get_subgraph(g, "R23", hops=1, edge_types=["observed_on"])
    assert all(e["type"] == "observed_on" for e in sub_obs["edges"])
    assert {n["id"] for n in sub_obs["nodes"]} == {"bgl:rack:R23", "anomaly:A-bgl-000112"}

    # Time-window filter excludes anomaly when outside window
    sub_far = get_subgraph(
        g,
        "R23",
        hops=1,
        time_window=(t0 + timedelta(days=5), t0 + timedelta(days=5, hours=1)),
        edge_types=["observed_on"],
    )
    assert {n["id"] for n in sub_far["nodes"]} == {"bgl:rack:R23"}

    # Must be cleanly JSON-serializable
    serialized = json.dumps(sub)
    assert "A-bgl-000112" in serialized

    # Test strict max_nodes=50 cap with ranking by edge weight
    t1 = datetime(2005, 6, 4, 1, 0, 0, tzinfo=UTC)
    big_rows = []
    eid = 1
    for tpl_i in range(1, 81):
        # Higher template IDs get higher weights
        for _ in range(tpl_i):
            big_rows.append(
                {
                    "event_id": eid,
                    "dataset": "bgl",
                    "ts": t1,
                    "service": "KERNEL",
                    "host": "R01-M0-N0-C:J00-U00",
                    "rack": "R01",
                    "midplane": "R01-M0",
                    "nodecard": "R01-M0-N0",
                    "level": "INFO",
                    "template_id": tpl_i,
                }
            )
            eid += 1
    big_g = build_graph_from_frames({"bgl": pl.DataFrame(big_rows)})
    capped = get_subgraph(big_g, "bgl:service:KERNEL", hops=1, max_nodes=50)
    assert len(capped["nodes"]) == 50
    assert capped["truncated"] is True
    assert capped["total_reachable"] == 81  # KERNEL + 80 templates

    # Highest-weight template (t80, weight=80) must be kept; lowest-weight (t1, weight=1) dropped
    kept_ids = {n["id"] for n in capped["nodes"]}
    assert "bgl:template:80" in kept_ids
    assert "bgl:template:1" not in kept_ids
