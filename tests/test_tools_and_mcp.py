"""Tests for D1.7: Plain tools, guardrails, no-label-leakage, SDK & stdio MCP servers."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pytest

from logpulse.agents.definitions import ALL_TOOL_NAMES
from logpulse.config import config as default_config
from logpulse.evidence.models import Anomaly, Attribution, Scope, TimeWindow
from logpulse.evidence.store import EvidenceStore
from logpulse.graph import build_graph_from_frames
from logpulse.mcp_server.sdk_server import build_sdk_tools, create_logpulse_mcp_server
from logpulse.mcp_server.stdio_server import create_stdio_mcp_server
from logpulse.tools import (
    ToolContext,
    dataset_overview,
    explain_anomaly,
    get_evidence,
    get_metrics,
    get_subgraph,
    get_templates,
    list_anomalies,
    query_logs,
    record_finding,
    verify_finding,
)


def _assert_no_label_keys(obj: Any, path: str = "$") -> None:
    """Recursively assert that no dict key is a ground-truth label field."""
    forbidden = {"label", "labels", "ground_truth", "alert_label", "is_alert"}
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert str(k).lower() not in forbidden, f"Forbidden key {k!r} found at {path}.{k}"
            _assert_no_label_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _assert_no_label_keys(item, f"{path}[{i}]")


def _make_fixture_context(tmp_path: Path) -> ToolContext:
    t0 = datetime(2005, 6, 4, 0, 20, 0, tzinfo=UTC)
    long_msg = "ciod: failed to read message prefix " + ("X" * 400)

    # 120 events (tests default limit=20 and hard cap=100) + deliberately include a forbidden 'label'
    # column in the synthetic events table to prove tools never leak it even if present.
    events_df = pl.DataFrame(
        {
            "event_id": list(range(1, 121)),
            "dataset": ["bgl"] * 120,
            "split": ["test"] * 120,
            "ts": [t0 + timedelta(seconds=i) for i in range(120)],
            "service": ["APP" if i % 2 == 0 else "KERNEL" for i in range(120)],
            "host": ["R23-M1-N8-I:J18-U11"] * 120,
            "rack": ["R23"] * 120,
            "midplane": ["R23-M1"] * 120,
            "nodecard": ["R23-M1-N8"] * 120,
            "level": ["ERROR" if i % 2 == 0 else "INFO" for i in range(120)],
            "logger": ["RAS"] * 120,
            "message": [long_msg if i == 0 else f"msg {i}" for i in range(120)],
            "template_id": [142 if i % 2 == 0 else 10 for i in range(120)],
            "instance_id": [None] * 120,
            "request_id": [None] * 120,
            "label": ["KERNDTLB"] * 120,
        }
    )

    templates_df = pl.DataFrame(
        {
            "template_id": [142, 10],
            "dataset": ["bgl", "bgl"],
            "template": ["ciod: failed to read message prefix <*>", "heartbeat ok <*>"],
            "count": [60, 60],
            "first_seen": [t0, t0],
            "last_seen": [t0 + timedelta(seconds=118), t0 + timedelta(seconds=119)],
            "services": [["APP"], ["KERNEL"]],
            "level": ["ERROR", "INFO"],
            "event_class": ["error", "info"],
        }
    )

    # 450 window metric points (tests <=200 downsampling + peak spike preservation)
    n_pts = 450
    spike_idx = 225
    wm_df = pl.DataFrame(
        {
            "dataset": ["bgl"] * n_pts,
            "window_start": [t0 + timedelta(minutes=5 * i) for i in range(n_pts)],
            "window_size": ["5m"] * n_pts,
            "scope_type": ["rack"] * n_pts,
            "scope_id": ["R23"] * n_pts,
            "n_events": [100] * n_pts,
            "n_error": [95 if i == spike_idx else 4 for i in range(n_pts)],
            "error_rate": [0.95 if i == spike_idx else 0.04 for i in range(n_pts)],
            "error_rate_median": [0.04] * n_pts,
            "error_rate_mad": [0.01] * n_pts,
        }
    )

    con = duckdb.connect(":memory:")
    con.execute("SET TimeZone = 'UTC'")
    con.register("events", events_df.to_arrow())
    con.register("templates", templates_df.to_arrow())
    con.register("window_metrics", wm_df.to_arrow())

    store = EvidenceStore(tmp_path / "evidence")
    anom = store.add_anomaly(
        Anomaly(
            dataset="bgl",
            detector="iforest_window",
            scope=Scope(type="rack", id="R23"),
            window=TimeWindow(start=t0, end=t0 + timedelta(minutes=5)),
            score=0.88,
            threshold=0.50,
            signal="template_mix",
            summary="Template E142 spiked on rack R23",
            attributions=[
                Attribution(
                    feature="tpl:E142",
                    value=60.0,
                    baseline=5.0,
                    shap=0.37,
                    template_id=142,
                )
            ],
            log_ids=[1, 2, 3],
        )
    )
    graph = build_graph_from_frames(
        {"bgl": events_df},
        templates_by_dataset={"bgl": templates_df},
        anomalies=[anom],
    )
    return ToolContext(con=con, evidence_store=store, graph=graph)


def test_all_ten_tools_and_guardrails(tmp_path: Path) -> None:
    ctx = _make_fixture_context(tmp_path)
    try:
        # 1. dataset_overview
        ov = dataset_overview("bgl", ctx=ctx)
        assert ov["found"] is True
        assert ov["line_count"] == 120
        assert ov["template_count"] == 2
        assert ov["anomaly_count"] == 1
        _assert_no_label_keys(ov)

        # 2. query_logs (default limit 20, hard cap 100, message truncation <=200 chars, no labels)
        q_default = query_logs("bgl", ctx=ctx)
        assert q_default["count"] == 20
        assert len(q_default["events"][0]["message"]) <= 200
        assert q_default["events"][0]["message"].endswith("...")
        _assert_no_label_keys(q_default)

        q_capped = query_logs("bgl", limit=500, ctx=ctx)
        assert q_capped["limit"] == 100
        assert q_capped["count"] == 100
        _assert_no_label_keys(q_capped)

        # 3. get_templates
        tpls = get_templates("bgl", sort="count", event_class="error", ctx=ctx)
        assert tpls["count"] == 1
        assert tpls["templates"][0]["template_id"] == 142
        _assert_no_label_keys(tpls)

        # 4. get_metrics (downsampled to <=200 and preserves peak 0.95 spike!)
        mets = get_metrics("bgl", scope_type="rack", scope_id="R23", metric="error_rate", window="5m", ctx=ctx)
        assert mets["total_points"] == 450
        assert mets["returned_points"] <= 200
        assert mets["downsampled"] is True
        assert max(p["value"] for p in mets["points"]) == pytest.approx(0.95)
        _assert_no_label_keys(mets)

        # 5. list_anomalies
        anoms = list_anomalies("bgl", scope="rack:R23", min_score=0.5, ctx=ctx)
        assert anoms["count"] == 1
        aid = anoms["anomalies"][0]["anomaly_id"]
        assert aid == "A-bgl-000001"
        _assert_no_label_keys(anoms)

        # 6. get_evidence
        ev = get_evidence(aid, n_lines=5, ctx=ctx)
        assert ev["found"] is True
        assert len(ev["sample_logs"]) == 3
        assert len(ev["sample_logs"][0]["message"]) <= 200
        _assert_no_label_keys(ev)

        # 7. explain_anomaly
        exp = explain_anomaly(aid, ctx=ctx)
        assert exp["found"] is True
        assert "E142" in exp["explanation"]
        assert exp["drivers"][0]["shap"] == pytest.approx(0.37)
        assert exp["drivers"][0]["event_class"] == "error"
        _assert_no_label_keys(exp)

        # 8. get_subgraph (no 'label' key on nodes!)
        sub = get_subgraph("R23", hops=1, ctx=ctx)
        assert sub["found"] is True
        assert len(sub["nodes"]) <= 50
        assert any(n["type"] == "anomaly" for n in sub["nodes"])
        _assert_no_label_keys(sub)

        # 9 & 10. record_finding + verify_finding (valid vs fabricated)
        rec_valid = record_finding(
            agent="explorer",
            title="Rack R23 E142 burst",
            claim="Template E142 spiked to 60 events on R23.",
            severity="high",
            dataset="bgl",
            anomaly_ids=[aid],
            log_ids=[1, 2],
            cited_values=[{"anomaly_id": aid, "field": "score", "expected": 0.88}],
            ctx=ctx,
        )
        _assert_no_label_keys(rec_valid)
        v_valid = verify_finding(rec_valid["finding_id"], decision="verified", notes="Citations match.", ctx=ctx)
        assert v_valid["valid"] is True
        assert v_valid["status"] == "verified"
        _assert_no_label_keys(v_valid)

        rec_fake = record_finding(
            agent="explorer",
            title="Fabricated burst",
            claim="Fake anomaly A-bgl-999999 with bogus log 9999999.",
            severity="critical",
            dataset="bgl",
            anomaly_ids=["A-bgl-999999"],
            log_ids=[9999999],
            ctx=ctx,
        )
        # Even if someone tries decision="verified", guardrail forces "rejected"!
        v_fake = verify_finding(rec_fake["finding_id"], decision="verified", ctx=ctx)
        assert v_fake["valid"] is False
        assert v_fake["status"] == "rejected"
        assert len(v_fake["issues"]) >= 2
        _assert_no_label_keys(v_fake)
    finally:
        ctx.close()


@pytest.mark.asyncio
async def test_sdk_and_stdio_mcp_servers_expose_all_ten_tools(tmp_path: Path) -> None:
    ctx = _make_fixture_context(tmp_path)
    try:
        sdk_tools = build_sdk_tools(ctx)
        assert [t.name for t in sdk_tools] == list(ALL_TOOL_NAMES)

        # Execute one SDK tool directly to verify MCP response envelope
        ov_tool = next(t for t in sdk_tools if t.name == "dataset_overview")
        res = await ov_tool.handler({"dataset": "bgl"})
        assert "content" in res and res["content"][0]["type"] == "text"
        parsed = json.loads(res["content"][0]["text"])
        assert parsed["line_count"] == 120
        _assert_no_label_keys(parsed)

        sdk_server = create_logpulse_mcp_server(name="logpulse", ctx=ctx)
        assert sdk_server["type"] == "sdk"
        assert sdk_server["name"] == "logpulse"

        stdio_server = create_stdio_mcp_server(name="logpulse", ctx=ctx)
        listed = await stdio_server.list_tools()
        assert {t.name for t in listed} == set(ALL_TOOL_NAMES)
    finally:
        ctx.close()


@pytest.mark.skipif(
    not (default_config.processed_dir / "events" / "dataset=bgl" / "events.parquet").exists()
    or not default_config.graph_path.exists(),
    reason="Processed real BGL/OpenStack artifacts not present",
)
def test_tools_against_real_bgl_and_openstack_data() -> None:
    ctx = ToolContext(config=default_config)
    try:
        for ds in ("bgl", "openstack"):
            ov = dataset_overview(ds, ctx=ctx)
            assert ov["found"] is True
            assert ov["line_count"] > 0
            assert ov["template_count"] > 0
            assert ov["anomaly_count"] > 0
            _assert_no_label_keys(ov)

            tpls = get_templates(ds, limit=5, ctx=ctx)
            assert tpls["count"] == 5
            _assert_no_label_keys(tpls)

            mets = get_metrics(ds, scope_type="global", metric="error_rate", window="5m", ctx=ctx)
            assert mets["returned_points"] > 0
            assert mets["returned_points"] <= 200
            _assert_no_label_keys(mets)

            anoms = list_anomalies(ds, limit=5, ctx=ctx)
            assert anoms["count"] > 0
            top_id = anoms["anomalies"][0]["anomaly_id"]
            _assert_no_label_keys(anoms)

            ev = get_evidence(top_id, n_lines=5, ctx=ctx)
            assert ev["found"] is True
            _assert_no_label_keys(ev)

            exp = explain_anomaly(top_id, ctx=ctx)
            assert exp["found"] is True
            assert len(exp["explanation"]) > 20
            _assert_no_label_keys(exp)

            sub = get_subgraph(top_id, hops=1, ctx=ctx)
            assert sub["found"] is True
            assert len(sub["nodes"]) <= 50
            _assert_no_label_keys(sub)

            logs = query_logs(ds, limit=5, ctx=ctx)
            assert logs["count"] == 5
            assert all(len(e["message"]) <= 200 for e in logs["events"])
            _assert_no_label_keys(logs)
    finally:
        ctx.close()
