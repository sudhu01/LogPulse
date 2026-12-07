"""Tests for deterministic prose & store grounding, Prediction/Metric citations, and offline faithfulness eval."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import networkx as nx
import polars as pl
import pytest

from logpulse.agents.events import AgentEvent
from logpulse.agents.trajectory import TrajectoryLogger
from logpulse.config import LogPulseConfig
from logpulse.eval.faithfulness import (
    evaluate_finding_faithfulness,
    evaluate_text_faithfulness,
    evaluate_trajectory_faithfulness,
    generate_faithfulness_eval_report,
)
from logpulse.evidence.grounding import audit_prose_grounding, extract_prose_entities
from logpulse.evidence.models import (
    Anomaly,
    Attribution,
    CitedValue,
    Finding,
    MetricCitation,
    PredictionCitation,
    Scope,
    TimeWindow,
)
from logpulse.evidence.store import EvidenceStore, verify_finding
from logpulse.graph.build import make_node_id
from logpulse.tools.context import ToolContext
from logpulse.tools.findings import record_finding
from logpulse.tools.findings import verify_finding as tool_verify_finding


def _build_fixture_env(tmp_path: Path) -> tuple[LogPulseConfig, duckdb.DuckDBPyConnection, EvidenceStore, nx.MultiDiGraph, datetime]:
    """Create a complete synthetic LogPulse store (events, templates, window_metrics, predictions, evidence, graph)."""
    cfg = LogPulseConfig(
        project_root=tmp_path,
        data_dir=tmp_path / "data",
        artifacts_dir=tmp_path / "artifacts",
        runs_dir=tmp_path / "runs",
    )
    cfg.ensure_dirs()
    t0 = datetime(2005, 6, 4, 0, 20, 0, tzinfo=UTC)

    # 1. events.parquet (BGL + OpenStack)
    bgl_events_dir = cfg.processed_dir / "events" / "dataset=bgl"
    bgl_events_dir.mkdir(parents=True, exist_ok=True)
    bgl_events = pl.DataFrame(
        {
            "event_id": [88213, 88214, 88290, 88300, 88301],
            "dataset": ["bgl"] * 5,
            "ts": [
                t0 + timedelta(seconds=10),
                t0 + timedelta(seconds=30),
                t0 + timedelta(minutes=3),
                t0 + timedelta(minutes=6),
                t0 + timedelta(minutes=7),
            ],
            "service": ["APP", "APP", "APP", "KERNEL", "KERNEL"],
            "host": [
                "R23-M1-N8-I:J18-U11",
                "R23-M1-N8-I:J18-U11",
                "R23-M1-N8-I:J18-U11",
                "R75-M0-N0-C:J00-U00",
                "R75-M0-N0-C:J00-U00",
            ],
            "rack": ["R23", "R23", "R23", "R75", "R75"],
            "midplane": ["R23-M1", "R23-M1", "R23-M1", "R75-M0", "R75-M0"],
            "nodecard": ["R23-M1-N8", "R23-M1-N8", "R23-M1-N8", "R75-M0-N0", "R75-M0-N0"],
            "level": ["ERROR", "ERROR", "ERROR", "FATAL", "INFO"],
            "template_id": [142, 142, 142, 592, 593],
            "instance_id": [None] * 5,
            "message": [
                "ciod: failed to read message prefix",
                "ciod: failed to read message prefix",
                "ciod: failed to read message prefix",
                "rbs signal handler fatal",
                "interrupt stats info",
            ],
        }
    )
    bgl_events.write_parquet(bgl_events_dir / "events.parquet")

    os_inst = "544fd51c-1234-4abc-9def-0123456789ab"
    os_events_dir = cfg.processed_dir / "events" / "dataset=openstack"
    os_events_dir.mkdir(parents=True, exist_ok=True)
    os_t0 = datetime(2017, 5, 14, 20, 0, 0, tzinfo=UTC)
    pl.DataFrame(
        {
            "event_id": [1001, 1002],
            "dataset": ["openstack", "openstack"],
            "ts": [os_t0, os_t0 + timedelta(seconds=30)],
            "service": ["nova-compute", "nova-api"],
            "host": ["nova-compute:12", "nova-api:10"],
            "rack": [None, None],
            "midplane": [None, None],
            "nodecard": [None, None],
            "level": ["ERROR", "INFO"],
            "template_id": [31, 12],
            "instance_id": [os_inst, os_inst],
            "message": ["instance boot failed", "GET /servers 200"],
        }
    ).write_parquet(os_events_dir / "events.parquet")

    # 2. templates.parquet
    bgl_tpl_dir = cfg.processed_dir / "templates" / "dataset=bgl"
    bgl_tpl_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "template_id": [142, 592, 593, 999],
            "dataset": ["bgl"] * 4,
            "template": [
                "ciod: failed to read message prefix",
                "rbs signal handler",
                "interrupt stats",
                "rare unused template on R23",
            ],
            "count": [412, 10, 10, 1],
            "first_seen": [t0] * 4,
            "last_seen": [t0 + timedelta(minutes=10)] * 4,
            "services": [["APP"], ["KERNEL"], ["KERNEL"], ["MMCS"]],
            "level": ["ERROR", "FATAL", "INFO", "INFO"],
            "event_class": ["error", "error", "info", "info"],
        }
    ).write_parquet(bgl_tpl_dir / "templates.parquet")

    os_tpl_dir = cfg.processed_dir / "templates" / "dataset=openstack"
    os_tpl_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "template_id": [31, 12],
            "dataset": ["openstack", "openstack"],
            "template": ["instance boot failed", "GET /servers 200"],
            "count": [5, 100],
            "first_seen": [os_t0, os_t0],
            "last_seen": [os_t0 + timedelta(minutes=5)] * 2,
            "services": [["nova-compute"], ["nova-api"]],
            "level": ["ERROR", "INFO"],
            "event_class": ["error", "info"],
        }
    ).write_parquet(os_tpl_dir / "templates.parquet")

    # 3. window_metrics.parquet
    bgl_wm_dir = cfg.processed_dir / "window_metrics" / "dataset=bgl"
    bgl_wm_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "dataset": ["bgl", "bgl", "bgl"],
            "window_start": [t0, t0 + timedelta(minutes=5), t0],
            "window_size": ["5m", "5m", "5m"],
            "scope_type": ["rack", "rack", "global"],
            "scope_id": ["R23", "R23", "all"],
            "n_events": [412, 633, 5000],
            "n_error": [251, 12, 300],
            "error_rate": [0.6092, 0.019, 0.06],
            "n_unique_templates": [3, 2, 10],
            "n_new_templates": [1, 0, 1],
            "n_events_median": [11.0, 11.0, 100.0],
        }
    ).write_parquet(bgl_wm_dir / "window_metrics.parquet")

    # 4. predictions.parquet
    bgl_pred_dir = cfg.processed_dir / "predictions" / "dataset=bgl"
    bgl_pred_dir.mkdir(parents=True, exist_ok=True)
    drivers_json = json.dumps(
        [
            {"feature": "tpl:E142", "value": 412.0, "baseline": 11.0, "shap": 1.45, "template_id": 142},
            {"feature": "error_rate_ewma", "value": 0.61, "baseline": 0.04, "shap": 0.72},
        ]
    )
    pl.DataFrame(
        {
            "dataset": ["bgl"],
            "scope_type": ["rack"],
            "scope_id": ["R23"],
            "window_start": [t0],
            "window_size": ["5m"],
            "split": ["test"],
            "horizon_minutes": [30],
            "probability": [0.87],
            "threshold": [0.55],
            "is_alarm": [True],
            "risk_level": ["high"],
            "estimated_lead_time_min": [22.5],
            "model_backend": ["lightgbm"],
            "top_drivers_json": [drivers_json],
            "summary": ["High risk on R23"],
            "current_error_rate": [0.61],
            "error_rate_ewma": [0.42],
            "error_rate_slope_1w": [0.15],
            "det_n_flagged": [3],
            "n_affected_racks": [4],
        }
    ).write_parquet(bgl_pred_dir / "predictions.parquet")

    # 5. EvidenceStore
    store = EvidenceStore(cfg.evidence_dir)
    store.add_anomaly(
        Anomaly(
            dataset="bgl",
            detector="iforest_window",
            scope=Scope(type="rack", id="R23"),
            window=TimeWindow(start=t0, end=t0 + timedelta(minutes=5)),
            score=0.81,
            threshold=0.62,
            signal="template_mix",
            summary="Template E142 surged on R23",
            attributions=[
                Attribution(feature="tpl:E142", value=412.0, baseline=11.0, shap=0.34, template_id=142),
                Attribution(feature="error_rate", value=0.61, baseline=0.04, shap=0.12),
            ],
            log_ids=[88213, 88214, 88290],
        )
    )
    store.add_anomaly(
        Anomaly(
            dataset="bgl",
            detector="robust_zscore",
            scope=Scope(type="rack", id="R75"),
            window=TimeWindow(start=t0 + timedelta(minutes=5), end=t0 + timedelta(minutes=10)),
            score=0.95,
            threshold=0.50,
            signal="volume_spike",
            summary="FATAL spike on R75",
            log_ids=[88300, 88301],
        )
    )

    # 6. Minimal knowledge graph
    g = nx.MultiDiGraph()
    rack23 = make_node_id("rack", "R23", "bgl")
    node23 = make_node_id("node", "R23-M1-N8-I:J18-U11", "bgl")
    tpl142 = make_node_id("template", 142, "bgl")
    tpl999 = make_node_id("template", 999, "bgl")
    anom1 = make_node_id("anomaly", "A-bgl-000001")
    g.add_node(rack23, node_type="rack", dataset="bgl", label="R23")
    g.add_node(node23, node_type="node", dataset="bgl", label="R23-M1-N8-I:J18-U11")
    g.add_node(tpl142, node_type="template", dataset="bgl", label="E142", template_id=142)
    g.add_node(tpl999, node_type="template", dataset="bgl", label="E999", template_id=999)
    g.add_node(anom1, node_type="anomaly", dataset="bgl", label="A-bgl-000001")
    g.add_edge(rack23, node23, key="contains", edge_type="contains", weight=1.0)
    g.add_edge(node23, tpl142, key="emits", edge_type="emits", weight=3.0)
    g.add_edge(anom1, rack23, key="observed_on", edge_type="observed_on", weight=1.0)

    from logpulse.store.duck import connect

    con = connect(cfg)
    return cfg, con, store, g, t0


def test_extract_prose_entities_precision_and_recall() -> None:
    text = (
        "Finding F-0001: Anomaly A-bgl-000001 on rack R23 (host R23-M1-N8-I:J18-U11) at "
        "2005-06-04T00:20:00Z emitted templates 592/593 and tpl:E142. Sample lines (88213-88290) "
        "and event_id=88214. OpenStack nova-compute instance 544fd51c-1234-4abc-9def-0123456789ab "
        "had rate 1e5 and 2.5E3 (scientific notation should NOT be extracted as templates)."
    )
    ext = extract_prose_entities(text)
    assert ext.anomaly_ids == ["A-bgl-000001"]
    assert ext.finding_ids == ["F-0001"]
    assert ext.racks == ["R23"]
    assert ext.hosts == ["R23-M1-N8-I:J18-U11"]
    assert ext.midplanes == []  # not double-extracted from full host
    assert ext.nodecards == []
    assert set(ext.template_ids) == {142, 592, 593}  # 1e5 and 2.5E3 excluded!
    assert set(ext.event_ids) == {88213, 88214, 88290}  # 2005 year excluded!
    assert ext.instances == ["544fd51c-1234-4abc-9def-0123456789ab"]
    assert "nova-compute" in ext.services
    assert len(ext.timestamps) == 1
    assert ext.timestamps[0] == datetime(2005, 6, 4, 0, 20, 0, tzinfo=UTC)


def test_prose_grounding_detects_fabricated_entities_and_bad_relations(tmp_path: Path) -> None:
    cfg, con, store, g, t0 = _build_fixture_env(tmp_path)
    try:
        win = TimeWindow(start=t0, end=t0 + timedelta(minutes=10))

        # 1. Clean grounded prose passes all checks
        good_text = (
            "A-bgl-000001 (rack R23, 2005-06-04 00:20-00:25 UTC) shows n_events=412, "
            "followed by 633 events at 00:25 on R23. R23 emitted template E142 (sample lines 88213, 88290). "
            "No FATAL events on R23 in 00:20-00:30."
        )
        res_good = audit_prose_grounding(
            good_text, store=store, con=con, graph=g, dataset="bgl", reference_window=win
        )
        assert res_good.valid is True, res_good.issues
        assert res_good.grounding_score == 1.0
        cats = {c.category for c in res_good.checks}
        assert {"entity_existence", "relational", "sql_negative_claim", "sql_quantitative_claim"} <= cats

        # 2. Fabricated anomaly ID, template ID, rack, event_id, out-of-range timestamp
        bad_entities = (
            "A-bgl-999999 on rack R99 at 2024-01-01T12:00:00Z emitted template E8888 "
            "(event_id=7777777)."
        )
        res_bad = audit_prose_grounding(
            bad_entities, store=store, con=con, graph=g, dataset="bgl", reference_window=win
        )
        assert res_bad.valid is False
        failed = {c.name for c in res_bad.checks if not c.passed}
        assert "prose_anomalies_exist" in failed
        assert "prose_templates_exist" in failed
        assert "prose_events_exist" in failed
        assert "prose_racks_exist" in failed
        assert "prose_timestamps_in_span" in failed

        # 3. Subtle scope conflation + false entity-template relation + contradicted negative claim + wrong metric
        subtle_lies = (
            "A-bgl-000001 on rack R75 had n_events=9999 in 2005-06-04 00:20-00:25 UTC. "
            "R23 emitted template E999 in 00:20-00:25. "
            "No FATAL events on R75 in 00:20-00:30."
        )
        res_subtle = audit_prose_grounding(
            subtle_lies, store=store, con=con, graph=g, dataset="bgl", reference_window=win
        )
        assert res_subtle.valid is False
        failed_subtle = {c.name for c in res_subtle.checks if not c.passed}
        assert "prose_anomaly_scope_matches" in failed_subtle
        assert "prose_entity_template_relations" in failed_subtle
        assert any(name.startswith("sql_negative_claim") for name in failed_subtle)
        assert any(name.startswith("sql_metric_kv_n_events") for name in failed_subtle)

        # 4. Graph-only relational check (when con=None)
        res_graph_only = audit_prose_grounding(
            "R23 emitted template E999.", store=store, con=None, graph=g, dataset="bgl"
        )
        assert res_graph_only.valid is False
        assert any(c.name == "prose_entity_template_relations" and not c.passed for c in res_graph_only.checks)
    finally:
        con.close()


def test_verify_finding_with_prediction_and_metric_citations(tmp_path: Path) -> None:
    cfg, con, store, g, t0 = _build_fixture_env(tmp_path)
    ctx = ToolContext(config=cfg, con=con, evidence_store=store, graph=g)
    try:
        # 1. Valid finding backed by PredictionCitation + MetricCitation (via record_finding & verify_finding tools)
        rec = record_finding(
            agent="predictor",
            title="High 30m failure risk on R23 (p=0.87)",
            claim=(
                "Rack R23 has 0.87 failure probability over 30m (threshold 0.55, risk_level high, "
                "lead time 22.5m), driven by tpl:E142 (SHAP 1.45) with n_events=412 at 2005-06-04 00:20 UTC. "
                "No FATAL events on R23 in 00:20-00:25."
            ),
            severity="high",
            dataset="bgl",
            anomaly_ids=["A-bgl-000001"],
            log_ids=[88213, 88290],
            cited_values=[{"anomaly_id": "A-bgl-000001", "field": "score", "expected": 0.81}],
            prediction_citations=[
                {
                    "dataset": "bgl",
                    "scope_type": "rack",
                    "scope_id": "R23",
                    "window_start": t0.isoformat(),
                    "horizon_minutes": 30,
                    "field": "probability",
                    "expected": 0.87,
                },
                {
                    "dataset": "bgl",
                    "scope_type": "rack",
                    "scope_id": "R23",
                    "window_start": t0.isoformat(),
                    "horizon_minutes": 30,
                    "field": "risk_level",
                    "expected": "high",
                },
                {
                    "dataset": "bgl",
                    "scope_type": "rack",
                    "scope_id": "R23",
                    "window_start": t0.isoformat(),
                    "horizon_minutes": 30,
                    "field": "is_alarm",
                    "expected": True,
                },
                {
                    "dataset": "bgl",
                    "scope_type": "rack",
                    "scope_id": "R23",
                    "window_start": t0.isoformat(),
                    "horizon_minutes": 30,
                    "field": "driver:tpl:E142:shap",
                    "expected": 1.45,
                },
            ],
            metric_citations=[
                {
                    "dataset": "bgl",
                    "scope_type": "rack",
                    "scope_id": "R23",
                    "window_start": t0.isoformat(),
                    "window_size": "5m",
                    "metric": "n_events",
                    "expected": 412.0,
                },
                {
                    "dataset": "bgl",
                    "scope_type": "rack",
                    "scope_id": "R23",
                    "window_start": t0.isoformat(),
                    "window_size": "5m",
                    "metric": "error_rate",
                    "expected": 0.61,
                    "tolerance": 0.02,
                },
            ],
            time_window={"start": t0.isoformat(), "end": (t0 + timedelta(minutes=5)).isoformat()},
            ctx=ctx,
        )
        ver_ok = tool_verify_finding(rec["finding_id"], decision="verified", notes="All checks passed", ctx=ctx)
        assert ver_ok["valid"] is True, ver_ok["issues"]
        assert ver_ok["status"] == "verified"

        # 2. Pure PredictionCitation finding (no anomaly_ids/log_ids) still satisfies has_citations
        pure_pred = Finding(
            agent="predictor",
            title="Forecast only on R23",
            claim="R23 30m probability is 0.87.",
            dataset="bgl",
            prediction_citations=[
                PredictionCitation(
                    dataset="bgl",
                    scope_type="rack",
                    scope_id="R23",
                    window_start=t0,
                    horizon_minutes=30,
                    field="estimated_lead_time_min",
                    expected=22.5,
                )
            ],
            metric_citations=[
                MetricCitation(
                    dataset="bgl",
                    scope_type="rack",
                    scope_id="R23",
                    window_start=t0,
                    window_size="5m",
                    metric="n_events_median",
                    expected=11.0,
                )
            ],
        )
        res_pure = verify_finding(pure_pred, store, con=con, graph=g)
        assert res_pure.valid is True, res_pure.issues

        # 3. Drifted prediction probability & wrong metric -> auto-rejected even if caller passes decision='verified'
        rec_bad = record_finding(
            agent="predictor",
            title="Inflated risk on R23",
            claim="R23 probability is 0.99 and n_events=999.",
            severity="critical",
            dataset="bgl",
            anomaly_ids=["A-bgl-000001"],
            prediction_citations=[
                {
                    "dataset": "bgl",
                    "scope_type": "rack",
                    "scope_id": "R23",
                    "window_start": t0.isoformat(),
                    "horizon_minutes": 30,
                    "field": "probability",
                    "expected": 0.99,
                    "tolerance": 0.02,
                }
            ],
            metric_citations=[
                {
                    "dataset": "bgl",
                    "scope_type": "rack",
                    "scope_id": "R23",
                    "window_start": t0.isoformat(),
                    "window_size": "5m",
                    "metric": "n_events",
                    "expected": 999.0,
                }
            ],
            time_window={"start": t0.isoformat(), "end": (t0 + timedelta(minutes=5)).isoformat()},
            ctx=ctx,
        )
        ver_bad = tool_verify_finding(rec_bad["finding_id"], decision="verified", ctx=ctx)
        assert ver_bad["valid"] is False
        assert ver_bad["status"] == "rejected"
        failed_names = {c["name"] for c in ver_bad["checks"] if not c["passed"]}
        assert "prediction_citations_match" in failed_names
        assert "metric_citations_match" in failed_names
    finally:
        ctx.close()


def test_offline_faithfulness_evaluator_findings_and_trajectories(tmp_path: Path) -> None:
    cfg, con, store, g, t0 = _build_fixture_env(tmp_path)
    try:
        # Store one valid finding and one unfaithful finding
        f_good = store.add_finding(
            Finding(
                agent="explorer",
                title="R23 E142 error burst",
                claim="A-bgl-000001 on rack R23 emitted template E142 with n_events=412. No FATAL events on R23 in 00:20-00:25.",
                dataset="bgl",
                anomaly_ids=["A-bgl-000001"],
                log_ids=[88213, 88290],
                cited_values=[CitedValue(anomaly_id="A-bgl-000001", field="score", expected=0.81)],
                time_window=TimeWindow(start=t0, end=t0 + timedelta(minutes=5)),
                status="verified",
            )
        )
        f_bad = store.add_finding(
            Finding(
                agent="explorer",
                title="Fabricated R75 claim",
                claim="A-bgl-000002 on rack R75 had no FATAL events in 00:20-00:30 and referenced A-bgl-404404.",
                dataset="bgl",
                anomaly_ids=["A-bgl-000002"],
                log_ids=[88300],
                time_window=TimeWindow(start=t0 + timedelta(minutes=5), end=t0 + timedelta(minutes=10)),
                status="verified",
            )
        )

        # Write two trajectories: one grounded real run, one unfaithful run, and one stub run
        tl_good = TrajectoryLogger(cfg.runs_dir, "run-good")
        tl_good.log(
            AgentEvent(
                type="run_started",
                run_id="run-good",
                prompt="Investigate anomaly A-bgl-000001 on rack R23 (2005-06-04 00:20-00:25 UTC)",
            )
        )
        tl_good.log(
            AgentEvent(
                type="text",
                run_id="run-good",
                agent="explorer",
                text="A-bgl-000001 on R23 has template E142 and sample lines 88213, 88290.",
            )
        )
        tl_good.log(
            AgentEvent(
                type="done",
                run_id="run-good",
                result=(
                    "A-bgl-000001 (rack R23, 2005-06-04 00:20-00:25 UTC) shows n_events=412 on template E142 "
                    "with no FATAL events on R23. See F-0001."
                ),
            )
        )

        tl_bad = TrajectoryLogger(cfg.runs_dir, "run-bad")
        tl_bad.log(AgentEvent(type="run_started", run_id="run-bad", prompt="Check BGL anomalies"))
        tl_bad.log(
            AgentEvent(
                type="done",
                run_id="run-bad",
                result="BGL flagged 9999 anomalies including A-bgl-777777 on rack R88.",
            )
        )

        tl_stub = TrajectoryLogger(cfg.runs_dir, "run-stub")
        tl_stub.log(AgentEvent(type="run_started", run_id="run-stub", prompt="Stub check"))
        tl_stub.log(
            AgentEvent(type="tool_call", run_id="run-stub", tool_name="mcp__logpulse__stub_anomalies")
        )
        tl_stub.log(AgentEvent(type="done", run_id="run-stub", result="Stub anomaly A-bgl-999999."))

        # Individual evaluators
        f_good_row = evaluate_finding_faithfulness(f_good, store=store, con=con, graph=g)
        f_bad_row = evaluate_finding_faithfulness(f_bad, store=store, con=con, graph=g)
        assert f_good_row.valid is True, f_good_row.issues
        assert f_bad_row.valid is False

        t_good_row = evaluate_trajectory_faithfulness(
            tl_good.path, store=store, con=con, graph=g, include_intermediate_text=True
        )
        assert t_good_row.valid is True, t_good_row.issues
        assert t_good_row.n_segments == 2  # intermediate explorer text + done result

        seg_text = evaluate_text_faithfulness(
            "OpenStack nova-compute instance 544fd51c-1234-4abc-9def-0123456789ab emitted template E31.",
            store=store,
            con=con,
            dataset="openstack",
        )
        assert seg_text.valid is True, seg_text.issues

        # Full aggregate report + file output
        report, md_path = generate_faithfulness_eval_report(
            config=cfg,
            store=store,
            con=con,
            graph=g,
            write_files=True,
        )
        assert report.n_findings == 2
        assert report.n_findings_valid == 1
        assert report.finding_pass_rate == pytest.approx(0.5)
        assert report.n_trajectories == 2  # excludes stub run from non-stub count
        assert report.n_trajectories_valid == 1
        assert report.n_stub_trajectories == 1
        assert report.overall_faithfulness_score is not None
        assert 0.0 < report.overall_faithfulness_score < 1.0
        assert md_path is not None and md_path.exists()
        assert (cfg.reports_dir / "eval_faithfulness.json").exists()
        md_text = md_path.read_text(encoding="utf-8")
        assert "LogPulse Deterministic Faithfulness Evaluation Report" in md_text
        assert "run-good" in md_text and "run-bad" in md_text
    finally:
        con.close()
