"""Tests for D2.4/D2.5: FailurePredictor, causal features, SHAP drivers, lead-time eval, predict_failure tool, MCP & API."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl
import pytest

from logpulse.api.app import create_app
from logpulse.config import LogPulseConfig
from logpulse.detect.predictor import (
    FailurePredictor,
    attach_horizon_targets,
    build_causal_features,
    run_prediction_pipeline,
)
from logpulse.eval.labels import join_events_with_labels
from logpulse.eval.predictor import evaluate_failure_predictor, render_predictor_eval_markdown
from logpulse.mcp_server.sdk_server import build_sdk_tools
from logpulse.mcp_server.stdio_server import create_stdio_mcp_server
from logpulse.tools import ToolContext, predict_failure


def _assert_no_label_keys(obj: Any, path: str = "$") -> None:
    forbidden = {"label", "labels", "ground_truth", "alert_label", "is_alert"}
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert str(k).lower() not in forbidden, f"Forbidden key {k!r} at {path}.{k}"
            _assert_no_label_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _assert_no_label_keys(item, f"{path}[{i}]")


def _build_synthetic_predictor_workspace(tmp_path: Path) -> tuple[LogPulseConfig, pl.DataFrame]:
    """Create synthetic BGL train + test windows where precursor ramp precedes every burst by 15-25m."""
    cfg = LogPulseConfig(project_root=tmp_path)
    cfg.ensure_dirs()

    rng = np.random.default_rng(7)

    wm_rows: list[dict[str, Any]] = []
    det_rows: list[dict[str, Any]] = []
    count_rows: list[dict[str, Any]] = []
    ev_rows: list[dict[str, Any]] = []
    lbl_rows: list[dict[str, Any]] = []
    eid = 1

    def _add_series(start_dt: datetime, n_windows: int, split: str, burst_indices: set[int]) -> None:
        nonlocal eid
        precursor_indices = {b - k for b in burst_indices for k in (1, 2, 3) if b - k >= 0}
        for i in range(n_windows):
            ws = start_dt + timedelta(minutes=5 * i)
            is_burst = i in burst_indices
            is_pre = (i in precursor_indices) and not is_burst

            if is_burst:
                n_ev = 200
                n_err = 140
                err_rate = 0.70
                n_new = 4
                t142 = 90
                t10 = 110
                z_score = 12.0
                ewma_score = 8.0
                if_score = 0.90
                det_flags = (True, True, True)
            elif is_pre:
                n_ev = 130
                n_err = 18
                err_rate = 0.14
                n_new = 2
                t142 = 25
                t10 = 105
                z_score = 3.2
                ewma_score = 3.5
                if_score = 0.45
                det_flags = (False, True, False)
            else:
                n_ev = int(100 + rng.integers(-5, 6))
                n_err = int(1 + rng.integers(0, 2))
                err_rate = round(n_err / n_ev, 4)
                n_new = 0
                t142 = 0
                t10 = n_ev
                z_score = 0.4
                ewma_score = 0.3
                if_score = 0.05
                det_flags = (False, False, False)

            for st, sid in (("global", "all"), ("rack", "R23")):
                wm_rows.append(
                    {
                        "dataset": "bgl",
                        "window_start": ws,
                        "window_size": "5m",
                        "scope_type": st,
                        "scope_id": sid,
                        "split": split,
                        "n_events": n_ev,
                        "n_error": n_err,
                        "error_rate": err_rate,
                        "n_unique_templates": 5 + n_new,
                        "n_new_templates": n_new,
                        "latency_p50": 0.0,
                        "latency_p95": 0.0,
                        "latency_max": 0.0,
                        "http_5xx": 0,
                        "error_rate_median": 0.015,
                        "error_rate_mad": 0.005,
                        "n_events_median": 100.0,
                        "n_events_mad": 5.0,
                    }
                )
                for det_name, sc, fl in (
                    ("robust_zscore", z_score, det_flags[0]),
                    ("ewma", ewma_score, det_flags[1]),
                    ("iforest_window", if_score, det_flags[2]),
                ):
                    det_rows.append(
                        {
                            "dataset": "bgl",
                            "detector": det_name,
                            "scope_type": st,
                            "scope_id": sid,
                            "window_start": ws,
                            "window_end": ws + timedelta(minutes=5),
                            "window_size": "5m",
                            "score": sc,
                            "threshold": 0.5,
                            "is_anomaly": fl,
                            "signal": "error_rate",
                        }
                    )

            count_rows.append(
                {
                    "window_start": ws,
                    "scope_id": "all",
                    "split": split,
                    "t142": t142,
                    "t10": t10,
                }
            )

            # Synthetic ground-truth events/labels (used ONLY in eval tests!)
            n_alerts = 15 if is_burst else 0
            for k in range(20):
                ev_rows.append(
                    {
                        "event_id": eid,
                        "dataset": "bgl",
                        "split": split,
                        "ts": ws + timedelta(seconds=k * 5),
                        "rack": "R23",
                        "service": "KERNEL",
                    }
                )
                if k < n_alerts:
                    lbl_rows.append({"event_id": eid, "label": "KERNDTLB"})
                eid += 1

    # Train (July 2005): 120 windows with 6 bursts
    _add_series(datetime(2005, 7, 1, 0, 0, tzinfo=UTC), 120, "train", {20, 40, 60, 80, 100, 115})
    # Test (June 2005): 80 windows with 3 bursts
    _add_series(datetime(2005, 6, 4, 0, 0, tzinfo=UTC), 80, "test", {20, 45, 70})

    wm_path = cfg.table_path("window_metrics", "bgl")
    wm_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(wm_rows).write_parquet(wm_path)

    tpl_path = cfg.table_path("templates", "bgl")
    tpl_path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "template_id": [142, 10],
            "dataset": ["bgl", "bgl"],
            "template": ["ciod: failed to read message prefix <*>", "heartbeat ok <*>"],
            "count": [500, 10000],
            "first_seen": [datetime(2005, 6, 4, tzinfo=UTC)] * 2,
            "last_seen": [datetime(2005, 7, 2, tzinfo=UTC)] * 2,
            "services": [["KERNEL"], ["KERNEL"]],
            "level": ["ERROR", "INFO"],
            "event_class": ["error", "info"],
        }
    ).write_parquet(tpl_path)

    mat_dir = cfg.processed_dir / "matrices" / "dataset=bgl"
    mat_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(count_rows).write_parquet(mat_dir / "counts_global_5m.parquet")
    pl.DataFrame(count_rows).with_columns(pl.lit("R23").alias("scope_id")).write_parquet(
        mat_dir / "counts_rack_5m.parquet"
    )

    pl.DataFrame(det_rows).write_parquet(cfg.evidence_dir / "detector_scores_bgl.parquet")

    labeled_events = join_events_with_labels(pl.DataFrame(ev_rows), pl.DataFrame(lbl_rows))
    return cfg, labeled_events


def test_causal_features_have_no_future_leakage(tmp_path: Path) -> None:
    """Mutating windows strictly after t must NOT alter any feature at or before t."""
    cfg, _ = _build_synthetic_predictor_workspace(tmp_path)
    wm = pl.read_parquet(cfg.table_path("window_metrics", "bgl"))
    det = pl.read_parquet(cfg.evidence_dir / "detector_scores_bgl.parquet")
    counts = pl.read_parquet(cfg.processed_dir / "matrices" / "dataset=bgl" / "counts_global_5m.parquet")

    f1, cols = build_causal_features(
        wm,
        dataset="bgl",
        scope_type="global",
        window_size="5m",
        detector_scores_df=det,
        counts_df=counts,
        precursor_template_cols=["t142"],
    )

    # Corrupt future windows (after the 50th window) drastically
    cutoff_ts = f1.sort("window_start")["window_start"][50]
    wm_mut = wm.with_columns(
        pl.when(pl.col("window_start") > cutoff_ts).then(pl.lit(99999.0)).otherwise(pl.col("n_error")).alias("n_error"),
        pl.when(pl.col("window_start") > cutoff_ts).then(pl.lit(0.99)).otherwise(pl.col("error_rate")).alias("error_rate"),
    )
    f2, _ = build_causal_features(
        wm_mut,
        dataset="bgl",
        scope_type="global",
        window_size="5m",
        detector_scores_df=det,
        counts_df=counts,
        precursor_template_cols=["t142"],
    )

    pre1 = f1.filter(pl.col("window_start") <= cutoff_ts).sort("window_start").select(cols).to_numpy()
    pre2 = f2.filter(pl.col("window_start") <= cutoff_ts).sort("window_start").select(cols).to_numpy()
    np.testing.assert_allclose(pre1, pre2, rtol=1e-9, atol=1e-9)

    # Verify horizon targets flag strictly earlier windows in [t_burst - H, t_burst)
    with_targets = attach_horizon_targets(f1, (15, 30))
    assert "target_15m" in with_targets.columns
    assert "target_30m" in with_targets.columns
    assert int(with_targets["target_30m"].sum()) >= int(with_targets["target_15m"].sum()) > 0


@pytest.mark.asyncio
async def test_predictor_pipeline_eval_tool_mcp_and_api(tmp_path: Path) -> None:
    cfg, labeled_events = _build_synthetic_predictor_workspace(tmp_path)

    # 1. Run end-to-end prediction pipeline
    res = run_prediction_pipeline(
        "bgl",
        config=cfg,
        horizons=(15, 30, 60),
        scopes=("global", "rack"),
    )
    assert res.predictions_path is not None and res.predictions_path.exists()
    assert res.summary_path is not None and res.summary_path.exists()
    assert res.n_rows > 0
    assert res.n_alarms > 0
    assert "global_30m" in res.model_paths

    # Round-trip load pickled model
    loaded = FailurePredictor.load(res.model_paths["global_30m"])
    assert loaded.horizon_minutes == 30
    assert loaded.model_backend_ in ("lightgbm", "hist_gbdt")
    assert 142 in loaded.template_lookup_

    # 2. Evaluate against ground-truth alert bursts (PR-AUC + median lead time)
    preds_df = pl.read_parquet(res.predictions_path)
    ev_report = evaluate_failure_predictor(
        preds_df,
        labeled_events,
        dataset="bgl",
        window_size="5m",
        min_alerts_per_burst=10,
    )
    test_global_15 = next(
        r for r in ev_report.rows if r.scope_type == "global" and r.horizon_minutes == 15 and r.period == "test"
    )
    test_global_30 = next(
        r for r in ev_report.rows if r.scope_type == "global" and r.horizon_minutes == 30 and r.period == "test"
    )
    # Precursors span 15m before each burst -> high PR-AUC at H=15m and strong early warning at H=30m
    assert test_global_15.pr_auc is not None and test_global_15.pr_auc > 0.85
    assert test_global_30.pr_auc is not None and test_global_30.pr_auc > 0.55
    assert test_global_30.n_burst_onsets == 3
    assert test_global_30.n_onsets_warned == 3
    assert test_global_30.median_lead_time_min is not None and test_global_30.median_lead_time_min >= 10.0

    md = render_predictor_eval_markdown(ev_report)
    assert "Median Lead Time" in md
    assert "30m" in md

    # 3. Call plain predict_failure tool + verify guardrails & SHAP drivers
    ctx = ToolContext(config=cfg)
    try:
        out = predict_failure("bgl", scope="rack:R23", horizon=30, limit=5, ctx=ctx)
        assert out["found"] is True
        assert out["count"] == 5
        assert out["horizon_minutes"] == 30
        assert out["max_probability"] > 0.5
        top_pred = out["predictions"][0]
        assert top_pred["scope"] == {"type": "rack", "id": "R23"}
        assert top_pred["estimated_lead_time_min"] >= 5.0
        assert len(top_pred["drivers"]) > 0
        assert any(d["shap"] is not None for d in top_pred["drivers"])
        _assert_no_label_keys(out)

        # Hard cap guardrail (limit=500 -> capped at 100)
        capped = predict_failure("bgl", horizon=30, limit=500, ctx=ctx)
        assert capped["limit"] == 100
        assert capped["count"] <= 100
        _assert_no_label_keys(capped)

        # 4. SDK & stdio MCP server exposure
        sdk_tools = build_sdk_tools(ctx)
        pred_sdk_tool = next(t for t in sdk_tools if t.name == "predict_failure")
        mcp_res = await pred_sdk_tool.handler({"dataset": "bgl", "scope": "global", "horizon": 15, "limit": 3})
        parsed = json.loads(mcp_res["content"][0]["text"])
        assert parsed["found"] is True
        assert parsed["horizon_minutes"] == 15
        assert parsed["count"] == 3
        _assert_no_label_keys(parsed)

        stdio_server = create_stdio_mcp_server(name="logpulse", ctx=ctx)
        tool_names = {t.name for t in await stdio_server.list_tools()}
        assert "predict_failure" in tool_names
    finally:
        ctx.close()

    # 5. FastAPI /data/predict/{dataset} endpoint
    from logpulse.tools.context import set_default_context

    api_ctx = ToolContext(config=cfg)
    set_default_context(api_ctx)
    try:
        app = create_app(config=cfg, runs_dir=tmp_path / "runs", use_stub=True)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/data/predict/bgl", params={"scope": "global", "horizon": 30, "limit": 5})
            assert resp.status_code == 200
            body = resp.json()
            assert body["found"] is True
            assert body["count"] == 5
            _assert_no_label_keys(body)
    finally:
        set_default_context(None)
        api_ctx.close()
