"""Tests for D1.4.1-4.7: RobustZScore, EWMA, RareTemplate, IForest+SHAP, Markov, Ensemble, Pipeline."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from logpulse.config import LogPulseConfig
from logpulse.detect import (
    EWMA,
    EnsembleRanker,
    IForestWindow,
    MarkovSequence,
    RareTemplate,
    RobustZScore,
    run_detection_pipeline,
)
from logpulse.evidence.models import Anomaly, Attribution, Scope, TimeWindow
from logpulse.evidence.store import EvidenceStore


def _make_window_metrics_df() -> tuple[pl.DataFrame, pl.DataFrame]:
    """Synthetic train (steady baseline) + test (injected spike + gradual drift + tiny window)."""
    rng = np.random.default_rng(42)
    base_ts = datetime(2005, 7, 1, 0, 0, 0, tzinfo=UTC)

    train_rows = []
    for i in range(40):
        train_rows.append(
            {
                "dataset": "bgl",
                "window_start": base_ts + timedelta(minutes=5 * i),
                "window_size": "5m",
                "scope_type": "rack",
                "scope_id": "R23",
                "split": "train",
                "n_events": int(100 + rng.integers(-5, 6)),
                "n_error": int(2 + rng.integers(0, 3)),
                "error_rate": float(0.02 + rng.uniform(-0.004, 0.004)),
                "n_unique_templates": 5,
                "n_new_templates": 0,
                "latency_p50": 0.1,
                "latency_p95": float(0.25 + rng.uniform(-0.02, 0.02)),
                "latency_max": 0.4,
                "http_5xx": 0,
            }
        )

    test_ts = datetime(2005, 6, 4, 0, 0, 0, tzinfo=UTC)
    test_rows = []
    # 5 normal windows
    for i in range(5):
        test_rows.append(
            {
                "dataset": "bgl",
                "window_start": test_ts + timedelta(minutes=5 * i),
                "window_size": "5m",
                "scope_type": "rack",
                "scope_id": "R23",
                "split": "test",
                "n_events": 100,
                "n_error": 2,
                "error_rate": 0.02,
                "n_unique_templates": 5,
                "n_new_templates": 0,
                "latency_p50": 0.1,
                "latency_p95": 0.25,
                "latency_max": 0.4,
                "http_5xx": 0,
            }
        )
    # 1 tiny window with high error_rate (must be ignored by min_events=10!)
    test_rows.append(
        {
            "dataset": "bgl",
            "window_start": test_ts + timedelta(minutes=25),
            "window_size": "5m",
            "scope_type": "rack",
            "scope_id": "R23",
            "split": "test",
            "n_events": 2,
            "n_error": 2,
            "error_rate": 1.0,
            "n_unique_templates": 1,
            "n_new_templates": 0,
            "latency_p50": 0.1,
            "latency_p95": 0.25,
            "latency_max": 0.4,
            "http_5xx": 0,
        }
    )
    # 5 windows of gradual drift in error_rate (0.04 -> 0.08 -> 0.14 -> 0.25 -> 0.45) + sharp spike
    drift_rates = [0.04, 0.08, 0.14, 0.25, 0.45]
    for j, rate in enumerate(drift_rates):
        test_rows.append(
            {
                "dataset": "bgl",
                "window_start": test_ts + timedelta(minutes=30 + 5 * j),
                "window_size": "5m",
                "scope_type": "rack",
                "scope_id": "R23",
                "split": "test",
                "n_events": 120 if j < 4 else 600,
                "n_error": int(rate * (120 if j < 4 else 600)),
                "error_rate": rate,
                "n_unique_templates": 8,
                "n_new_templates": 0 if j < 4 else 6,
                "latency_p50": 0.1,
                "latency_p95": 0.25 if j < 4 else 1.8,
                "latency_max": 2.0,
                "http_5xx": 0,
            }
        )

    return pl.DataFrame(train_rows), pl.DataFrame(test_rows)


def test_robust_zscore_flags_spikes_and_respects_min_support() -> None:
    train_df, test_df = _make_window_metrics_df()
    det = RobustZScore(threshold=4.0, min_events=10).fit(train_df)
    items = det.score(test_df)
    anoms = det.to_evidence(items, only_anomalies=True)

    # Tiny window at +25m must NOT be flagged
    tiny_ts = datetime(2005, 6, 4, 0, 25, 0, tzinfo=UTC)
    assert all(a.window.start != tiny_ts for a in anoms)

    # Spike window at +50m must fire on error_rate, volume, latency_p95, and n_new_templates
    spike_ts = datetime(2005, 6, 4, 0, 50, 0, tzinfo=UTC)
    spike_signals = {a.signal for a in anoms if a.window.start == spike_ts}
    assert "error_rate_spike" in spike_signals
    assert "volume_spike" in spike_signals
    assert "latency_p95_spike" in spike_signals
    assert "new_templates_spike" in spike_signals
    assert all(a.attributions and a.attributions[0].baseline is not None for a in anoms)


def test_ewma_detects_gradual_drift_with_start_time() -> None:
    train_df, test_df = _make_window_metrics_df()
    det = EWMA(lam=0.3, control_limit=3.0, min_events=10, min_consecutive=2).fit(train_df)
    items = det.score(test_df)
    anoms = det.to_evidence(items, only_anomalies=True)

    err_drifts = [a for a in anoms if a.signal == "error_rate_drift"]
    assert len(err_drifts) >= 1
    # Drift start must precede or equal the anomaly window start
    for a in err_drifts:
        assert "drift_start" in a.metadata
        drift_start = datetime.fromisoformat(a.metadata["drift_start"])
        assert drift_start <= a.window.start


def test_rare_template_unseen_and_weighted_by_event_class() -> None:
    base_ts = datetime(2005, 7, 1, 0, 0, 0, tzinfo=UTC)
    templates_df = pl.DataFrame(
        {
            "template_id": [1, 2, 3, 99, 100],
            "dataset": ["bgl"] * 5,
            "template": [
                "heartbeat ok",
                "job started",
                "rare info tick",
                "fatal kernel panic on <*>",
                "benign debug msg",
            ],
            "event_class": ["info", "info", "info", "error", "info"],
        }
    )

    # Train: templates 1 and 2 are common, 3 is very rare (1 occurrence vs 1000), 99 & 100 unseen
    train_rows = []
    for i in range(10):
        train_rows.append(
            {
                "window_start": base_ts + timedelta(minutes=5 * i),
                "scope_id": "R23",
                "t1": 100,
                "t2": 50,
                "t3": 1 if i == 0 else 0,
            }
        )
    train_df = pl.DataFrame(train_rows)

    test_ts = datetime(2005, 6, 4, 0, 0, 0, tzinfo=UTC)
    test_df = pl.DataFrame(
        [
            {"window_start": test_ts, "scope_id": "R23", "t1": 90, "t2": 45, "t99": 0, "t100": 0},
            {"window_start": test_ts + timedelta(minutes=5), "scope_id": "R23", "t1": 80, "t2": 40, "t99": 12, "t100": 0},
            {"window_start": test_ts + timedelta(minutes=10), "scope_id": "R23", "t1": 80, "t2": 40, "t99": 0, "t100": 1},
        ]
    )

    det = RareTemplate(frequency_percentile=1.0, threshold=1.5).fit(
        train_df, templates=templates_df, dataset="bgl", scope_type="rack", window_size="5m"
    )
    items = det.score(test_df, dataset="bgl", scope_type="rack", window_size="5m")
    by_start = {it.window.start: it for it in items}

    # Normal window has score 0
    assert by_start[test_ts].score == 0.0
    assert by_start[test_ts].is_anomaly is False

    # Unseen error template t99 scores much higher than unseen info template t100
    err_item = by_start[test_ts + timedelta(minutes=5)]
    info_item = by_start[test_ts + timedelta(minutes=10)]
    assert err_item.is_anomaly is True
    assert err_item.score > info_item.score
    assert err_item.attributions[0].template_id == 99
    assert "fatal kernel panic" in (err_item.attributions[0].description or "")


def test_iforest_window_and_shap_attributions() -> None:
    rng = np.random.default_rng(7)
    base_ts = datetime(2005, 7, 1, 0, 0, 0, tzinfo=UTC)
    templates_df = pl.DataFrame(
        {
            "template_id": [1, 2, 3, 142],
            "dataset": ["bgl"] * 4,
            "template": [
                "normal heartbeat",
                "normal mpi sync",
                "normal checkpoint",
                "ciod: failed to read message prefix",
            ],
            "event_class": ["info", "info", "info", "error"],
        }
    )

    train_rows = []
    for i in range(120):
        t1 = float(0.60 + rng.uniform(-0.03, 0.03))
        t2 = float(0.30 + rng.uniform(-0.02, 0.02))
        t3 = float(0.09 + rng.uniform(-0.01, 0.01))
        t142 = float(rng.uniform(0.0, 0.01))
        train_rows.append(
            {
                "dataset": "bgl",
                "window_start": base_ts + timedelta(minutes=5 * i),
                "window_size": "5m",
                "scope_type": "rack",
                "scope_id": "R23",
                "t1": t1,
                "t2": t2,
                "t3": t3,
                "t142": t142,
                "other": 0.0,
                "error_rate": float(0.01 + rng.uniform(-0.005, 0.005)),
                "n_unique_templates": float(3 + rng.integers(0, 2)),
            }
        )
    train_df = pl.DataFrame(train_rows)

    test_ts = datetime(2005, 6, 4, 0, 20, 0, tzinfo=UTC)
    test_df = pl.DataFrame(
        [
            {
                "dataset": "bgl",
                "window_start": test_ts,
                "window_size": "5m",
                "scope_type": "rack",
                "scope_id": "R23",
                "t1": 0.60,
                "t2": 0.30,
                "t3": 0.10,
                "t142": 0.0,
                "other": 0.0,
                "error_rate": 0.01,
                "n_unique_templates": 3.0,
            },
            {
                "dataset": "bgl",
                "window_start": test_ts + timedelta(minutes=5),
                "window_size": "5m",
                "scope_type": "rack",
                "scope_id": "R23",
                "t1": 0.05,
                "t2": 0.05,
                "t3": 0.0,
                "t142": 0.90,
                "other": 0.0,
                "error_rate": 0.85,
                "n_unique_templates": 12.0,
            },
        ]
    )

    det = IForestWindow(n_estimators=100, threshold_percentile=99.0, random_state=42, shap_top_k=5).fit(
        train_df, templates=templates_df
    )
    items = det.score(test_df)
    assert items[0].is_anomaly is False
    assert items[1].is_anomaly is True
    assert items[1].score > items[0].score

    anoms = det.to_evidence(items, only_anomalies=True)
    assert len(anoms) == 1
    attrs = anoms[0].attributions
    assert len(attrs) == 5
    # All SHAP attributions should have numeric shap values, and t142 / error_rate must be among top drivers
    assert all(a.shap is not None for a in attrs)
    top_features = {a.feature for a in attrs[:3]}
    assert "tpl:E142" in top_features or "error_rate" in top_features
    t142_attrs = [a for a in attrs if a.template_id == 142]
    assert t142_attrs and "ciod: failed to read message prefix" in (t142_attrs[0].description or "")


def test_markov_sequence_ranks_anomalous_openstack_sessions() -> None:
    t0 = datetime(2017, 5, 16, 0, 0, 0, tzinfo=UTC)
    templates_df = pl.DataFrame(
        {
            "template_id": [1, 2, 3, 4, 5, 99],
            "dataset": ["openstack"] * 6,
            "template": [
                "Claiming resources",
                "Creating image",
                "Spawning VM",
                "VM spawned successfully",
                "Instance active",
                "BuildAbortException: failed to spawn",
            ],
            "event_class": ["info", "info", "info", "info", "info", "error"],
        }
    )

    train_rows = [
        {
            "dataset": "openstack",
            "session_id": f"norm-{i}",
            "kind": "instance",
            "split": "normal",
            "start": t0 + timedelta(minutes=i),
            "end": t0 + timedelta(minutes=i, seconds=30),
            "host": "nova-compute:100",
            "instance_id": f"inst-norm-{i}",
            "template_seq": [1, 2, 3, 4, 5],
            "event_ids": [i * 10 + k for k in range(5)],
        }
        for i in range(60)
    ]

    test_rows = [
        {
            "dataset": "openstack",
            "session_id": f"abn-ok-{i}",
            "kind": "instance",
            "split": "abnormal",
            "start": t0 + timedelta(hours=2, minutes=i),
            "end": t0 + timedelta(hours=2, minutes=i, seconds=30),
            "host": "nova-compute:100",
            "instance_id": f"inst-ok-{i}",
            "template_seq": [1, 2, 3, 4, 5],
            "event_ids": [1000 + i * 10 + k for k in range(5)],
        }
        for i in range(20)
    ]
    # Inject 2 faulty instances with unseen/invalid transitions
    test_rows.append(
        {
            "dataset": "openstack",
            "session_id": "abn-fault-1",
            "kind": "instance",
            "split": "abnormal",
            "start": t0 + timedelta(hours=3),
            "end": t0 + timedelta(hours=3, seconds=45),
            "host": "nova-compute:100",
            "instance_id": "inst-fault-1",
            "template_seq": [1, 2, 99, 99, 1],
            "event_ids": [9001, 9002, 9003, 9004, 9005],
        }
    )
    test_rows.append(
        {
            "dataset": "openstack",
            "session_id": "abn-fault-2",
            "kind": "instance",
            "split": "abnormal",
            "start": t0 + timedelta(hours=3, minutes=5),
            "end": t0 + timedelta(hours=3, minutes=6),
            "host": "nova-compute:100",
            "instance_id": "inst-fault-2",
            "template_seq": [1, 5, 3, 1, 99],
            "event_ids": [9101, 9102, 9103, 9104, 9105],
        }
    )

    det = MarkovSequence(smoothing=0.5, low_prob_epsilon=0.05, threshold_percentile=95.0).fit(
        pl.DataFrame(train_rows), templates=templates_df
    )
    items = det.score(pl.DataFrame(test_rows))

    # The 2 injected fault instances must rank #1 and #2
    top2_ids = {items[0].scope.id, items[1].scope.id}
    assert top2_ids == {"inst-fault-1", "inst-fault-2"}
    assert items[0].is_anomaly is True
    assert items[1].is_anomaly is True

    anoms = det.to_evidence(items, only_anomalies=True)
    assert all(a.log_ids for a in anoms)
    assert all(a.attributions for a in anoms)


def test_ensemble_normalises_merges_and_boosts_agreement() -> None:
    t0 = datetime(2005, 6, 4, 0, 20, 0, tzinfo=UTC)
    a_z = Anomaly(
        dataset="bgl",
        detector="robust_zscore",
        scope=Scope(type="rack", id="R23"),
        window=TimeWindow(start=t0, end=t0 + timedelta(minutes=5)),
        score=12.0,
        threshold=4.0,
        signal="error_rate_spike",
        summary="error_rate spiked",
        attributions=[Attribution(feature="error_rate", value=0.6, baseline=0.02)],
        log_ids=[10, 11],
        metric_refs=["bgl/rack/R23/2005-06-04T00:20/5m"],
    )
    a_if = Anomaly(
        dataset="bgl",
        detector="iforest_window",
        scope=Scope(type="rack", id="R23"),
        window=TimeWindow(start=t0 + timedelta(minutes=3), end=t0 + timedelta(minutes=8)),
        score=0.25,
        threshold=0.10,
        signal="template_mix",
        summary="template mix shifted",
        attributions=[Attribution(feature="tpl:E142", value=0.8, baseline=0.01, shap=0.3, template_id=142)],
        log_ids=[11, 12],
        metric_refs=["bgl/rack/R23/2005-06-04T00:23/5m"],
    )
    a_other = Anomaly(
        dataset="bgl",
        detector="robust_zscore",
        scope=Scope(type="rack", id="R99"),
        window=TimeWindow(start=t0 + timedelta(hours=2), end=t0 + timedelta(hours=2, minutes=5)),
        score=5.0,
        threshold=4.0,
        signal="volume_spike",
        summary="volume slight bump",
        attributions=[Attribution(feature="n_events", value=200.0, baseline=100.0)],
        log_ids=[99],
    )

    ranked = EnsembleRanker().rank([a_z, a_if, a_other])
    assert len(ranked) == 2

    top = ranked[0]
    assert top.scope.id == "R23"
    assert top.detector == "ensemble"
    assert set(top.detectors) == {"robust_zscore", "iforest_window"}
    assert top.window.start == t0
    assert top.window.end == t0 + timedelta(minutes=8)
    assert top.log_ids == [10, 11, 12] or set(top.log_ids) == {10, 11, 12}
    assert top.score > ranked[1].score
    assert 0.5 <= top.score <= 1.0


def test_detection_pipeline_end_to_end_contract(tmp_path: Path) -> None:
    """Verify run_detection_pipeline against the exact D1.0-D1.3 processed Parquet contract."""
    cfg = LogPulseConfig(project_root=tmp_path)
    cfg.ensure_dirs()

    train_wm, test_wm = _make_window_metrics_df()
    wm_all = pl.concat([train_wm, test_wm])
    wm_dir = cfg.processed_dir / "window_metrics" / "dataset=bgl"
    wm_dir.mkdir(parents=True, exist_ok=True)
    wm_all.write_parquet(wm_dir / "window_metrics.parquet")

    tpl_dir = cfg.processed_dir / "templates" / "dataset=bgl"
    tpl_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {
            "template_id": [1, 2, 142],
            "dataset": ["bgl", "bgl", "bgl"],
            "template": ["ok msg", "sync msg", "ciod error <*>"],
            "count": [5000, 3000, 100],
            "first_seen": [datetime(2005, 6, 4, tzinfo=UTC)] * 3,
            "last_seen": [datetime(2005, 7, 2, tzinfo=UTC)] * 3,
            "services": [["KERNEL"], ["KERNEL"], ["APP"]],
            "event_class": ["info", "info", "error"],
        }
    ).write_parquet(tpl_dir / "templates.parquet")

    mat_dir = cfg.processed_dir / "matrices" / "dataset=bgl"
    mat_dir.mkdir(parents=True, exist_ok=True)
    counts_rows = []
    props_rows = []
    for row in wm_all.iter_rows(named=True):
        is_spike = row["error_rate"] >= 0.25
        c1, c2, c142 = (10, 5, 100) if is_spike else (70, 30, 0)
        tot = c1 + c2 + c142
        counts_rows.append(
            {
                "window_start": row["window_start"],
                "scope_id": row["scope_id"],
                "split": row["split"],
                "t1": c1,
                "t2": c2,
                "t142": c142,
                "other": 0,
            }
        )
        props_rows.append(
            {
                "window_start": row["window_start"],
                "scope_id": row["scope_id"],
                "split": row["split"],
                "t1": c1 / tot,
                "t2": c2 / tot,
                "t142": c142 / tot,
                "other": 0.0,
            }
        )
    pl.DataFrame(counts_rows).write_parquet(mat_dir / "counts_rack_5m.parquet")
    pl.DataFrame(props_rows).write_parquet(mat_dir / "props_rack_5m.parquet")

    # Sessions
    sess_dir = cfg.processed_dir / "sessions" / "dataset=bgl"
    sess_dir.mkdir(parents=True, exist_ok=True)
    t_tr = datetime(2005, 7, 1, 0, 0, 0, tzinfo=UTC)
    t_te = datetime(2005, 6, 4, 0, 50, 0, tzinfo=UTC)
    sess_rows = [
        {
            "dataset": "bgl",
            "session_id": f"s-tr-{i}",
            "kind": "node_window",
            "split": "train",
            "start": t_tr + timedelta(hours=i),
            "end": t_tr + timedelta(hours=i + 1),
            "host": "R23-M1-N8-I:J18-U11",
            "instance_id": None,
            "template_seq": [1, 2, 1, 2],
            "event_ids": [i * 4 + 1, i * 4 + 2, i * 4 + 3, i * 4 + 4],
        }
        for i in range(25)
    ] + [
        {
            "dataset": "bgl",
            "session_id": "s-te-anom",
            "kind": "node_window",
            "split": "test",
            "start": t_te,
            "end": t_te + timedelta(minutes=5),
            "host": "R23-M1-N8-I:J18-U11",
            "instance_id": None,
            "template_seq": [142, 142, 142, 142],
            "event_ids": [5001, 5002, 5003, 5004],
        }
    ]
    pl.DataFrame(sess_rows).write_parquet(sess_dir / "sessions.parquet")

    store = EvidenceStore(cfg.evidence_dir)
    res = run_detection_pipeline("bgl", config=cfg, store=store, window_size="5m")

    assert set(res.per_detector_scores.keys()) == {
        "robust_zscore",
        "ewma",
        "rare_template",
        "iforest_window",
        "markov_sequence",
    }
    assert len(res.ranked_anomalies) > 0
    assert all(a.anomaly_id.startswith("A-bgl-") for a in res.ranked_anomalies)
    assert res.scores_table_path is not None and res.scores_table_path.exists()
    assert (cfg.models_dir / "iforest_bgl_rack_5m.pkl").exists()
