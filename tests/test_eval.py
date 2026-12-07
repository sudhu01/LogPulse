"""Tests for D1.6.3-6.4: Label isolation, BGL window P/R/F1 & FATAL baseline, category recall, OpenStack ranking, report."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl

from logpulse.config import LogPulseConfig
from logpulse.detect.markov import MarkovSequence
from logpulse.eval.labels import join_events_with_labels
from logpulse.eval.metrics import (
    FATAL_BASELINE_NAME,
    compute_bgl_category_recall,
    evaluate_bgl_detectors,
    evaluate_openstack_ranking,
)
from logpulse.eval.report import generate_eval_report
from logpulse.evidence.models import Anomaly, Scope, TimeWindow


def test_only_eval_module_references_labels_parquet() -> None:
    """Enforce ARCHITECTURE §1 principle 4: detection/graph/evidence/tools never read labels."""
    import ast

    src_root = Path(__file__).resolve().parents[1] / "src" / "logpulse"
    checked_packages = {"detect", "explain", "graph", "evidence", "tools", "mcp_server", "agents", "api"}
    offenders: list[str] = []
    for py_file in src_root.rglob("*.py"):
        rel = py_file.relative_to(src_root)
        if not rel.parts or rel.parts[0] not in checked_packages:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "eval.labels" in node.module:
                offenders.append(f"{rel}: imports {node.module}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if "labels.parquet" in node.value:
                    offenders.append(f"{rel}: string references labels.parquet")
    assert offenders == [], f"Non-eval modules must never access labels: {offenders}"


def _make_synthetic_bgl_labeled() -> tuple[pl.DataFrame, pl.DataFrame, list[Anomaly]]:
    """Create 2 months of BGL events where non-alert FATALs wreck the FATAL baseline."""
    rows = []
    label_rows = []
    eid = 1

    # June 2005 (test): 12 windows.
    # Windows 0..3: true KERNDTLB / KERNSTOR alert burst (with FATAL)
    # Windows 4..11: normal windows that ALSO contain non-alert FATAL lines (the BGL trap!)
    june_t0 = datetime(2005, 6, 4, 0, 0, 0, tzinfo=UTC)
    for w in range(12):
        ts = june_t0 + timedelta(minutes=5 * w)
        is_burst = w < 4
        for k in range(10):
            level = "FATAL" if (is_burst or k < 3) else "INFO"
            rows.append(
                {
                    "event_id": eid,
                    "dataset": "bgl",
                    "split": "test",
                    "ts": ts + timedelta(seconds=k * 5),
                    "level": level,
                    "service": "KERNEL" if w % 2 == 0 else "APP",
                    "rack": "R23" if is_burst else "R02",
                    "host": "R23-M1-N8-I:J18-U11" if is_burst else "R02-M0-N0-C:J00-U00",
                }
            )
            if is_burst and k < 5:
                label_rows.append({"event_id": eid, "label": "KERNDTLB" if w < 2 else "KERNSTOR"})
            eid += 1

    # July 2005 (train): 10 windows. Window 0 has 1 APPSEV alert; windows 1..9 have non-alert FATALs
    july_t0 = datetime(2005, 7, 10, 0, 0, 0, tzinfo=UTC)
    for w in range(10):
        ts = july_t0 + timedelta(minutes=5 * w)
        is_alert_w = w == 0
        for k in range(10):
            level = "FATAL" if (is_alert_w or k < 2) else "INFO"
            rows.append(
                {
                    "event_id": eid,
                    "dataset": "bgl",
                    "split": "train",
                    "ts": ts + timedelta(seconds=k * 5),
                    "level": level,
                    "service": "APP",
                    "rack": "R10",
                    "host": "R10-M0-N0-C:J00-U00",
                }
            )
            if is_alert_w and k < 4:
                label_rows.append({"event_id": eid, "label": "APPSEV"})
            eid += 1

    events_df = pl.DataFrame(rows)
    labels_df = pl.DataFrame(label_rows)
    labeled = join_events_with_labels(events_df, labels_df)

    # Detector scores: our detector accurately flags the 4 June burst windows + 1 July alert window
    score_rows = []
    for w in range(12):
        ts = june_t0 + timedelta(minutes=5 * w)
        is_burst = w < 4
        score_rows.append(
            {
                "dataset": "bgl",
                "detector": "iforest_window",
                "scope_type": "global",
                "scope_id": "global",
                "window_start": ts,
                "window_end": ts + timedelta(minutes=5),
                "window_size": "5m",
                "score": 0.90 if is_burst else 0.10,
                "threshold": 0.50,
                "is_anomaly": is_burst,
                "signal": "template_mix",
            }
        )
    for w in range(10):
        ts = july_t0 + timedelta(minutes=5 * w)
        is_alert_w = w == 0
        score_rows.append(
            {
                "dataset": "bgl",
                "detector": "iforest_window",
                "scope_type": "global",
                "scope_id": "global",
                "window_start": ts,
                "window_end": ts + timedelta(minutes=5),
                "window_size": "5m",
                "score": 0.85 if is_alert_w else 0.12,
                "threshold": 0.50,
                "is_anomaly": is_alert_w,
                "signal": "template_mix",
            }
        )
    scores_df = pl.DataFrame(score_rows)

    anomalies = [
        Anomaly(
            anomaly_id="A-bgl-000001",
            dataset="bgl",
            detector="iforest_window",
            scope=Scope(type="rack", id="R23"),
            window=TimeWindow(start=june_t0, end=june_t0 + timedelta(minutes=20)),
            score=0.90,
            threshold=0.50,
            signal="template_mix",
            summary="June R23 burst",
        ),
        Anomaly(
            anomaly_id="A-bgl-000002",
            dataset="bgl",
            detector="iforest_window",
            scope=Scope(type="rack", id="R10"),
            window=TimeWindow(start=july_t0, end=july_t0 + timedelta(minutes=5)),
            score=0.85,
            threshold=0.50,
            signal="template_mix",
            summary="July R10 APPSEV",
        ),
    ]
    return labeled, scores_df, anomalies


def test_bgl_eval_beats_fatal_baseline_and_reports_per_month_and_categories() -> None:
    labeled, scores_df, anomalies = _make_synthetic_bgl_labeled()
    overall, monthly, fatal_stats = evaluate_bgl_detectors(
        labeled, scores_df=scores_df, anomalies=anomalies, window_size="5m", scope_type="global"
    )

    by_det = {r.detector: r for r in overall}
    assert FATAL_BASELINE_NAME in by_det
    assert "iforest_window" in by_det

    fatal_row = by_det[FATAL_BASELINE_NAME]
    iforest_row = by_det["iforest_window"]

    # FATAL baseline flags every window -> low precision & lower F1 than our detector
    assert fatal_stats.non_alert_fatal_events > 0
    assert fatal_row.precision < 0.5
    assert iforest_row.f1 > fatal_row.f1
    assert iforest_row.precision == 1.0
    assert iforest_row.recall == 1.0
    assert iforest_row.pr_auc == 1.0

    # Per-month breakdown includes both 2005-06 and 2005-07
    months = {r.period for r in monthly}
    assert months == {"2005-06", "2005-07"}

    # Event-level recall on alert categories
    cat_rows = compute_bgl_category_recall(labeled, anomalies=anomalies, scores_df=scores_df, window_size="5m")
    iforest_cats = {r.category: r for r in cat_rows if r.detector == "iforest_window"}
    assert set(iforest_cats.keys()) == {"KERNDTLB", "KERNSTOR", "APPSEV"}
    assert all(r.recall == 1.0 for r in iforest_cats.values())


def test_openstack_ranking_198_instances_4_positives(tmp_path: Path) -> None:
    """Verify ranking of 4 positive instances among 198 abnormal instances (D1.6.3)."""
    t0 = datetime(2017, 5, 14, 19, 0, 0, tzinfo=UTC)

    train_sessions = pl.DataFrame(
        [
            {
                "dataset": "openstack",
                "session_id": f"train-{i}",
                "kind": "instance",
                "split": "normal",
                "start": t0 + timedelta(minutes=i),
                "end": t0 + timedelta(minutes=i, seconds=20),
                "host": "nova-compute:1",
                "instance_id": f"norm-inst-{i:03d}",
                "template_seq": [1, 2, 3, 4, 5],
                "event_ids": [i * 5 + k for k in range(5)],
            }
            for i in range(100)
        ]
    )

    pos_ids = {f"abn-inst-{i:03d}" for i in (10, 42, 111, 187)}
    abn_sessions = []
    abn_events = []
    abn_labels = []
    eid = 10000
    for i in range(198):
        iid = f"abn-inst-{i:03d}"
        is_pos = iid in pos_ids
        seq = [1, 2, 99, 98, 99] if is_pos else [1, 2, 3, 4, 5]
        ev_ids = list(range(eid, eid + len(seq)))
        for k, _ in enumerate(seq):
            abn_events.append(
                {
                    "event_id": eid + k,
                    "dataset": "openstack",
                    "split": "abnormal",
                    "ts": t0 + timedelta(hours=1, seconds=i * 10 + k),
                    "service": "nova-compute",
                    "instance_id": iid,
                }
            )
            if is_pos:
                abn_labels.append({"event_id": eid + k, "label": "anomalous_instance"})
        eid += len(seq)
        abn_sessions.append(
            {
                "dataset": "openstack",
                "session_id": iid,
                "kind": "instance",
                "split": "abnormal",
                "start": t0 + timedelta(hours=1, seconds=i * 10),
                "end": t0 + timedelta(hours=1, seconds=i * 10 + 5),
                "host": "nova-compute:1",
                "instance_id": iid,
                "template_seq": seq,
                "event_ids": ev_ids,
            }
        )

    markov = MarkovSequence(smoothing=0.5, low_prob_epsilon=0.05).fit(train_sessions)
    scored = markov.score(pl.DataFrame(abn_sessions))
    scores_df = pl.DataFrame(
        [
            {
                "dataset": it.dataset,
                "detector": it.detector,
                "scope_type": it.scope.type,
                "scope_id": it.scope.id,
                "window_start": it.window.start,
                "window_end": it.window.end,
                "window_size": "",
                "score": it.score,
                "threshold": it.threshold,
                "is_anomaly": it.is_anomaly,
                "signal": it.signal,
            }
            for it in scored
        ]
    )

    os_labeled = join_events_with_labels(pl.DataFrame(abn_events), pl.DataFrame(abn_labels))
    ranking = evaluate_openstack_ranking(os_labeled, scores_df=scores_df, detector="markov_sequence")
    assert ranking.n_instances == 198
    assert ranking.n_positives == 4
    assert [r["rank"] for r in ranking.positive_ranks] == [1, 2, 3, 4]
    assert ranking.recall_at_4 == 1.0
    assert ranking.pr_auc == 1.0

    # Generate full eval_day1.md + eval_day1.json report
    bgl_labeled, bgl_scores, bgl_anoms = _make_synthetic_bgl_labeled()
    cfg = LogPulseConfig(project_root=tmp_path)
    report, md_path = generate_eval_report(
        config=cfg,
        bgl_labeled_events=bgl_labeled,
        bgl_scores_df=bgl_scores,
        bgl_anomalies=bgl_anoms,
        openstack_labeled_events=os_labeled,
        openstack_scores_df=scores_df,
        openstack_anomalies=markov.to_evidence(scored, only_anomalies=True),
        write_files=True,
    )
    assert md_path is not None and md_path.exists()
    assert (cfg.reports_dir / "eval_day1.json").exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "baseline_any_fatal" in md_text
    assert "2005-06" in md_text
    assert "KERNDTLB" in md_text
    assert "OpenStack Instance Ranking" in md_text
    assert len(report.openstack_rankings) >= 1
