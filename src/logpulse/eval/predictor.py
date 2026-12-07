"""Failure Predictor evaluation against ground-truth alert bursts (D2.4, PLAN.md).

This module lives under `logpulse.eval` — the ONLY package permitted to read `labels.parquet`.
Computes PR-AUC, ROC-AUC, recall at fixed false-alarm rates (FAR <= 5% and 10%), and
median lead time (first alarm before each distinct ground-truth burst onset) across
horizons H in {15, 30, 60} minutes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from logpulse.config import LogPulseConfig, get_config
from logpulse.detect.base import window_duration
from logpulse.eval.labels import load_labeled_events


@dataclass
class PredictorEvalRow:
    """Evaluation metrics for one `(dataset, scope_type, horizon_minutes, period)` slice."""

    dataset: str
    scope_type: str
    horizon_minutes: int
    period: str  # "test" or "overall"
    n_windows: int
    n_positive_windows: int
    n_alarms: int
    pr_auc: float | None
    roc_auc: float | None
    recall_at_far_5: float | None
    recall_at_far_10: float | None
    alarm_precision: float
    alarm_recall: float
    alarm_f1: float
    alarm_far: float
    n_burst_onsets: int
    n_onsets_warned: int
    onset_early_recall: float
    median_lead_time_min: float | None
    mean_lead_time_min: float | None
    p75_lead_time_min: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "scope_type": self.scope_type,
            "horizon_minutes": self.horizon_minutes,
            "period": self.period,
            "n_windows": self.n_windows,
            "n_positive_windows": self.n_positive_windows,
            "n_alarms": self.n_alarms,
            "pr_auc": round(self.pr_auc, 4) if self.pr_auc is not None else None,
            "roc_auc": round(self.roc_auc, 4) if self.roc_auc is not None else None,
            "recall_at_far_5": round(self.recall_at_far_5, 4) if self.recall_at_far_5 is not None else None,
            "recall_at_far_10": round(self.recall_at_far_10, 4) if self.recall_at_far_10 is not None else None,
            "alarm_precision": round(self.alarm_precision, 4),
            "alarm_recall": round(self.alarm_recall, 4),
            "alarm_f1": round(self.alarm_f1, 4),
            "alarm_far": round(self.alarm_far, 4),
            "n_burst_onsets": self.n_burst_onsets,
            "n_onsets_warned": self.n_onsets_warned,
            "onset_early_recall": round(self.onset_early_recall, 4),
            "median_lead_time_min": round(self.median_lead_time_min, 2) if self.median_lead_time_min is not None else None,
            "mean_lead_time_min": round(self.mean_lead_time_min, 2) if self.mean_lead_time_min is not None else None,
            "p75_lead_time_min": round(self.p75_lead_time_min, 2) if self.p75_lead_time_min is not None else None,
        }


@dataclass
class PredictorEvalReport:
    """Structured Day 2 failure predictor evaluation report."""

    generated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    dataset: str = "bgl"
    window_size: str = "5m"
    min_alerts_per_burst: int = 10
    rows: list[PredictorEvalRow] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "dataset": self.dataset,
            "window_size": self.window_size,
            "min_alerts_per_burst": self.min_alerts_per_burst,
            "rows": [r.to_dict() for r in self.rows],
        }


def _recall_at_max_far(y_true: np.ndarray, y_score: np.ndarray, max_far: float) -> float | None:
    if len(np.unique(y_true)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y_true, y_score)
    valid = fpr <= max_far + 1e-12
    if not np.any(valid):
        return 0.0
    return float(np.max(tpr[valid]))


def _build_gt_burst_windows(
    labeled_events: pl.DataFrame,
    *,
    scope_type: str,
    window_size: str = "5m",
    min_alerts: int = 10,
) -> pl.DataFrame:
    """Aggregate ground-truth labeled events into `(scope_id, window_start, n_alerts, is_gt_burst)`."""
    if labeled_events.is_empty():
        return pl.DataFrame(
            schema={
                "scope_id": pl.Utf8,
                "window_start": pl.Datetime("us", "UTC"),
                "n_alerts": pl.Int64,
                "is_gt_burst": pl.Boolean,
            }
        )

    dur = window_duration(window_size)
    trunc_str = f"{int(dur.total_seconds())}s"
    ev = labeled_events.with_columns(
        pl.col("ts").cast(pl.Datetime("us", "UTC")).dt.truncate(trunc_str).alias("window_start")
    )

    if scope_type == "global":
        ev = ev.with_columns(pl.lit("all").alias("scope_id"))
    elif scope_type == "rack":
        if "rack" not in ev.columns:
            return pl.DataFrame(
                schema={
                    "scope_id": pl.Utf8,
                    "window_start": pl.Datetime("us", "UTC"),
                    "n_alerts": pl.Int64,
                    "is_gt_burst": pl.Boolean,
                }
            )
        ev = ev.filter(pl.col("rack").is_not_null()).with_columns(pl.col("rack").cast(pl.Utf8).alias("scope_id"))
    elif scope_type == "service":
        if "service" not in ev.columns:
            return pl.DataFrame(
                schema={
                    "scope_id": pl.Utf8,
                    "window_start": pl.Datetime("us", "UTC"),
                    "n_alerts": pl.Int64,
                    "is_gt_burst": pl.Boolean,
                }
            )
        ev = ev.filter(pl.col("service").is_not_null()).with_columns(pl.col("service").cast(pl.Utf8).alias("scope_id"))
    else:
        ev = ev.with_columns(pl.lit("all").alias("scope_id"))

    return (
        ev.group_by(["scope_id", "window_start"])
        .agg(pl.col("is_alert").sum().cast(pl.Int64).alias("n_alerts"))
        .with_columns((pl.col("n_alerts") >= min_alerts).alias("is_gt_burst"))
    )


def _compute_gt_targets_and_lead_times(
    pred_slice: pl.DataFrame,
    gt_bursts: pl.DataFrame,
    *,
    horizon_minutes: int,
    burst_gap_minutes: float = 30.0,
) -> tuple[np.ndarray, list[float], int]:
    """Compute future ground-truth burst labels `y_true` and onset lead times (minutes).

    For each scope_id independently:
      - `y_true[i] = 1` iff a ground-truth alert burst occurs on that scope strictly in `(t_i, t_i + H]`.
      - Distinct burst onsets are ground-truth burst windows separated from the previous burst
        window on that scope by `> burst_gap_minutes`.
      - For each onset at `t_onset`, lead time is `(t_onset - first_alarm_ts) / 60` over alarms
        with `t_onset - H <= alarm_ts < t_onset`.
    """
    if pred_slice.is_empty():
        return np.empty(0, dtype=np.int8), [], 0

    df = pred_slice.with_columns(
        pl.col("window_start").cast(pl.Datetime("us", "UTC")),
        pl.col("scope_id").cast(pl.Utf8),
    ).sort(["scope_id", "window_start"])

    # Build lookup of sorted GT burst timestamps per scope_id
    burst_ts_by_scope: dict[str, np.ndarray] = {}
    if not gt_bursts.is_empty():
        only_bursts = gt_bursts.filter(pl.col("is_gt_burst")).sort(["scope_id", "window_start"])
        for (sid,), grp in only_bursts.group_by(["scope_id"], maintain_order=True):
            burst_ts_by_scope[str(sid)] = grp["window_start"].dt.epoch("s").to_numpy().astype(np.float64)

    n = df.height
    y_true = np.zeros(n, dtype=np.int8)
    horizon_sec = float(horizon_minutes) * 60.0
    gap_sec = float(burst_gap_minutes) * 60.0

    scope_ids = df["scope_id"].to_numpy()
    ts_arr = df["window_start"].dt.epoch("s").to_numpy().astype(np.float64)
    alarm_arr = df["is_alarm"].to_numpy().astype(bool)

    change_pts = np.flatnonzero(scope_ids[1:] != scope_ids[:-1]) + 1
    bounds = np.concatenate(([0], change_pts, [n]))

    lead_times: list[float] = []
    n_onsets = 0

    for lo, hi in zip(bounds[:-1], bounds[1:], strict=False):
        sid = str(scope_ids[lo])
        b_ts = burst_ts_by_scope.get(sid)
        if b_ts is None or len(b_ts) == 0:
            continue

        s_ts = ts_arr[lo:hi]
        s_alarms = alarm_arr[lo:hi]
        min_t, max_t = float(s_ts[0]), float(s_ts[-1])

        # 1. Window-level future target y_true in (t_i, t_i + H]
        pos = np.searchsorted(b_ts, s_ts, side="right")
        valid = pos < len(b_ts)
        if np.any(valid):
            vi = np.flatnonzero(valid)
            deltas = b_ts[pos[vi]] - s_ts[vi]
            hit = (deltas > 0.0) & (deltas <= horizon_sec)
            y_true[lo + vi[hit]] = 1

        # 2. Distinct burst onsets inside this period's span
        in_span = b_ts[(b_ts >= min_t) & (b_ts <= max_t + horizon_sec)]
        if len(in_span) == 0:
            continue
        onsets: list[float] = [float(in_span[0])]
        for t_b in in_span[1:]:
            if float(t_b) - onsets[-1] > gap_sec:
                onsets.append(float(t_b))

        alarm_ts = s_ts[s_alarms]
        for t_on in onsets:
            # Only evaluate onsets that have at least one prediction window in [t_on - H, t_on)
            has_pre_window = bool(np.any((s_ts >= t_on - horizon_sec) & (s_ts < t_on)))
            if not has_pre_window:
                continue
            n_onsets += 1
            if len(alarm_ts) == 0:
                continue
            pre_alarms = alarm_ts[(alarm_ts >= t_on - horizon_sec) & (alarm_ts < t_on)]
            if len(pre_alarms) > 0:
                first_alarm = float(pre_alarms[0])
                lead_times.append((t_on - first_alarm) / 60.0)

    return y_true, lead_times, n_onsets


def evaluate_failure_predictor(
    predictions_df: pl.DataFrame,
    labeled_events: pl.DataFrame,
    *,
    dataset: str = "bgl",
    window_size: str = "5m",
    min_alerts_per_burst: int = 10,
    periods: tuple[str, ...] = ("test", "overall"),
) -> PredictorEvalReport:
    """Evaluate `FailurePredictor` forecasts against true alert bursts from `labels.parquet`."""
    report = PredictorEvalReport(
        dataset=dataset,
        window_size=window_size,
        min_alerts_per_burst=min_alerts_per_burst,
    )
    if predictions_df.is_empty() or labeled_events.is_empty():
        return report

    scope_types = sorted(predictions_df["scope_type"].unique().to_list())
    horizons = sorted(int(h) for h in predictions_df["horizon_minutes"].unique().to_list())

    gt_cache: dict[str, pl.DataFrame] = {
        st: _build_gt_burst_windows(
            labeled_events,
            scope_type=st,
            window_size=window_size,
            min_alerts=min_alerts_per_burst,
        )
        for st in scope_types
    }

    for st in scope_types:
        gt_bursts = gt_cache[st]
        for h in horizons:
            sub = predictions_df.filter(
                (pl.col("scope_type") == st) & (pl.col("horizon_minutes") == h)
            ).sort(["scope_id", "window_start"])
            if sub.is_empty():
                continue

            for period in periods:
                if period == "test" and "split" in sub.columns:
                    test_val = "abnormal" if dataset == "openstack" else "test"
                    p_df = sub.filter(pl.col("split") == test_val)
                else:
                    p_df = sub
                if p_df.is_empty():
                    continue

                p_df = p_df.sort(["scope_id", "window_start"])
                y_true, lead_times, n_onsets = _compute_gt_targets_and_lead_times(
                    p_df, gt_bursts, horizon_minutes=h
                )
                probs = p_df["probability"].to_numpy().astype(np.float64)
                alarms = p_df["is_alarm"].to_numpy().astype(bool)

                n_win = len(y_true)
                n_pos = int(y_true.sum())
                n_neg = n_win - n_pos
                n_alarms = int(alarms.sum())

                tp = int(np.sum(alarms & (y_true == 1)))
                fp = int(np.sum(alarms & (y_true == 0)))
                fn = int(np.sum((~alarms) & (y_true == 1)))

                prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
                far = fp / n_neg if n_neg > 0 else 0.0

                has_both = n_pos > 0 and n_neg > 0
                pr_auc = float(average_precision_score(y_true, probs)) if has_both else None
                roc_auc = float(roc_auc_score(y_true, probs)) if has_both else None
                rec_far5 = _recall_at_max_far(y_true, probs, 0.05) if has_both else None
                rec_far10 = _recall_at_max_far(y_true, probs, 0.10) if has_both else None

                onset_rec = len(lead_times) / n_onsets if n_onsets > 0 else 0.0
                med_lt = float(np.median(lead_times)) if lead_times else None
                mean_lt = float(np.mean(lead_times)) if lead_times else None
                p75_lt = float(np.percentile(lead_times, 75)) if lead_times else None

                report.rows.append(
                    PredictorEvalRow(
                        dataset=dataset,
                        scope_type=st,
                        horizon_minutes=h,
                        period=period,
                        n_windows=n_win,
                        n_positive_windows=n_pos,
                        n_alarms=n_alarms,
                        pr_auc=pr_auc,
                        roc_auc=roc_auc,
                        recall_at_far_5=rec_far5,
                        recall_at_far_10=rec_far10,
                        alarm_precision=prec,
                        alarm_recall=rec,
                        alarm_f1=f1,
                        alarm_far=far,
                        n_burst_onsets=n_onsets,
                        n_onsets_warned=len(lead_times),
                        onset_early_recall=onset_rec,
                        median_lead_time_min=med_lt,
                        mean_lead_time_min=mean_lt,
                        p75_lead_time_min=p75_lt,
                    )
                )

    return report


def render_predictor_eval_markdown(report: PredictorEvalReport) -> str:
    """Render `PredictorEvalReport` to Markdown (`artifacts/reports/eval_predictor.md`)."""

    def _f(v: float | None, suffix: str = "") -> str:
        return "n/a" if v is None else f"{v:.4f}{suffix}"

    def _m(v: float | None) -> str:
        return "n/a" if v is None else f"{v:.1f}m"

    lines = [
        f"# LogPulse Failure Predictor Evaluation ({report.dataset.upper()})",
        "",
        f"Generated: `{report.generated_at}`",
        "",
        f"- **Window size:** `{report.window_size}`",
        f"- **Ground-truth burst threshold:** `>= {report.min_alerts_per_burst}` true alert lines in a window (evaluated strictly against `labels.parquet`; training uses zero labels).",
        "",
        "| Scope | Horizon | Period | Windows | GT Pos | PR-AUC | ROC-AUC | Recall@5%FAR | Recall@10%FAR | Onsets Warned | Median Lead Time |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report.rows:
        onsets_str = f"{r.n_onsets_warned}/{r.n_burst_onsets} ({r.onset_early_recall:.0%})"
        lines.append(
            f"| `{r.scope_type}` | {r.horizon_minutes}m | {r.period} | {r.n_windows:,} | "
            f"{r.n_positive_windows:,} | {_f(r.pr_auc)} | {_f(r.roc_auc)} | "
            f"{_f(r.recall_at_far_5)} | {_f(r.recall_at_far_10)} | {onsets_str} | "
            f"{_m(r.median_lead_time_min)} |"
        )
    lines.append("")
    return "\n".join(lines)


def generate_predictor_eval_report(
    *,
    dataset: str = "bgl",
    config: LogPulseConfig | None = None,
    predictions_df: pl.DataFrame | None = None,
    labeled_events: pl.DataFrame | None = None,
    write_files: bool = True,
) -> tuple[PredictorEvalReport, Path | None]:
    """Run failure predictor evaluation against ground-truth labels and persist MD + JSON."""
    cfg = config or get_config()
    cfg.ensure_dirs()

    if predictions_df is None:
        pred_path = cfg.table_path("predictions", dataset)
        predictions_df = pl.read_parquet(pred_path) if pred_path.exists() else pl.DataFrame()

    if labeled_events is None:
        labeled_events = load_labeled_events(
            dataset,
            config=cfg,
            columns=["event_id", "ts", "rack", "service", "split"],
        )

    report = evaluate_failure_predictor(
        predictions_df,
        labeled_events,
        dataset=dataset,
        window_size=cfg.predictor.window_size,
        min_alerts_per_burst=cfg.predictor.eval_alert_burst_min_alerts,
    )

    md_path: Path | None = None
    if write_files:
        md_path = cfg.reports_dir / f"eval_predictor_{dataset}.md"
        json_path = cfg.reports_dir / f"eval_predictor_{dataset}.json"
        md_path.write_text(render_predictor_eval_markdown(report), encoding="utf-8")
        json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    return report, md_path
