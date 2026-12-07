"""Day 1 evaluation metrics: BGL window P/R/F1 & PR-AUC, category recall, FATAL baseline, OpenStack ranking (D1.6.3-6.4)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score

from logpulse.detect.base import ensure_utc_datetime, window_duration
from logpulse.evidence.models import Anomaly

FATAL_BASELINE_NAME = "baseline_any_fatal"


@dataclass
class DetectorWindowMetrics:
    """Window-level classification and ranking metrics for one detector on one slice/month."""

    detector: str
    period: str  # "overall", "test", or "YYYY-MM"
    scope_type: str
    window_size: str
    n_windows: int
    n_positive_windows: int
    n_flagged_windows: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    pr_auc: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "detector": self.detector,
            "period": self.period,
            "scope_type": self.scope_type,
            "window_size": self.window_size,
            "n_windows": self.n_windows,
            "n_positive_windows": self.n_positive_windows,
            "n_flagged_windows": self.n_flagged_windows,
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "pr_auc": round(self.pr_auc, 4) if self.pr_auc is not None else None,
        }


@dataclass
class FatalBaselineStats:
    """Summary of the 'severity != alert' phenomenon on BGL (ARCHITECTURE §3, PLAN D1.6.4)."""

    total_events: int
    total_alert_events: int
    total_fatal_events: int
    non_alert_fatal_events: int
    alert_fatal_events: int
    window_metrics_overall: DetectorWindowMetrics | None = None
    window_metrics_by_month: list[DetectorWindowMetrics] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_events": self.total_events,
            "total_alert_events": self.total_alert_events,
            "total_fatal_events": self.total_fatal_events,
            "non_alert_fatal_events": self.non_alert_fatal_events,
            "alert_fatal_events": self.alert_fatal_events,
            "window_metrics_overall": (
                self.window_metrics_overall.to_dict() if self.window_metrics_overall else None
            ),
            "window_metrics_by_month": [m.to_dict() for m in self.window_metrics_by_month],
        }


@dataclass
class CategoryRecallRow:
    """Event-level recall on a BGL alert category."""

    detector: str
    category: str
    n_alert_events: int
    n_recalled_events: int
    recall: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "detector": self.detector,
            "category": self.category,
            "n_alert_events": self.n_alert_events,
            "n_recalled_events": self.n_recalled_events,
            "recall": round(self.recall, 4),
        }


@dataclass
class OpenStackRankingResult:
    """Instance-level anomaly ranking evaluation on OpenStack abnormal split (4 of 198 instances)."""

    detector: str
    n_instances: int
    n_positives: int
    positive_ranks: list[dict[str, Any]]
    recall_at_4: float
    recall_at_5: float
    recall_at_10: float
    recall_at_20: float
    mrr: float
    pr_auc: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "detector": self.detector,
            "n_instances": self.n_instances,
            "n_positives": self.n_positives,
            "positive_ranks": self.positive_ranks,
            "recall_at_4": round(self.recall_at_4, 4),
            "recall_at_5": round(self.recall_at_5, 4),
            "recall_at_10": round(self.recall_at_10, 4),
            "recall_at_20": round(self.recall_at_20, 4),
            "mrr": round(self.mrr, 4),
            "pr_auc": round(self.pr_auc, 4) if self.pr_auc is not None else None,
        }


def _polars_truncate_unit(window_size: str) -> str:
    s = window_size.strip().lower()
    if s in ("1m", "5m", "15m", "1h", "1d"):
        return s
    return s


def build_window_ground_truth(
    labeled_events: pl.DataFrame,
    *,
    window_size: str = "5m",
    scope_type: str = "global",
) -> pl.DataFrame:
    """Aggregate labeled events into ground-truth windows with alert and FATAL flags."""
    if labeled_events.is_empty():
        return pl.DataFrame(
            schema={
                "window_start": pl.Datetime("us", "UTC"),
                "scope_type": pl.Utf8,
                "scope_id": pl.Utf8,
                "month": pl.Utf8,
                "split": pl.Utf8,
                "n_events": pl.Int64,
                "n_alerts": pl.Int64,
                "n_fatal": pl.Int64,
                "has_alert": pl.Boolean,
                "has_fatal": pl.Boolean,
            }
        )

    unit = _polars_truncate_unit(window_size)
    df = labeled_events
    if "is_alert" not in df.columns:
        df = df.with_columns(
            (pl.col("label").is_not_null() & (pl.col("label") != "") & (pl.col("label") != "-")).alias(
                "is_alert"
            )
            if "label" in df.columns
            else pl.lit(False).alias("is_alert")
        )

    scope_expr = (
        pl.lit("global")
        if scope_type == "global"
        else pl.col(scope_type if scope_type in df.columns else "host").cast(pl.Utf8).fill_null("unknown")
    )
    split_expr = pl.col("split").cast(pl.Utf8) if "split" in df.columns else pl.lit("test")
    level_expr = (
        pl.col("level").cast(pl.Utf8).str.to_uppercase() == "FATAL"
        if "level" in df.columns
        else pl.lit(False)
    )

    df = df.with_columns(
        pl.col("ts").dt.truncate(unit).alias("window_start"),
        scope_expr.alias("scope_id"),
        split_expr.alias("_split"),
        level_expr.alias("_is_fatal"),
    )

    gt = (
        df.group_by(["window_start", "scope_id"])
        .agg(
            pl.len().cast(pl.Int64).alias("n_events"),
            pl.col("is_alert").sum().cast(pl.Int64).alias("n_alerts"),
            pl.col("_is_fatal").sum().cast(pl.Int64).alias("n_fatal"),
            pl.col("_split").first().alias("split"),
        )
        .with_columns(
            pl.lit(scope_type).alias("scope_type"),
            pl.col("window_start").dt.strftime("%Y-%m").alias("month"),
            (pl.col("n_alerts") > 0).alias("has_alert"),
            (pl.col("n_fatal") > 0).alias("has_fatal"),
        )
        .sort(["window_start", "scope_id"])
    )
    return gt


def compute_window_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None,
    *,
    detector: str,
    period: str,
    scope_type: str,
    window_size: str,
) -> DetectorWindowMetrics:
    """Compute P/R/F1 and PR-AUC for binary window predictions and continuous scores."""
    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_pred, dtype=bool)

    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    fn = int(np.sum(yt & (~yp)))
    n_pos = int(np.sum(yt))
    n_flag = int(np.sum(yp))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    pr_auc: float | None = None
    if y_score is not None and n_pos > 0 and n_pos < yt.size:
        scores_arr = np.asarray(y_score, dtype=np.float64)
        finite_mask = np.isfinite(scores_arr)
        if np.any(finite_mask):
            min_val = float(np.min(scores_arr[finite_mask])) - 1.0
            scores_clean = np.where(finite_mask, scores_arr, min_val)
            pr_auc = float(average_precision_score(yt.astype(int), scores_clean))

    return DetectorWindowMetrics(
        detector=detector,
        period=period,
        scope_type=scope_type,
        window_size=window_size,
        n_windows=int(yt.size),
        n_positive_windows=n_pos,
        n_flagged_windows=n_flag,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        pr_auc=pr_auc,
    )


def compute_fatal_baseline(
    labeled_events: pl.DataFrame,
    *,
    window_size: str = "5m",
    scope_type: str = "global",
    test_only: bool = False,
) -> FatalBaselineStats:
    """Evaluate the 'flag windows with any FATAL line' baseline (D1.6.4)."""
    if labeled_events.is_empty():
        return FatalBaselineStats(0, 0, 0, 0, 0)

    df = labeled_events
    if "is_alert" not in df.columns:
        df = df.with_columns(
            (pl.col("label").is_not_null() & (pl.col("label") != "") & (pl.col("label") != "-")).alias(
                "is_alert"
            )
            if "label" in df.columns
            else pl.lit(False).alias("is_alert")
        )

    is_fatal = (
        pl.col("level").cast(pl.Utf8).str.to_uppercase() == "FATAL"
        if "level" in df.columns
        else pl.lit(False)
    )
    counts = df.select(
        pl.len().alias("total"),
        pl.col("is_alert").sum().alias("alerts"),
        is_fatal.sum().alias("fatals"),
        (is_fatal & (~pl.col("is_alert"))).sum().alias("non_alert_fatals"),
        (is_fatal & pl.col("is_alert")).sum().alias("alert_fatals"),
    ).row(0, named=True)

    gt = build_window_ground_truth(df, window_size=window_size, scope_type=scope_type)
    if test_only and "split" in gt.columns:
        gt = gt.filter(pl.col("split") == "test")

    if gt.is_empty():
        return FatalBaselineStats(
            total_events=int(counts["total"]),
            total_alert_events=int(counts["alerts"]),
            total_fatal_events=int(counts["fatals"]),
            non_alert_fatal_events=int(counts["non_alert_fatals"]),
            alert_fatal_events=int(counts["alert_fatals"]),
        )

    # Continuous score for PR-AUC = fatal_rate = n_fatal / n_events
    fatal_score = (gt["n_fatal"].cast(pl.Float64) / gt["n_events"].cast(pl.Float64)).to_numpy()
    overall = compute_window_metrics(
        gt["has_alert"].to_numpy(),
        gt["has_fatal"].to_numpy(),
        fatal_score,
        detector=FATAL_BASELINE_NAME,
        period="test" if test_only else "overall",
        scope_type=scope_type,
        window_size=window_size,
    )

    by_month: list[DetectorWindowMetrics] = []
    for month_val in sorted(gt["month"].unique().to_list()):
        sub = gt.filter(pl.col("month") == month_val)
        sub_score = (sub["n_fatal"].cast(pl.Float64) / sub["n_events"].cast(pl.Float64)).to_numpy()
        by_month.append(
            compute_window_metrics(
                sub["has_alert"].to_numpy(),
                sub["has_fatal"].to_numpy(),
                sub_score,
                detector=FATAL_BASELINE_NAME,
                period=str(month_val),
                scope_type=scope_type,
                window_size=window_size,
            )
        )

    return FatalBaselineStats(
        total_events=int(counts["total"]),
        total_alert_events=int(counts["alerts"]),
        total_fatal_events=int(counts["fatals"]),
        non_alert_fatal_events=int(counts["non_alert_fatals"]),
        alert_fatal_events=int(counts["alert_fatals"]),
        window_metrics_overall=overall,
        window_metrics_by_month=by_month,
    )


def _align_scores_to_ground_truth(
    gt: pl.DataFrame,
    scores_df: pl.DataFrame | None,
    anomalies: list[Anomaly] | None,
    *,
    detector: str,
    window_size: str,
    scope_type: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Map detector scores and binary flags onto each row of `gt` `(window_start, scope_id)`."""
    n = gt.height
    y_pred = np.zeros(n, dtype=bool)
    y_score = np.full(n, -np.inf, dtype=np.float64)
    if n == 0:
        return y_pred, y_score

    dur = window_duration(window_size)
    win_keys = [
        (ensure_utc_datetime(r["window_start"]), str(r["scope_id"]))
        for r in gt.select(["window_start", "scope_id"]).iter_rows(named=True)
    ]
    key_to_idx: dict[tuple[datetime, str], int] = {k: i for i, k in enumerate(win_keys)}

    # 1. Exact window match from continuous scores table (if available)
    if scores_df is not None and not scores_df.is_empty():
        sub = scores_df.filter(pl.col("detector") == detector)
        if scope_type != "global":
            # Keep matching scope_type OR global detections (which apply across scopes)
            sub = sub.filter(pl.col("scope_type").is_in([scope_type, "global"]))
        for row in sub.iter_rows(named=True):
            ws = ensure_utc_datetime(row["window_start"])
            sc = float(row["score"])
            flagged = bool(row["is_anomaly"])
            row_st = str(row["scope_type"])
            row_sid = str(row["scope_id"])

            if scope_type == "global":
                # Aggregate any scope's anomaly in this window onto the global window bucket
                # Truncate ws to window_size boundary to align with gt
                epoch_s = int(ws.timestamp())
                step_s = max(int(dur.total_seconds()), 1)
                bucket = datetime.fromtimestamp((epoch_s // step_s) * step_s, tz=UTC)
                idx = key_to_idx.get((bucket, "global"))
                if idx is not None:
                    if sc > y_score[idx]:
                        y_score[idx] = sc
                    if flagged:
                        y_pred[idx] = True
            else:
                if row_st == scope_type:
                    idx = key_to_idx.get((ws, row_sid))
                    if idx is not None:
                        if sc > y_score[idx]:
                            y_score[idx] = sc
                        if flagged:
                            y_pred[idx] = True

    # 2. Overlap projection from Anomaly objects (binary-searched O(N log M))
    if anomalies:
        from bisect import bisect_left

        dur_s = dur.total_seconds()
        # Index sorted window_start timestamps per scope_id (or globally)
        if scope_type == "global":
            gt_starts_s = [ws.timestamp() for ws, _ in win_keys]
            for anom in anomalies:
                if detector != "ensemble" and anom.detector != detector and detector not in anom.detectors:
                    continue
                a_s = anom.window.start.timestamp()
                a_e = anom.window.end.timestamp()
                # Candidate indices: gt_start > a_s - dur_s and gt_start < a_e (or == a_s for point)
                lo = bisect_left(gt_starts_s, a_s - dur_s)
                hi = bisect_left(gt_starts_s, a_e if a_e > a_s else a_s + 1e-9)
                for idx in range(lo, min(hi + 1, n)):
                    gt_s = gt_starts_s[idx]
                    gt_e = gt_s + dur_s
                    overlaps = (gt_s <= a_s < gt_e) if a_s == a_e else (a_s < gt_e and gt_s < a_e)
                    if overlaps:
                        y_pred[idx] = True
                        if anom.score > y_score[idx]:
                            y_score[idx] = float(anom.score)
        else:
            by_sid: dict[str, tuple[list[float], list[int]]] = {}
            for idx, (ws, sid) in enumerate(win_keys):
                if sid not in by_sid:
                    by_sid[sid] = ([], [])
                by_sid[sid][0].append(ws.timestamp())
                by_sid[sid][1].append(idx)

            for anom in anomalies:
                if detector != "ensemble" and anom.detector != detector and detector not in anom.detectors:
                    continue
                a_s = anom.window.start.timestamp()
                a_e = anom.window.end.timestamp()
                target_sids = (
                    [anom.scope.id]
                    if anom.scope.type == scope_type and anom.scope.id in by_sid
                    else (list(by_sid.keys()) if anom.scope.type == "global" else [])
                )
                for sid in target_sids:
                    ts_list, idx_list = by_sid[sid]
                    lo = bisect_left(ts_list, a_s - dur_s)
                    hi = bisect_left(ts_list, a_e if a_e > a_s else a_s + 1e-9)
                    for pos in range(lo, min(hi + 1, len(ts_list))):
                        gt_s = ts_list[pos]
                        gt_e = gt_s + dur_s
                        overlaps = (gt_s <= a_s < gt_e) if a_s == a_e else (a_s < gt_e and gt_s < a_e)
                        if overlaps:
                            idx = idx_list[pos]
                            y_pred[idx] = True
                            if anom.score > y_score[idx]:
                                y_score[idx] = float(anom.score)

    # Replace remaining -inf with a finite floor strictly below observed minimum
    finite = y_score[np.isfinite(y_score)]
    floor_val = (float(np.min(finite)) - 1.0) if finite.size > 0 else 0.0
    y_score = np.where(np.isfinite(y_score), y_score, floor_val)
    return y_pred, y_score


def evaluate_bgl_detectors(
    labeled_events: pl.DataFrame,
    *,
    scores_df: pl.DataFrame | None = None,
    anomalies: list[Anomaly] | None = None,
    window_size: str = "5m",
    scope_type: str = "global",
    test_only: bool = False,
) -> tuple[list[DetectorWindowMetrics], list[DetectorWindowMetrics], FatalBaselineStats]:
    """Evaluate all detectors + ensemble + FATAL baseline on BGL windows (overall + per month)."""
    gt = build_window_ground_truth(labeled_events, window_size=window_size, scope_type=scope_type)
    if test_only and "split" in gt.columns:
        gt = gt.filter(pl.col("split") == "test")

    fatal_stats = compute_fatal_baseline(
        labeled_events, window_size=window_size, scope_type=scope_type, test_only=test_only
    )

    detectors: list[str] = []
    if scores_df is not None and not scores_df.is_empty():
        detectors.extend(sorted(str(d) for d in scores_df["detector"].unique().to_list()))
    if anomalies:
        for a in anomalies:
            if a.detector not in detectors:
                detectors.append(a.detector)
        if "ensemble" not in detectors:
            detectors.append("ensemble")

    overall_rows: list[DetectorWindowMetrics] = []
    monthly_rows: list[DetectorWindowMetrics] = []

    if fatal_stats.window_metrics_overall is not None:
        overall_rows.append(fatal_stats.window_metrics_overall)
    monthly_rows.extend(fatal_stats.window_metrics_by_month)

    if gt.is_empty():
        return overall_rows, monthly_rows, fatal_stats

    y_true_all = gt["has_alert"].to_numpy()
    months_col = gt["month"].to_numpy()
    unique_months = sorted(str(m) for m in gt["month"].unique().to_list())
    period_label = "test" if test_only else "overall"

    for det in detectors:
        y_pred, y_score = _align_scores_to_ground_truth(
            gt,
            scores_df,
            anomalies,
            detector=det,
            window_size=window_size,
            scope_type=scope_type,
        )
        overall_rows.append(
            compute_window_metrics(
                y_true_all,
                y_pred,
                y_score,
                detector=det,
                period=period_label,
                scope_type=scope_type,
                window_size=window_size,
            )
        )
        for m in unique_months:
            mask = months_col == m
            monthly_rows.append(
                compute_window_metrics(
                    y_true_all[mask],
                    y_pred[mask],
                    y_score[mask],
                    detector=det,
                    period=m,
                    scope_type=scope_type,
                    window_size=window_size,
                )
            )

    return overall_rows, monthly_rows, fatal_stats


def compute_bgl_category_recall(
    labeled_events: pl.DataFrame,
    *,
    anomalies: list[Anomaly],
    scores_df: pl.DataFrame | None = None,
    window_size: str = "5m",
) -> list[CategoryRecallRow]:
    """Compute event-level recall on each BGL alert category per detector (D1.6.3)."""
    if labeled_events.is_empty() or "label" not in labeled_events.columns:
        return []

    alerts = labeled_events.filter(
        pl.col("label").is_not_null() & (pl.col("label") != "") & (pl.col("label") != "-")
    )
    if alerts.is_empty():
        return []

    # Build flagged interval index per detector: detector -> list[(start_ts, end_ts, scope_type, scope_id)]
    intervals_by_det: dict[str, list[tuple[float, float, str, str]]] = defaultdict(list)

    for a in anomalies:
        entry = (a.window.start.timestamp(), a.window.end.timestamp(), a.scope.type, a.scope.id)
        intervals_by_det["ensemble"].append(entry)
        for d in a.detectors:
            intervals_by_det[d].append(entry)

    if scores_df is not None and not scores_df.is_empty():
        flagged_df = scores_df.filter(pl.col("is_anomaly"))
        for row in flagged_df.iter_rows(named=True):
            det = str(row["detector"])
            s_ts = ensure_utc_datetime(row["window_start"]).timestamp()
            e_ts = ensure_utc_datetime(row["window_end"]).timestamp()
            intervals_by_det[det].append((s_ts, e_ts, str(row["scope_type"]), str(row["scope_id"])))

    # Add FATAL baseline flagged windows
    unit = _polars_truncate_unit(window_size)
    dur_s = window_duration(window_size).total_seconds()
    if "level" in labeled_events.columns:
        fatal_wins = (
            labeled_events.filter(pl.col("level").cast(pl.Utf8).str.to_uppercase() == "FATAL")
            .select(pl.col("ts").dt.truncate(unit).unique().alias("ws"))
            .to_series()
            .to_list()
        )
        for ws in fatal_wins:
            st = ensure_utc_datetime(ws).timestamp()
            intervals_by_det[FATAL_BASELINE_NAME].append((st, st + dur_s, "global", "global"))

    # Pre-extract alert event fields once
    cols = [c for c in ("ts", "label", "rack", "service", "host") if c in alerts.columns]
    alert_rows = [
        (
            ensure_utc_datetime(r["ts"]).timestamp(),
            str(r["label"]),
            str(r.get("rack") or ""),
            str(r.get("service") or ""),
            str(r.get("host") or ""),
        )
        for r in alerts.select(cols).iter_rows(named=True)
    ]

    # Group alert indices by category
    by_cat: dict[str, list[tuple[float, str, str, str]]] = defaultdict(list)
    for ts_f, cat, rack, svc, host in alert_rows:
        by_cat[cat].append((ts_f, rack, svc, host))

    rows: list[CategoryRecallRow] = []
    for det, intervals in sorted(intervals_by_det.items()):
        # Sort and merge global intervals for fast check; keep scoped intervals in dict
        global_ivs: list[tuple[float, float]] = []
        scoped_ivs: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
        for s_ts, e_ts, st, sid in intervals:
            if st == "global":
                global_ivs.append((s_ts, e_ts))
            else:
                scoped_ivs[(st, sid)].append((s_ts, e_ts))

        global_ivs = _merge_float_intervals(global_ivs)
        for k in list(scoped_ivs.keys()):
            scoped_ivs[k] = _merge_float_intervals(scoped_ivs[k])

        for cat, events_in_cat in sorted(by_cat.items(), key=lambda kv: -len(kv[1])):
            recalled = 0
            for ts_f, rack, svc, host in events_in_cat:
                if _ts_in_intervals(ts_f, global_ivs):
                    recalled += 1
                    continue
                if (
                    (rack and _ts_in_intervals(ts_f, scoped_ivs.get(("rack", rack), [])))
                    or (svc and _ts_in_intervals(ts_f, scoped_ivs.get(("service", svc), [])))
                    or (host and _ts_in_intervals(ts_f, scoped_ivs.get(("host", host), [])))
                    or (host and _ts_in_intervals(ts_f, scoped_ivs.get(("node", host), [])))
                ):
                    recalled += 1
            total = len(events_in_cat)
            rows.append(
                CategoryRecallRow(
                    detector=det,
                    category=cat,
                    n_alert_events=total,
                    n_recalled_events=recalled,
                    recall=recalled / total if total > 0 else 0.0,
                )
            )

    return rows


def _merge_float_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ivs = sorted(intervals)
    merged: list[tuple[float, float]] = [ivs[0]]
    for s, e in ivs[1:]:
        ls, le = merged[-1]
        if s <= le:
            merged[-1] = (ls, max(le, e))
        else:
            merged.append((s, e))
    return merged


def _ts_in_intervals(ts_f: float, merged_intervals: list[tuple[float, float]]) -> bool:
    if not merged_intervals:
        return False
    lo, hi = 0, len(merged_intervals) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        s, e = merged_intervals[mid]
        if s <= ts_f <= e:
            return True
        if ts_f < s:
            hi = mid - 1
        else:
            lo = mid + 1
    return False


def evaluate_openstack_ranking(
    labeled_events: pl.DataFrame,
    *,
    scores_df: pl.DataFrame | None = None,
    anomalies: list[Anomaly] | None = None,
    detector: str = "markov_sequence",
    split_filter: str = "abnormal",
) -> OpenStackRankingResult:
    """Rank OpenStack abnormal instances by detector score and report ranks of the positive instances (D1.6.3)."""
    df = labeled_events
    if "split" in df.columns and split_filter:
        sub = df.filter(pl.col("split") == split_filter)
        if not sub.is_empty():
            df = sub

    if df.is_empty() or "instance_id" not in df.columns:
        return OpenStackRankingResult(detector, 0, 0, [], 0.0, 0.0, 0.0, 0.0, 0.0, None)

    inst_df = df.filter(pl.col("instance_id").is_not_null())
    if "is_alert" not in inst_df.columns:
        inst_df = inst_df.with_columns(
            (pl.col("label").is_not_null() & (pl.col("label") != "") & (pl.col("label") != "-")).alias(
                "is_alert"
            )
            if "label" in inst_df.columns
            else pl.lit(False).alias("is_alert")
        )

    all_instances = sorted(str(x) for x in inst_df["instance_id"].unique().to_list())
    pos_instances = set(
        str(x) for x in inst_df.filter(pl.col("is_alert"))["instance_id"].unique().to_list()
    )

    inst_scores: dict[str, float] = {iid: -np.inf for iid in all_instances}

    if scores_df is not None and not scores_df.is_empty():
        sub_s = scores_df.filter(
            (pl.col("scope_type") == "instance")
            & (
                pl.col("detector") == detector
                if detector != "ensemble"
                else pl.lit(True)
            )
        )
        for row in sub_s.iter_rows(named=True):
            iid = str(row["scope_id"])
            if iid in inst_scores:
                inst_scores[iid] = max(inst_scores[iid], float(row["score"]))

    if anomalies:
        for a in anomalies:
            if a.scope.type != "instance":
                continue
            if detector != "ensemble" and a.detector != detector and detector not in a.detectors:
                continue
            iid = a.scope.id
            if iid in inst_scores:
                inst_scores[iid] = max(inst_scores[iid], float(a.score))

    # Replace -inf with finite floor strictly below observed scores
    finite_scores = [v for v in inst_scores.values() if np.isfinite(v)]
    floor = (min(finite_scores) - 1.0) if finite_scores else 0.0
    scored_pairs = sorted(
        [(iid, v if np.isfinite(v) else floor) for iid, v in inst_scores.items()],
        key=lambda pair: (-pair[1], pair[0]),
    )

    rank_map: dict[str, tuple[int, float]] = {
        iid: (idx + 1, sc) for idx, (iid, sc) in enumerate(scored_pairs)
    }

    pos_ranks = sorted(
        [
            {
                "instance_id": iid,
                "rank": rank_map[iid][0],
                "score": round(rank_map[iid][1], 6),
                "total_instances": len(scored_pairs),
            }
            for iid in pos_instances
            if iid in rank_map
        ],
        key=lambda r: r["rank"],
    )

    n_pos = len(pos_ranks)
    n_inst = len(scored_pairs)

    def _recall_at(k: int) -> float:
        if n_pos == 0:
            return 0.0
        return sum(1 for r in pos_ranks if r["rank"] <= k) / n_pos

    mrr = float(np.mean([1.0 / r["rank"] for r in pos_ranks])) if pos_ranks else 0.0

    pr_auc: float | None = None
    if 0 < n_pos < n_inst:
        y_true = np.array([1 if iid in pos_instances else 0 for iid, _ in scored_pairs], dtype=int)
        y_sc = np.array([sc for _, sc in scored_pairs], dtype=np.float64)
        pr_auc = float(average_precision_score(y_true, y_sc))

    return OpenStackRankingResult(
        detector=detector,
        n_instances=n_inst,
        n_positives=n_pos,
        positive_ranks=pos_ranks,
        recall_at_4=_recall_at(4),
        recall_at_5=_recall_at(5),
        recall_at_10=_recall_at(10),
        recall_at_20=_recall_at(20),
        mrr=mrr,
        pr_auc=pr_auc,
    )
