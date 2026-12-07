"""Failure Predictor (D2.4, PLAN.md & ARCHITECTURE §5/§7).

Predicts imminent failure/error bursts within horizon H in {15, 30, 60} minutes using
strictly causal features computed exclusively from data at or before window t:
  - error-rate level, lag, slopes, and causal EWMA state
  - event volume, new/unique template counts, and API latency/5xx signals
  - Day 1 detector scores (robust_zscore, ewma, rare_template, iforest_window, markov_sequence)
  - cross-scope blast radius (affected racks/services at window t)
  - causal time since the last operational burst
  - counts of top precursor templates selected strictly on the training split

Uses LightGBM when installed, falling back seamlessly to scikit-learn's histogram-based
GBDT (`HistGradientBoostingClassifier`, LightGBM algorithm) with `shap.TreeExplainer`
drivers mapped back to Drain3 templates.

Strictly never accesses ground-truth evaluation tables; operational burst targets are
derived solely from non-label window metrics and detector consensus signals.
"""

from __future__ import annotations

import json
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import shap
from sklearn.ensemble import HistGradientBoostingClassifier

from logpulse.config import LogPulseConfig, PredictorConfig, get_config
from logpulse.detect.base import window_duration
from logpulse.evidence.models import Attribution

try:  # Optional LightGBM backend (PLAN.md D2.4)
    import lightgbm as _lgb
except ImportError:  # pragma: no cover - optional dependency
    _lgb = None

_TPL_COL_RE = re.compile(r"^t(\d+)$")
_PRECURSOR_COL_RE = re.compile(r"^tpl_t(\d+)$")

_MAX_MINUTES_SINCE_BURST = 7.0 * 24.0 * 60.0  # 10,080 min (7 days cap)

BASE_FEATURE_DESCRIPTIONS: dict[str, str] = {
    "n_events": "Total log volume in current window",
    "n_error": "Error/failure-level event count in current window",
    "error_rate": "Fraction of error events in current window",
    "n_unique_templates": "Distinct Drain3 templates observed in current window",
    "n_new_templates": "Previously unseen templates appearing in current window",
    "latency_p95": "95th-percentile API latency (seconds)",
    "http_5xx": "HTTP 5xx error count in current window",
    "error_rate_lag1": "Error rate in previous window",
    "error_rate_slope_1w": "1-window change in error rate",
    "error_rate_slope_3w": "3-window trend slope in error rate",
    "error_rate_mean_3w": "Trailing 3-window mean error rate",
    "error_rate_max_3w": "Trailing 3-window peak error rate",
    "error_rate_ewma": "Causal EWMA smoothed error rate (alpha=0.3)",
    "n_events_ewma": "Causal EWMA smoothed event volume (alpha=0.3)",
    "n_error_ewma": "Causal EWMA smoothed error count (alpha=0.3)",
    "n_events_slope_1w": "1-window change in event volume",
    "n_events_ratio_3w": "Current event volume relative to trailing 3-window mean",
    "n_error_slope_1w": "1-window change in error count",
    "n_error_sum_3w": "Trailing 3-window cumulative error count",
    "n_new_templates_sum_3w": "Trailing 3-window cumulative new templates",
    "n_unique_templates_slope_1w": "1-window change in template diversity",
    "latency_p95_slope_1w": "1-window change in p95 latency",
    "error_rate_z": "Robust z-score of error rate vs trailing baseline",
    "n_events_z": "Robust z-score of event volume vs trailing baseline",
    "det_robust_zscore": "Max RobustZScore detector score in current window",
    "det_ewma": "Max EWMA drift detector score in current window",
    "det_rare_template": "Max RareTemplate detector score in current window",
    "det_iforest_window": "Max IsolationForest detector score in current window",
    "det_markov_sequence": "Max MarkovSequence detector score in current window",
    "det_n_flagged": "Number of distinct detectors firing in current window",
    "det_n_flagged_3w": "Trailing 3-window sum of firing detectors",
    "det_max_score_3w": "Trailing 3-window peak anomaly score across detectors",
    "n_affected_racks": "Number of racks with errors/anomalies at window t",
    "n_affected_services": "Number of services with errors/anomalies at window t",
    "minutes_since_last_burst": "Minutes elapsed since most recent prior operational burst",
}

CORE_FEATURE_COLUMNS: tuple[str, ...] = tuple(BASE_FEATURE_DESCRIPTIONS.keys())


def risk_tier(probability: float, threshold: float = 0.5) -> str:
    """Map predicted failure probability to a human-readable risk tier."""
    p = float(probability)
    if p >= max(0.80, threshold + 0.25):
        return "critical"
    if p >= threshold:
        return "high"
    if p >= max(0.25, threshold * 0.55):
        return "moderate"
    return "low"


def estimate_lead_time_minutes(probability: float, horizon_minutes: int, threshold: float = 0.5) -> float:
    """Estimate expected time-to-onset (minutes) within the forecast horizon.

    Higher failure probability implies closer imminent onset within the window `(0, H]`,
    bounded cleanly to `[5, H]` minutes.
    """
    h = float(max(5, horizon_minutes))
    p = float(np.clip(probability, 0.0, 1.0))
    if p <= 0.0:
        return h
    # Smooth monotone map: at p=1.0 -> ~5m (imminent); at p=threshold -> ~0.55*H; at low p -> ~H
    frac = max(0.0, min(1.0, (p - 0.1) / 0.9))
    est = h * (1.0 - 0.75 * frac)
    return round(float(max(5.0, min(h, est))), 1)


def _ewma_1d(values: np.ndarray, alpha: float = 0.3) -> np.ndarray:
    """Strictly causal 1D EWMA (depends only on indices <= i)."""
    n = len(values)
    out = np.empty(n, dtype=np.float64)
    if n == 0:
        return out
    state = float(values[0]) if np.isfinite(values[0]) else 0.0
    out[0] = state
    one_minus = 1.0 - alpha
    for i in range(1, n):
        v = float(values[i]) if np.isfinite(values[i]) else state
        state = alpha * v + one_minus * state
        out[i] = state
    return out


def _minutes_since_prior_burst(ts_seconds: np.ndarray, is_burst: np.ndarray) -> np.ndarray:
    """Strictly causal elapsed minutes since the most recent burst at index j < i."""
    n = len(ts_seconds)
    out = np.full(n, _MAX_MINUTES_SINCE_BURST, dtype=np.float64)
    last_burst_sec: float | None = None
    for i in range(n):
        t_i = float(ts_seconds[i])
        if last_burst_sec is not None:
            delta_min = max(0.0, (t_i - last_burst_sec) / 60.0)
            out[i] = min(_MAX_MINUTES_SINCE_BURST, delta_min)
        # Update AFTER recording feature for i so index i never sees itself or future bursts
        if bool(is_burst[i]):
            last_burst_sec = t_i
    return out


def _future_burst_target(
    ts_seconds: np.ndarray,
    is_burst: np.ndarray,
    horizon_minutes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly future-looking horizon targets for window timestamps.

    For each index i:
      - y[i] = 1 iff there exists j > i with 0 < (ts[j] - ts[i]) <= horizon_minutes * 60
        and is_burst[j] == True.
      - next_burst_min[i] = min((ts[j] - ts[i]) / 60.0) over such j, else NaN.
    """
    n = len(ts_seconds)
    y = np.zeros(n, dtype=np.int8)
    next_min = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return y, next_min

    burst_idx = np.flatnonzero(is_burst)
    if len(burst_idx) == 0:
        return y, next_min

    burst_ts = ts_seconds[burst_idx]
    horizon_sec = float(horizon_minutes) * 60.0
    # Vectorized binary search for the first burst strictly AFTER ts_seconds[i]
    pos = np.searchsorted(burst_ts, ts_seconds, side="right")
    valid = pos < len(burst_ts)
    if np.any(valid):
        valid_i = np.flatnonzero(valid)
        deltas = burst_ts[pos[valid_i]] - ts_seconds[valid_i]
        in_horizon = (deltas > 0.0) & (deltas <= horizon_sec)
        hit_i = valid_i[in_horizon]
        y[hit_i] = 1
        next_min[hit_i] = deltas[in_horizon] / 60.0
    return y, next_min


def _pivot_detector_scores(
    detector_scores_df: pl.DataFrame | None,
    scope_type: str,
    window_size: str,
) -> pl.DataFrame:
    """Aggregate per-detector scores to one row per `(scope_id, window_start)`."""
    empty = pl.DataFrame(
        schema={
            "scope_id": pl.Utf8,
            "window_start": pl.Datetime("us", "UTC"),
            "det_robust_zscore": pl.Float64,
            "det_ewma": pl.Float64,
            "det_rare_template": pl.Float64,
            "det_iforest_window": pl.Float64,
            "det_markov_sequence": pl.Float64,
            "det_n_flagged": pl.Int32,
            "det_iforest_flagged": pl.Boolean,
        }
    )
    if detector_scores_df is None or detector_scores_df.is_empty():
        return empty

    df = detector_scores_df.filter(pl.col("scope_type") == scope_type)
    if "window_size" in df.columns:
        df = df.filter((pl.col("window_size") == window_size) | (pl.col("window_size") == ""))
    if df.is_empty():
        return empty

    # Normalize timestamp dtype to Datetime("us", "UTC") and align to window_start
    dur = window_duration(window_size)
    df = df.with_columns(
        pl.col("window_start").cast(pl.Datetime("us", "UTC")).dt.truncate(f"{int(dur.total_seconds())}s").alias("window_start"),
        pl.col("scope_id").cast(pl.Utf8),
    )

    agg = df.group_by(["scope_id", "window_start"]).agg(
        pl.col("score").filter(pl.col("detector") == "robust_zscore").max().fill_null(0.0).alias("det_robust_zscore"),
        pl.col("score").filter(pl.col("detector") == "ewma").max().fill_null(0.0).alias("det_ewma"),
        pl.col("score").filter(pl.col("detector") == "rare_template").max().fill_null(0.0).alias("det_rare_template"),
        pl.col("score").filter(pl.col("detector") == "iforest_window").max().fill_null(0.0).alias("det_iforest_window"),
        pl.col("score").filter(pl.col("detector") == "markov_sequence").max().fill_null(0.0).alias("det_markov_sequence"),
        pl.col("detector").filter(pl.col("is_anomaly")).n_unique().cast(pl.Int32).alias("det_n_flagged"),
        pl.col("is_anomaly").filter(pl.col("detector") == "iforest_window").any().fill_null(False).alias("det_iforest_flagged"),
    )
    return agg


def _compute_blast_radius(
    window_metrics_df: pl.DataFrame,
    window_size: str,
) -> pl.DataFrame:
    """Compute cross-scope blast radius (`n_affected_racks`, `n_affected_services`) at each window t."""
    wm = window_metrics_df
    if "window_size" in wm.columns:
        wm = wm.filter(pl.col("window_size") == window_size)
    if wm.is_empty():
        return pl.DataFrame(
            schema={
                "window_start": pl.Datetime("us", "UTC"),
                "n_affected_racks": pl.Int32,
                "n_affected_services": pl.Int32,
            }
        )

    wm = wm.with_columns(pl.col("window_start").cast(pl.Datetime("us", "UTC")))
    affected_expr = (pl.col("n_error").fill_null(0) > 0) | (pl.col("n_new_templates").fill_null(0) > 0)

    racks = (
        wm.filter((pl.col("scope_type") == "rack") & affected_expr)
        .group_by("window_start")
        .agg(pl.col("scope_id").n_unique().cast(pl.Int32).alias("n_affected_racks"))
    )
    services = (
        wm.filter((pl.col("scope_type") == "service") & affected_expr)
        .group_by("window_start")
        .agg(pl.col("scope_id").n_unique().cast(pl.Int32).alias("n_affected_services"))
    )
    all_ts = wm.select("window_start").unique()
    return (
        all_ts.join(racks, on="window_start", how="left")
        .join(services, on="window_start", how="left")
        .with_columns(
            pl.col("n_affected_racks").fill_null(0),
            pl.col("n_affected_services").fill_null(0),
        )
    )


def mark_operational_bursts(
    df: pl.DataFrame,
    *,
    min_detectors: int = 2,
    min_errors: int = 10,
    min_error_rate: float = 0.15,
) -> pl.DataFrame:
    """Flag non-label operational failure bursts purely from window metrics and detector consensus.

    A window is marked as an operational failure burst when:
      - IsolationForest flagged the window AND error volume/rate is elevated, OR
      - At least `min_detectors` distinct detectors fired AND (errors >= `min_errors` OR HTTP 5xx > 0 OR elevated latency), OR
      - Severe sustained error surge (`n_error >= 5 * min_errors` AND `error_rate >= max(0.30, min_error_rate)`).
    """
    n_err = pl.col("n_error").fill_null(0)
    err_rate = pl.col("error_rate").fill_null(0.0)
    det_n = pl.col("det_n_flagged").fill_null(0)
    if_flag = pl.col("det_iforest_flagged").fill_null(False)
    http_5xx = pl.col("http_5xx").fill_null(0) if "http_5xx" in df.columns else pl.lit(0)
    lat_p95 = pl.col("latency_p95").fill_null(0.0) if "latency_p95" in df.columns else pl.lit(0.0)

    burst_expr = (
        (if_flag & ((n_err >= min_errors) | (err_rate >= min_error_rate)))
        | ((det_n >= min_detectors) & ((n_err >= min_errors) | (http_5xx > 0) | (lat_p95 >= 1.0)))
        | ((n_err >= max(20, 5 * min_errors)) & (err_rate >= max(0.30, min_error_rate)))
    )
    return df.with_columns(burst_expr.alias("is_operational_burst"))


def select_precursor_templates(
    counts_df: pl.DataFrame | None,
    feature_df: pl.DataFrame,
    *,
    train_mask: np.ndarray,
    horizon_minutes: int = 30,
    top_k: int = 20,
) -> list[str]:
    """Select top-K precursor template columns (`t<id>`) strictly using the training split.

    Scores each template column by its lift / excess frequency in training windows that precede
    an operational burst within `horizon_minutes`, falling back to overall training variance if
    no training bursts exist.
    """
    if counts_df is None or counts_df.is_empty() or top_k <= 0:
        return []

    tpl_cols = [c for c in counts_df.columns if _TPL_COL_RE.match(c)]
    if not tpl_cols:
        return []

    joined = feature_df.select(["scope_id", "window_start", "is_operational_burst"]).with_row_index("_row_idx")
    joined = joined.with_columns(pl.Series("_is_train", train_mask))
    counts_norm = counts_df.with_columns(
        pl.col("window_start").cast(pl.Datetime("us", "UTC")),
        pl.col("scope_id").cast(pl.Utf8),
    )
    merged = joined.join(
        counts_norm.select(["scope_id", "window_start", *tpl_cols]),
        on=["scope_id", "window_start"],
        how="left",
    ).sort("_row_idx")

    train_sub = merged.filter(pl.col("_is_train"))
    if train_sub.is_empty():
        return tpl_cols[:top_k]

    # Compute future burst target strictly within training rows per scope
    y_train_parts: list[np.ndarray] = []
    idx_parts: list[np.ndarray] = []
    for _, grp in train_sub.group_by("scope_id", maintain_order=True):
        grp_sorted = grp.sort("window_start")
        ts_sec = grp_sorted["window_start"].dt.epoch("s").to_numpy().astype(np.float64)
        bursts = grp_sorted["is_operational_burst"].to_numpy().astype(bool)
        y_g, _ = _future_burst_target(ts_sec, bursts, horizon_minutes)
        y_train_parts.append(y_g)
        idx_parts.append(grp_sorted["_row_idx"].to_numpy())

    if not y_train_parts:
        return tpl_cols[:top_k]

    y_map = dict(zip(np.concatenate(idx_parts).tolist(), np.concatenate(y_train_parts).tolist(), strict=False))
    row_ids = train_sub["_row_idx"].to_list()
    y_vec = np.array([y_map.get(r, 0) for r in row_ids], dtype=np.int8)

    mat = train_sub.select([pl.col(c).fill_null(0.0).cast(pl.Float64) for c in tpl_cols]).to_numpy()
    pos_mask = y_vec == 1
    neg_mask = ~pos_mask

    scored_cols: list[tuple[float, str]] = []
    if np.any(pos_mask) and np.any(neg_mask):
        pos_mean = mat[pos_mask].mean(axis=0)
        neg_mean = mat[neg_mask].mean(axis=0)
        total_sum = mat.sum(axis=0)
        # Lift weighted by log1p support so one-off noise templates don't dominate
        scores = ((pos_mean + 0.05) / (neg_mean + 0.05)) * np.log1p(total_sum)
        for col, sc, tot in zip(tpl_cols, scores.tolist(), total_sum.tolist(), strict=False):
            if tot > 0:
                scored_cols.append((float(sc), col))
    else:
        variances = mat.var(axis=0)
        for col, var in zip(tpl_cols, variances.tolist(), strict=False):
            if var > 0:
                scored_cols.append((float(var), col))

    scored_cols.sort(key=lambda pair: pair[0], reverse=True)
    return [col for _, col in scored_cols[:top_k]]


def build_causal_features(
    window_metrics_df: pl.DataFrame,
    *,
    dataset: str,
    scope_type: str,
    window_size: str = "5m",
    detector_scores_df: pl.DataFrame | None = None,
    counts_df: pl.DataFrame | None = None,
    precursor_template_cols: list[str] | None = None,
    burst_min_detectors: int = 2,
    burst_min_errors: int = 10,
    burst_min_error_rate: float = 0.15,
) -> tuple[pl.DataFrame, list[str]]:
    """Build strictly causal per-window feature matrix for `(dataset, scope_type, window_size)`.

    Every feature at `(scope_id, window_start=t)` uses ONLY data from timestamps `<= t`.
    Never touches any ground-truth label table.
    """
    wm = window_metrics_df
    if "dataset" in wm.columns:
        wm = wm.filter(pl.col("dataset") == dataset)
    if "window_size" in wm.columns:
        wm = wm.filter(pl.col("window_size") == window_size)

    blast_df = _compute_blast_radius(wm, window_size)
    scope_wm = wm.filter(pl.col("scope_type") == scope_type)
    if scope_wm.is_empty():
        return pl.DataFrame(), list(CORE_FEATURE_COLUMNS)

    # Ensure required columns exist cleanly with safe numeric defaults
    required_float_defaults = {
        "n_events": 0.0,
        "n_error": 0.0,
        "error_rate": 0.0,
        "n_unique_templates": 0.0,
        "n_new_templates": 0.0,
        "latency_p95": 0.0,
        "http_5xx": 0.0,
        "error_rate_median": None,
        "error_rate_mad": None,
        "n_events_median": None,
        "n_events_mad": None,
    }
    add_exprs = []
    for col, default in required_float_defaults.items():
        if col not in scope_wm.columns:
            if default is None:
                add_exprs.append(pl.lit(None, dtype=pl.Float64).alias(col))
            else:
                add_exprs.append(pl.lit(default, dtype=pl.Float64).alias(col))
    if "split" not in scope_wm.columns:
        add_exprs.append(pl.lit("all").alias("split"))
    if add_exprs:
        scope_wm = scope_wm.with_columns(add_exprs)

    scope_wm = scope_wm.with_columns(
        pl.col("window_start").cast(pl.Datetime("us", "UTC")),
        pl.col("scope_id").cast(pl.Utf8),
    )

    det_piv = _pivot_detector_scores(detector_scores_df, scope_type, window_size)
    df = (
        scope_wm.join(det_piv, on=["scope_id", "window_start"], how="left")
        .join(blast_df, on="window_start", how="left")
        .with_columns(
            pl.col("n_events").fill_null(0.0).cast(pl.Float64),
            pl.col("n_error").fill_null(0.0).cast(pl.Float64),
            pl.col("error_rate").fill_null(0.0).cast(pl.Float64),
            pl.col("n_unique_templates").fill_null(0.0).cast(pl.Float64),
            pl.col("n_new_templates").fill_null(0.0).cast(pl.Float64),
            pl.col("latency_p95").fill_null(0.0).cast(pl.Float64),
            pl.col("http_5xx").fill_null(0.0).cast(pl.Float64),
            pl.col("det_robust_zscore").fill_null(0.0).cast(pl.Float64),
            pl.col("det_ewma").fill_null(0.0).cast(pl.Float64),
            pl.col("det_rare_template").fill_null(0.0).cast(pl.Float64),
            pl.col("det_iforest_window").fill_null(0.0).cast(pl.Float64),
            pl.col("det_markov_sequence").fill_null(0.0).cast(pl.Float64),
            pl.col("det_n_flagged").fill_null(0).cast(pl.Int32),
            pl.col("det_iforest_flagged").fill_null(False),
            pl.col("n_affected_racks").fill_null(0).cast(pl.Int32),
            pl.col("n_affected_services").fill_null(0).cast(pl.Int32),
        )
        .sort(["scope_id", "window_start"])
    )

    # Mark operational bursts (non-label) before computing causal time-since-last-burst
    df = mark_operational_bursts(
        df,
        min_detectors=burst_min_detectors,
        min_errors=burst_min_errors,
        min_error_rate=burst_min_error_rate,
    )

    # Vectorized per-scope strictly causal lags, rolling stats, slopes, and z-scores
    df = df.with_columns(
        pl.col("error_rate").shift(1).over("scope_id").fill_null(pl.col("error_rate")).alias("error_rate_lag1"),
        (pl.col("error_rate") - pl.col("error_rate").shift(1).over("scope_id")).fill_null(0.0).alias("error_rate_slope_1w"),
        ((pl.col("error_rate") - pl.col("error_rate").shift(3).over("scope_id")) / 3.0).fill_null(0.0).alias("error_rate_slope_3w"),
        pl.col("error_rate").rolling_mean(window_size=3, min_samples=1).over("scope_id").alias("error_rate_mean_3w"),
        pl.col("error_rate").rolling_max(window_size=3, min_samples=1).over("scope_id").alias("error_rate_max_3w"),
        (pl.col("n_events") - pl.col("n_events").shift(1).over("scope_id")).fill_null(0.0).alias("n_events_slope_1w"),
        (
            pl.col("n_events")
            / (pl.col("n_events").rolling_mean(window_size=3, min_samples=1).over("scope_id") + 1.0)
        ).alias("n_events_ratio_3w"),
        (pl.col("n_error") - pl.col("n_error").shift(1).over("scope_id")).fill_null(0.0).alias("n_error_slope_1w"),
        pl.col("n_error").rolling_sum(window_size=3, min_samples=1).over("scope_id").alias("n_error_sum_3w"),
        pl.col("n_new_templates").rolling_sum(window_size=3, min_samples=1).over("scope_id").alias("n_new_templates_sum_3w"),
        (pl.col("n_unique_templates") - pl.col("n_unique_templates").shift(1).over("scope_id")).fill_null(0.0).alias("n_unique_templates_slope_1w"),
        (pl.col("latency_p95") - pl.col("latency_p95").shift(1).over("scope_id")).fill_null(0.0).alias("latency_p95_slope_1w"),
        pl.col("det_n_flagged").cast(pl.Float64).rolling_sum(window_size=3, min_samples=1).over("scope_id").alias("det_n_flagged_3w"),
        pl.max_horizontal(
            "det_robust_zscore",
            "det_ewma",
            "det_rare_template",
            "det_iforest_window",
            "det_markov_sequence",
        )
        .rolling_max(window_size=3, min_samples=1)
        .over("scope_id")
        .alias("det_max_score_3w"),
        pl.when(pl.col("error_rate_median").is_not_null())
        .then(
            (pl.col("error_rate") - pl.col("error_rate_median"))
            / (1.4826 * pl.col("error_rate_mad").fill_null(0.0) + 1e-4)
        )
        .otherwise(0.0)
        .clip(-20.0, 50.0)
        .alias("error_rate_z"),
        pl.when(pl.col("n_events_median").is_not_null())
        .then(
            (pl.col("n_events") - pl.col("n_events_median"))
            / (1.4826 * pl.col("n_events_mad").fill_null(0.0) + 1.0)
        )
        .otherwise(0.0)
        .clip(-20.0, 50.0)
        .alias("n_events_z"),
    )

    # Sequential per-scope causal EWMA and strictly-past minutes_since_last_burst
    n_rows = df.height
    er_ewma = np.zeros(n_rows, dtype=np.float64)
    ev_ewma = np.zeros(n_rows, dtype=np.float64)
    ne_ewma = np.zeros(n_rows, dtype=np.float64)
    mins_since = np.full(n_rows, _MAX_MINUTES_SINCE_BURST, dtype=np.float64)

    scope_ids = df["scope_id"].to_numpy()
    er_arr = df["error_rate"].to_numpy()
    ev_arr = df["n_events"].to_numpy()
    ne_arr = df["n_error"].to_numpy()
    ts_arr = df["window_start"].dt.epoch("s").to_numpy().astype(np.float64)
    burst_arr = df["is_operational_burst"].to_numpy().astype(bool)

    # df is already sorted by (scope_id, window_start), so contiguous runs correspond to scopes
    if n_rows > 0:
        change_pts = np.flatnonzero(scope_ids[1:] != scope_ids[:-1]) + 1
        bounds = np.concatenate(([0], change_pts, [n_rows]))
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=False):
            er_ewma[lo:hi] = _ewma_1d(er_arr[lo:hi], alpha=0.3)
            ev_ewma[lo:hi] = _ewma_1d(ev_arr[lo:hi], alpha=0.3)
            ne_ewma[lo:hi] = _ewma_1d(ne_arr[lo:hi], alpha=0.3)
            mins_since[lo:hi] = _minutes_since_prior_burst(ts_arr[lo:hi], burst_arr[lo:hi])

    df = df.with_columns(
        pl.Series("error_rate_ewma", er_ewma),
        pl.Series("n_events_ewma", ev_ewma),
        pl.Series("n_error_ewma", ne_ewma),
        pl.Series("minutes_since_last_burst", mins_since),
    )

    feature_cols = list(CORE_FEATURE_COLUMNS)

    # Join selected precursor template count columns (prefixed `tpl_t<id>`)
    if counts_df is not None and not counts_df.is_empty() and precursor_template_cols:
        avail = [c for c in precursor_template_cols if c in counts_df.columns]
        if avail:
            rename_map = {c: f"tpl_{c}" for c in avail}
            counts_sub = (
                counts_df.with_columns(
                    pl.col("window_start").cast(pl.Datetime("us", "UTC")),
                    pl.col("scope_id").cast(pl.Utf8),
                )
                .select(["scope_id", "window_start", *avail])
                .rename(rename_map)
            )
            df = df.join(counts_sub, on=["scope_id", "window_start"], how="left")
            prefixed = [rename_map[c] for c in avail]
            df = df.with_columns([pl.col(c).fill_null(0.0).cast(pl.Float64) for c in prefixed])
            feature_cols.extend(prefixed)

    return df, feature_cols


def attach_horizon_targets(
    feature_df: pl.DataFrame,
    horizons_minutes: tuple[int, ...] = (15, 30, 60),
) -> pl.DataFrame:
    """Attach future burst target columns (`target_<H>m`, `lead_time_<H>m`) per scope.

    Note: target columns are NEVER included in `feature_cols` and are computed strictly from
    `is_operational_burst` on the same `scope_id`.
    """
    if feature_df.is_empty():
        return feature_df

    df = feature_df.sort(["scope_id", "window_start"])
    n_rows = df.height
    scope_ids = df["scope_id"].to_numpy()
    ts_arr = df["window_start"].dt.epoch("s").to_numpy().astype(np.float64)
    burst_arr = df["is_operational_burst"].to_numpy().astype(bool)

    change_pts = np.flatnonzero(scope_ids[1:] != scope_ids[:-1]) + 1
    bounds = np.concatenate(([0], change_pts, [n_rows]))

    new_cols: list[pl.Series] = []
    for h in horizons_minutes:
        y_all = np.zeros(n_rows, dtype=np.int8)
        lt_all = np.full(n_rows, np.nan, dtype=np.float64)
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=False):
            y_g, lt_g = _future_burst_target(ts_arr[lo:hi], burst_arr[lo:hi], h)
            y_all[lo:hi] = y_g
            lt_all[lo:hi] = lt_g
        new_cols.append(pl.Series(f"target_{h}m", y_all))
        new_cols.append(pl.Series(f"lead_time_{h}m", lt_all))

    return df.with_columns(new_cols)


class FailurePredictor:
    """Gradient-boosted failure-burst predictor with SHAP TreeExplainer drivers (D2.4)."""

    version: str = "0.1.0"

    def __init__(
        self,
        *,
        dataset: str,
        scope_type: str,
        horizon_minutes: int = 30,
        window_size: str = "5m",
        max_iter: int = 150,
        max_leaf_nodes: int = 31,
        learning_rate: float = 0.06,
        min_samples_leaf: int = 20,
        l2_regularization: float = 1.0,
        random_state: int = 42,
        shap_top_k: int = 5,
        prefer_lightgbm: bool = True,
    ) -> None:
        self.dataset = dataset
        self.scope_type = scope_type
        self.horizon_minutes = int(horizon_minutes)
        self.window_size = window_size
        self.max_iter = max_iter
        self.max_leaf_nodes = max_leaf_nodes
        self.learning_rate = learning_rate
        self.min_samples_leaf = min_samples_leaf
        self.l2_regularization = l2_regularization
        self.random_state = random_state
        self.shap_top_k = shap_top_k
        self.prefer_lightgbm = prefer_lightgbm

        self.feature_names_: list[str] = []
        self.feature_medians_: dict[str, float] = {}
        self.template_lookup_: dict[int, str] = {}
        self.model_: Any = None
        self.model_backend_: str = "unfitted"
        self.threshold_: float = 0.5
        self.train_positives_: int = 0
        self.train_rows_: int = 0
        self._explainer: Any = None

    def register_templates(self, templates_df: pl.DataFrame) -> FailurePredictor:
        """Register Drain3 template texts so SHAP drivers include readable template strings."""
        if templates_df is None or templates_df.is_empty():
            return self
        if "template_id" in templates_df.columns and "template" in templates_df.columns:
            for row in templates_df.select(["template_id", "template"]).iter_rows(named=True):
                self.template_lookup_[int(row["template_id"])] = str(row["template"])
        return self

    def _build_estimator(self, n_samples: int) -> tuple[Any, str]:
        eff_min_leaf = max(2, min(self.min_samples_leaf, max(2, n_samples // 10)))
        if self.prefer_lightgbm and _lgb is not None:
            model = _lgb.LGBMClassifier(
                n_estimators=self.max_iter,
                num_leaves=self.max_leaf_nodes,
                learning_rate=self.learning_rate,
                min_child_samples=eff_min_leaf,
                reg_lambda=self.l2_regularization,
                class_weight="balanced",
                random_state=self.random_state,
                verbose=-1,
            )
            return model, "lightgbm"

        model = HistGradientBoostingClassifier(
            max_iter=self.max_iter,
            max_leaf_nodes=self.max_leaf_nodes,
            learning_rate=self.learning_rate,
            min_samples_leaf=eff_min_leaf,
            l2_regularization=self.l2_regularization,
            class_weight="balanced",
            early_stopping=False,
            random_state=self.random_state,
        )
        return model, "hist_gbdt"

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list[str],
    ) -> FailurePredictor:
        """Fit binary failure-burst classifier on chronological training data."""
        arr = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        y_bin = (np.asarray(y) > 0).astype(np.int32)
        self.feature_names_ = list(feature_names)
        self.train_rows_ = int(arr.shape[0])
        self.train_positives_ = int(y_bin.sum())
        self.feature_medians_ = {
            fname: float(np.median(arr[:, idx])) if arr.shape[0] > 0 else 0.0
            for idx, fname in enumerate(self.feature_names_)
        }

        n_neg = self.train_rows_ - self.train_positives_
        if self.train_rows_ < 10 or self.train_positives_ < 2 or n_neg < 2:
            # Graceful fallback when a training split (e.g. OpenStack normal-only) has too few bursts
            self.model_ = None
            self.model_backend_ = "risk_heuristic_fallback"
            self.threshold_ = 0.5
            self._explainer = None
            return self

        model, backend = self._build_estimator(self.train_rows_)
        model.fit(arr, y_bin)
        self.model_ = model
        self.model_backend_ = backend
        self._explainer = shap.TreeExplainer(model)

        # Calibrate alarm threshold from non-burst train scores (targets ~5% train FAR, clamped)
        train_probs = self.predict_proba(arr)
        neg_probs = train_probs[y_bin == 0]
        if len(neg_probs) > 0:
            q95 = float(np.percentile(neg_probs, 95))
            self.threshold_ = round(float(np.clip(max(q95, 0.35), 0.35, 0.85)), 4)
        else:
            self.threshold_ = 0.5
        return self

    def _heuristic_proba(self, arr: np.ndarray) -> np.ndarray:
        """Fallback continuous risk score when a training split has < 2 positive bursts."""
        idx_map = {name: i for i, name in enumerate(self.feature_names_)}
        n = arr.shape[0]
        logit = np.full(n, -2.5, dtype=np.float64)
        weights = {
            "det_n_flagged": 0.9,
            "det_n_flagged_3w": 0.35,
            "det_iforest_window": 1.2,
            "det_robust_zscore": 0.25,
            "det_ewma": 0.25,
            "det_rare_template": 0.4,
            "error_rate": 2.5,
            "error_rate_ewma": 2.0,
            "error_rate_slope_1w": 1.5,
            "n_new_templates": 0.2,
            "http_5xx": 0.6,
            "latency_p95": 0.4,
        }
        for fname, w in weights.items():
            if fname in idx_map:
                col = arr[:, idx_map[fname]]
                base = self.feature_medians_.get(fname, 0.0)
                logit += w * np.clip(col - base, -2.0, 6.0)
        return 1.0 / (1.0 + np.exp(-np.clip(logit, -15.0, 15.0)))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return failure-burst probabilities in `[0.0, 1.0]` for each row."""
        arr = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[0] == 0:
            return np.empty(0, dtype=np.float64)
        if self.model_ is None:
            return self._heuristic_proba(arr)
        probs = self.model_.predict_proba(arr)
        return np.asarray(probs[:, 1], dtype=np.float64)

    def _shap_matrix(self, arr: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            # Linear log-odds contributions matching `_heuristic_proba`
            weights = {
                "det_n_flagged": 0.9,
                "det_n_flagged_3w": 0.35,
                "det_iforest_window": 1.2,
                "det_robust_zscore": 0.25,
                "det_ewma": 0.25,
                "det_rare_template": 0.4,
                "error_rate": 2.5,
                "error_rate_ewma": 2.0,
                "error_rate_slope_1w": 1.5,
                "n_new_templates": 0.2,
                "http_5xx": 0.6,
                "latency_p95": 0.4,
            }
            out = np.zeros_like(arr, dtype=np.float64)
            for idx, fname in enumerate(self.feature_names_):
                w = weights.get(fname, 0.0)
                if w:
                    base = self.feature_medians_.get(fname, 0.0)
                    out[:, idx] = w * np.clip(arr[:, idx] - base, -2.0, 6.0)
            return out

        if self._explainer is None:
            self._explainer = shap.TreeExplainer(self.model_)
        raw = self._explainer.shap_values(arr)
        if isinstance(raw, list):
            # Binary LightGBM returns [class_0_shap, class_1_shap]
            raw = raw[1] if len(raw) > 1 else raw[0]
        sv = np.asarray(raw, dtype=np.float64)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        return sv

    def _format_feature(self, fname: str) -> tuple[str, int | None, str]:
        m = _PRECURSOR_COL_RE.match(fname)
        if m:
            tid = int(m.group(1))
            tpl_text = self.template_lookup_.get(tid)
            desc = f"Precursor template E{tid}: {tpl_text}" if tpl_text else f"Precursor template E{tid} count"
            return f"tpl:E{tid}", tid, desc
        desc = BASE_FEATURE_DESCRIPTIONS.get(fname, f"Feature {fname}")
        return fname, None, desc

    def explain_row(
        self,
        row_values: np.ndarray,
        *,
        shap_row: np.ndarray | None = None,
        top_k: int | None = None,
    ) -> list[Attribution]:
        """Return top-K SHAP attributions explaining why a window's failure risk is high/low."""
        k = top_k if top_k is not None else self.shap_top_k
        vals = np.nan_to_num(np.asarray(row_values, dtype=np.float64).ravel(), nan=0.0)
        if shap_row is None:
            sv = self._shap_matrix(vals.reshape(1, -1))[0]
        else:
            sv = np.asarray(shap_row, dtype=np.float64).ravel()

        # Prioritize risk-increasing drivers (shap > 0) first, then largest |shap|
        order = np.argsort(-np.where(sv > 0, sv, -1e9 + np.abs(sv)))
        chosen = order[: min(k, len(self.feature_names_))]

        drivers: list[Attribution] = []
        for idx in chosen:
            i = int(idx)
            fname = self.feature_names_[i]
            canonical, tid, desc = self._format_feature(fname)
            drivers.append(
                Attribution(
                    feature=canonical,
                    value=round(float(vals[i]), 6),
                    baseline=round(float(self.feature_medians_.get(fname, 0.0)), 6),
                    shap=round(float(sv[i]), 6),
                    template_id=tid,
                    description=desc,
                )
            )
        return drivers

    def explain_batch(
        self,
        X: np.ndarray,
        *,
        top_k: int | None = None,
    ) -> list[list[Attribution]]:
        arr = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        if arr.size == 0:
            return []
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        sv_mat = self._shap_matrix(arr)
        return [self.explain_row(arr[i], shap_row=sv_mat[i], top_k=top_k) for i in range(arr.shape[0])]

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Drop cached explainer before pickling to keep artifact compact and version-safe
        explainer = self._explainer
        self._explainer = None
        try:
            with path.open("wb") as fh:
                pickle.dump(self, fh)
        finally:
            self._explainer = explainer
        return path

    @classmethod
    def load(cls, path: Path) -> FailurePredictor:
        with path.open("rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected FailurePredictor in {path}, got {type(obj)!r}")
        return obj


@dataclass
class PredictionRunResult:
    """Outputs of running the Failure Predictor pipeline for one dataset."""

    dataset: str
    window_size: str
    horizons: tuple[int, ...]
    predictions_path: Path | None = None
    summary_path: Path | None = None
    model_paths: dict[str, Path] = field(default_factory=dict)
    n_rows: int = 0
    n_alarms: int = 0
    scopes_trained: list[str] = field(default_factory=list)
    stats_by_scope_horizon: dict[str, dict[str, Any]] = field(default_factory=dict)


def _resolve_parquet(processed_dir: Path, table: str, dataset: str) -> Path | None:
    candidates = [
        processed_dir / table / f"dataset={dataset}" / f"{table}.parquet",
        processed_dir / table / f"dataset={dataset}",
        processed_dir / dataset / f"{table}.parquet",
        processed_dir / f"{table}_{dataset}.parquet",
        processed_dir / f"{table}.parquet",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _read_parquet_filtered(path: Path, dataset: str) -> pl.DataFrame:
    if path.is_dir():
        files = sorted(path.glob("*.parquet"))
        if not files:
            return pl.DataFrame()
        df = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    else:
        df = pl.read_parquet(path)
    if "dataset" in df.columns:
        df = df.filter(pl.col("dataset") == dataset)
    return df


def _resolve_counts_matrix(processed_dir: Path, dataset: str, scope_type: str, window_size: str) -> Path | None:
    candidates = [
        processed_dir / "matrices" / f"dataset={dataset}" / f"counts_{scope_type}_{window_size}.parquet",
        processed_dir / dataset / "matrices" / f"counts_{scope_type}_{window_size}.parquet",
        processed_dir / "matrices" / f"counts_{scope_type}_{window_size}.parquet",
    ]
    for p in candidates:
        if p.exists():
            return p
    return None


def _train_mask_for_dataset(df: pl.DataFrame, dataset: str, cfg: LogPulseConfig) -> np.ndarray:
    """Identify chronological training rows strictly without reading any label file."""
    if "split" in df.columns:
        train_val = "normal" if dataset == "openstack" else "train"
        mask = (df["split"] == train_val).to_numpy()
        if np.any(mask):
            return mask

    if dataset == "bgl" and "window_start" in df.columns:
        ws = df["window_start"].cast(pl.Datetime("us", "UTC"))
        mask = ((ws >= cfg.bgl_split.train_start) & (ws <= cfg.bgl_split.train_end)).to_numpy()
        if np.any(mask):
            return mask

    # Fallback: first 60% chronologically
    n = df.height
    mask = np.zeros(n, dtype=bool)
    mask[: max(1, int(0.6 * n))] = True
    return mask


def _summarize_prediction(
    *,
    scope_type: str,
    scope_id: str,
    horizon_minutes: int,
    probability: float,
    risk: str,
    drivers: list[Attribution],
) -> str:
    top_desc = ""
    if drivers:
        d0 = drivers[0]
        top_desc = f"; top driver {d0.feature}={d0.value:.3g} (SHAP {d0.shap:+.3f})"
    return (
        f"{risk.upper()} failure risk ({probability:.1%}) on {scope_type}:{scope_id} "
        f"within {horizon_minutes}m{top_desc}"
    )


def run_prediction_pipeline(
    dataset: str,
    *,
    config: LogPulseConfig | None = None,
    window_size: str | None = None,
    horizons: tuple[int, ...] | None = None,
    scopes: tuple[str, ...] | None = None,
    save_models: bool = True,
) -> PredictionRunResult:
    """Train and run FailurePredictor across scopes and horizons for `dataset` (D2.4).

    Reads only non-label tables (`window_metrics`, `templates`, `counts_*` matrices, and
    `detector_scores_<dataset>.parquet`). Writes trained models to `artifacts/models/` and
    forecasts to `data/processed/predictions/dataset=<dataset>/predictions.parquet`.
    """
    cfg = config or get_config()
    cfg.ensure_dirs()
    pcfg: PredictorConfig = cfg.predictor
    win_size = window_size or pcfg.window_size
    eff_horizons = tuple(horizons or pcfg.horizons_minutes)
    eff_scopes = tuple(scopes or pcfg.scopes.get(dataset, ("global", "service")))

    wm_path = _resolve_parquet(cfg.processed_dir, "window_metrics", dataset)
    if wm_path is None:
        return PredictionRunResult(dataset=dataset, window_size=win_size, horizons=eff_horizons)
    wm_df = _read_parquet_filtered(wm_path, dataset)
    if wm_df.is_empty():
        return PredictionRunResult(dataset=dataset, window_size=win_size, horizons=eff_horizons)

    tpl_path = _resolve_parquet(cfg.processed_dir, "templates", dataset)
    templates_df = _read_parquet_filtered(tpl_path, dataset) if tpl_path else pl.DataFrame()

    det_scores_path = cfg.evidence_dir / f"detector_scores_{dataset}.parquet"
    det_scores_df = pl.read_parquet(det_scores_path) if det_scores_path.exists() else pl.DataFrame()

    result = PredictionRunResult(dataset=dataset, window_size=win_size, horizons=eff_horizons)
    all_pred_frames: list[pl.DataFrame] = []

    for scope_type in eff_scopes:
        counts_path = _resolve_counts_matrix(cfg.processed_dir, dataset, scope_type, win_size)
        counts_df = pl.read_parquet(counts_path) if counts_path else None

        # Step 1: Build base causal features (without precursor templates yet) to identify train mask & bursts
        base_df, _ = build_causal_features(
            wm_df,
            dataset=dataset,
            scope_type=scope_type,
            window_size=win_size,
            detector_scores_df=det_scores_df,
            counts_df=None,
            burst_min_detectors=pcfg.burst_min_detectors,
            burst_min_errors=pcfg.burst_min_errors,
            burst_min_error_rate=pcfg.burst_min_error_rate,
        )
        if base_df.is_empty():
            continue

        train_mask = _train_mask_for_dataset(base_df, dataset, cfg)
        precursor_cols = select_precursor_templates(
            counts_df,
            base_df,
            train_mask=train_mask,
            horizon_minutes=pcfg.default_horizon_minutes,
            top_k=pcfg.top_precursor_templates,
        )

        # Step 2: Rebuild causal features with train-selected precursor template counts attached
        feat_df, feature_cols = build_causal_features(
            wm_df,
            dataset=dataset,
            scope_type=scope_type,
            window_size=win_size,
            detector_scores_df=det_scores_df,
            counts_df=counts_df,
            precursor_template_cols=precursor_cols,
            burst_min_detectors=pcfg.burst_min_detectors,
            burst_min_errors=pcfg.burst_min_errors,
            burst_min_error_rate=pcfg.burst_min_error_rate,
        )
        feat_df = attach_horizon_targets(feat_df, eff_horizons)
        train_mask = _train_mask_for_dataset(feat_df, dataset, cfg)

        X_all = feat_df.select([pl.col(c).cast(pl.Float64) for c in feature_cols]).to_numpy()
        X_train = X_all[train_mask]
        result.scopes_trained.append(scope_type)

        for h in eff_horizons:
            y_all = feat_df[f"target_{h}m"].to_numpy()
            y_train = y_all[train_mask]

            predictor = FailurePredictor(
                dataset=dataset,
                scope_type=scope_type,
                horizon_minutes=h,
                window_size=win_size,
                max_iter=pcfg.max_iter,
                max_leaf_nodes=pcfg.max_leaf_nodes,
                learning_rate=pcfg.learning_rate,
                min_samples_leaf=pcfg.min_samples_leaf,
                l2_regularization=pcfg.l2_regularization,
                random_state=cfg.seed,
                shap_top_k=pcfg.shap_top_k,
            )
            if not templates_df.is_empty():
                predictor.register_templates(templates_df)

            predictor.fit(X_train, y_train, feature_cols)
            probs = predictor.predict_proba(X_all)
            threshold = predictor.threshold_
            is_alarm = probs >= threshold

            # Compute SHAP drivers for top high-risk/alarm rows + latest window per scope
            n_rows = feat_df.height
            shap_indices_set: set[int] = set()
            # Always include latest window per scope_id so "current risk" queries have SHAP drivers
            scope_ids_list = feat_df["scope_id"].to_list()
            last_by_scope: dict[str, int] = {}
            for i, sid in enumerate(scope_ids_list):
                last_by_scope[sid] = i
            shap_indices_set.update(last_by_scope.values())

            # Include highest-probability rows up to max_shap_rows
            top_order = np.argsort(-probs)[: min(pcfg.max_shap_rows, n_rows)]
            shap_indices_set.update(int(i) for i in top_order)
            shap_indices = sorted(shap_indices_set)

            drivers_by_idx: dict[int, list[Attribution]] = {}
            if shap_indices:
                batch_drivers = predictor.explain_batch(X_all[shap_indices], top_k=pcfg.shap_top_k)
                for idx, drv in zip(shap_indices, batch_drivers, strict=False):
                    drivers_by_idx[idx] = drv

            risks = [risk_tier(float(p), threshold) for p in probs]
            est_leads = [estimate_lead_time_minutes(float(p), h, threshold) for p in probs]
            drivers_json_col: list[str] = []
            summaries: list[str] = []
            for i in range(n_rows):
                drvs = drivers_by_idx.get(i, [])
                drivers_json_col.append(json.dumps([d.model_dump() for d in drvs]))
                summaries.append(
                    _summarize_prediction(
                        scope_type=scope_type,
                        scope_id=scope_ids_list[i],
                        horizon_minutes=h,
                        probability=float(probs[i]),
                        risk=risks[i],
                        drivers=drvs,
                    )
                )

            pred_df = pl.DataFrame(
                {
                    "dataset": [dataset] * n_rows,
                    "scope_type": [scope_type] * n_rows,
                    "scope_id": feat_df["scope_id"],
                    "window_start": feat_df["window_start"].cast(pl.Datetime("us", "UTC")),
                    "window_size": [win_size] * n_rows,
                    "split": feat_df["split"].cast(pl.Utf8),
                    "horizon_minutes": [int(h)] * n_rows,
                    "probability": np.round(probs, 6),
                    "threshold": [float(threshold)] * n_rows,
                    "is_alarm": is_alarm.tolist(),
                    "risk_level": risks,
                    "estimated_lead_time_min": est_leads,
                    "model_backend": [predictor.model_backend_] * n_rows,
                    "top_drivers_json": drivers_json_col,
                    "summary": summaries,
                    "current_error_rate": np.round(feat_df["error_rate"].to_numpy(), 6),
                    "error_rate_ewma": np.round(feat_df["error_rate_ewma"].to_numpy(), 6),
                    "error_rate_slope_1w": np.round(feat_df["error_rate_slope_1w"].to_numpy(), 6),
                    "det_n_flagged": feat_df["det_n_flagged"].cast(pl.Int32),
                    "n_affected_racks": feat_df["n_affected_racks"].cast(pl.Int32),
                    "operational_target": y_all.astype(np.int8),
                }
            )
            all_pred_frames.append(pred_df)

            key = f"{scope_type}_{h}m"
            if save_models:
                model_path = cfg.models_dir / f"predictor_{dataset}_{scope_type}_{h}m.pkl"
                predictor.save(model_path)
                result.model_paths[key] = model_path

            result.stats_by_scope_horizon[key] = {
                "scope_type": scope_type,
                "horizon_minutes": int(h),
                "backend": predictor.model_backend_,
                "n_features": len(feature_cols),
                "n_precursor_templates": len(precursor_cols),
                "train_rows": predictor.train_rows_,
                "train_positives": predictor.train_positives_,
                "threshold": predictor.threshold_,
                "total_rows": n_rows,
                "alarms": int(is_alarm.sum()),
                "max_probability": round(float(probs.max()), 6) if n_rows else 0.0,
            }

    if all_pred_frames:
        combined = pl.concat(all_pred_frames, how="vertical")
        out_path = cfg.table_path("predictions", dataset)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        combined.write_parquet(out_path)
        result.predictions_path = out_path
        result.n_rows = combined.height
        result.n_alarms = int(combined["is_alarm"].sum())

        summary_path = cfg.models_dir / f"predictor_summary_{dataset}.json"
        summary_path.write_text(
            json.dumps(
                {
                    "dataset": dataset,
                    "window_size": win_size,
                    "horizons": list(eff_horizons),
                    "scopes_trained": result.scopes_trained,
                    "n_rows": result.n_rows,
                    "n_alarms": result.n_alarms,
                    "stats_by_scope_horizon": result.stats_by_scope_horizon,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        result.summary_path = summary_path

    return result
