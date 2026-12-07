"""Statistical detectors: RobustZScore (MAD) and EWMA control chart (D1.4.1-4.2)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from logpulse.detect.base import (
    Detector,
    ScoredItem,
    ensure_utc_datetime,
    make_metric_ref,
    to_polars,
    window_duration,
)
from logpulse.evidence.models import Attribution, Scope, TimeWindow

MAD_CONSISTENCY = 1.4826

DEFAULT_ZSCORE_METRICS: tuple[str, ...] = (
    "error_rate",
    "n_events",
    "latency_p95",
    "n_new_templates",
)

DEFAULT_EWMA_METRICS: tuple[str, ...] = (
    "error_rate",
    "n_events",
    "latency_p95",
)

_METRIC_FLOOR_SCALE: dict[str, float] = {
    "error_rate": 0.01,
    "latency_p95": 0.05,
    "latency_p50": 0.05,
    "n_events": 1.0,
    "n_error": 1.0,
    "n_new_templates": 1.0,
    "n_unique_templates": 1.0,
    "http_5xx": 1.0,
}

_SIGNAL_NAMES: dict[str, str] = {
    "error_rate": "error_rate_spike",
    "n_events": "volume_spike",
    "latency_p95": "latency_p95_spike",
    "n_new_templates": "new_templates_spike",
}


@dataclass(slots=True)
class _MetricBaseline:
    median: float
    mad: float
    scale: float
    mean: float
    std: float
    n_samples: int


def _compute_baseline(values: np.ndarray, metric: str) -> _MetricBaseline:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        floor = _METRIC_FLOOR_SCALE.get(metric, 1e-3)
        return _MetricBaseline(0.0, 0.0, floor, 0.0, floor, 0)

    median = float(np.median(finite))
    mad = float(np.median(np.abs(finite - median)))
    std = float(np.std(finite, ddof=1)) if finite.size > 1 else 0.0
    iqr = float(np.percentile(finite, 75) - np.percentile(finite, 25)) if finite.size > 1 else 0.0
    floor = _METRIC_FLOOR_SCALE.get(metric, 1e-3)

    if mad > 0.0:
        scale = MAD_CONSISTENCY * mad
    elif iqr > 0.0:
        scale = iqr / 1.349
    elif std > 0.0:
        scale = std
    else:
        scale = floor

    scale = max(scale, floor * 0.1)
    mean = float(np.mean(finite))
    return _MetricBaseline(
        median=median,
        mad=mad,
        scale=scale,
        mean=mean,
        std=max(std, scale),
        n_samples=int(finite.size),
    )


class RobustZScore(Detector):
    """Modified Z-score detector using median and MAD per scope and metric (D1.4.1).

    Computes `z = (x - median) / (1.4826 * MAD)` on `error_rate`, `n_events` (volume),
    `latency_p95`, and `n_new_templates`, flagging `z > threshold` (default 4.0) with
    a minimum-events support guard so tiny windows do not fire spuriously.
    """

    name = "robust_zscore"
    version = "0.1.0"

    def __init__(
        self,
        *,
        threshold: float = 4.0,
        min_events: int = 10,
        min_baseline_windows: int = 5,
        metrics: tuple[str, ...] = DEFAULT_ZSCORE_METRICS,
        use_precomputed_baselines: bool = False,
    ) -> None:
        self.threshold = threshold
        self.min_events = min_events
        self.min_baseline_windows = min_baseline_windows
        self.metrics = tuple(metrics)
        self.use_precomputed_baselines = use_precomputed_baselines

        # Keyed by (scope_type, scope_id, window_size, metric)
        self._scope_baselines: dict[tuple[str, str, str, str], _MetricBaseline] = {}
        # Fallback keyed by (scope_type, window_size, metric) for scopes unseen in train
        self._type_baselines: dict[tuple[str, str, str], _MetricBaseline] = {}
        self._fitted = False

    def fit(self, train: pl.DataFrame | pd.DataFrame, **kwargs: Any) -> RobustZScore:
        df = to_polars(train)
        self._scope_baselines.clear()
        self._type_baselines.clear()

        if df.is_empty():
            self._fitted = True
            return self

        eligible = df.filter(pl.col("n_events") >= self.min_events) if "n_events" in df.columns else df
        available_metrics = [m for m in self.metrics if m in eligible.columns]

        for (scope_type, scope_id, win_size), grp in eligible.group_by(
            ["scope_type", "scope_id", "window_size"], maintain_order=False
        ):
            for metric in available_metrics:
                vals = grp[metric].drop_nulls().to_numpy().astype(np.float64, copy=False)
                if vals.size >= self.min_baseline_windows:
                    self._scope_baselines[(str(scope_type), str(scope_id), str(win_size), metric)] = (
                        _compute_baseline(vals, metric)
                    )

        for (scope_type, win_size), grp in eligible.group_by(
            ["scope_type", "window_size"], maintain_order=False
        ):
            for metric in available_metrics:
                vals = grp[metric].drop_nulls().to_numpy().astype(np.float64, copy=False)
                if vals.size >= 1:
                    self._type_baselines[(str(scope_type), str(win_size), metric)] = _compute_baseline(
                        vals, metric
                    )

        self._fitted = True
        return self

    def _resolve_baseline(
        self,
        row: dict[str, Any],
        scope_type: str,
        scope_id: str,
        win_size: str,
        metric: str,
    ) -> _MetricBaseline | None:
        if self.use_precomputed_baselines:
            med_col = f"{metric}_median"
            mad_col = f"{metric}_mad"
            if med_col in row and mad_col in row and row[med_col] is not None and row[mad_col] is not None:
                med = float(row[med_col])
                mad = float(row[mad_col])
                floor = _METRIC_FLOOR_SCALE.get(metric, 1e-3)
                scale = MAD_CONSISTENCY * mad if mad > 0.0 else floor
                return _MetricBaseline(med, mad, max(scale, floor * 0.1), med, max(scale, floor * 0.1), 1)

        base = self._scope_baselines.get((scope_type, scope_id, win_size, metric))
        if base is not None:
            return base
        return self._type_baselines.get((scope_type, win_size, metric))

    def score(self, data: pl.DataFrame | pd.DataFrame, **kwargs: Any) -> list[ScoredItem]:
        if not self._fitted and not self.use_precomputed_baselines:
            raise RuntimeError("RobustZScore must be fitted before calling score().")

        df = to_polars(data)
        if df.is_empty():
            return []

        available_metrics = [m for m in self.metrics if m in df.columns]
        items: list[ScoredItem] = []

        for row in df.iter_rows(named=True):
            n_events = int(row.get("n_events") or 0)
            if n_events < self.min_events:
                continue

            dataset = str(row.get("dataset", "unknown"))
            scope_type = str(row["scope_type"])
            scope_id = str(row["scope_id"])
            win_size = str(row["window_size"])
            win_start = ensure_utc_datetime(row["window_start"])
            win_end = win_start + window_duration(win_size)
            metric_ref = make_metric_ref(dataset, scope_type, scope_id, win_start, win_size)

            for metric in available_metrics:
                val_raw = row.get(metric)
                if val_raw is None:
                    continue
                val = float(val_raw)
                if not math.isfinite(val):
                    continue

                base = self._resolve_baseline(row, scope_type, scope_id, win_size, metric)
                if base is None:
                    continue

                z = (val - base.median) / base.scale if base.scale > 0.0 else 0.0
                is_anom = z > self.threshold
                signal = _SIGNAL_NAMES.get(metric, f"{metric}_spike")
                summary = (
                    f"{metric}={val:.4g} vs baseline median={base.median:.4g} "
                    f"(robust z={z:.2f}, threshold={self.threshold:.1f}) on {scope_type}:{scope_id}"
                )
                attr = Attribution(
                    feature=metric,
                    value=round(val, 6),
                    baseline=round(base.median, 6),
                    description=f"MAD={base.mad:.4g}, scale={base.scale:.4g}, z={z:.2f}",
                )
                items.append(
                    ScoredItem(
                        dataset=dataset,
                        detector=self.name,
                        scope=Scope(type=scope_type, id=scope_id),
                        window=TimeWindow(start=win_start, end=win_end),
                        score=float(z),
                        threshold=float(self.threshold),
                        is_anomaly=is_anom,
                        signal=signal,
                        summary=summary,
                        metric_refs=[metric_ref],
                        attributions=[attr],
                        metadata={
                            "metric": metric,
                            "window_size": win_size,
                            "n_events": n_events,
                            "median": base.median,
                            "mad": base.mad,
                            "scale": base.scale,
                        },
                    )
                )

        return items

    def explain(self, item: ScoredItem, **kwargs: Any) -> list[Attribution]:
        return list(item.attributions)


class EWMA(Detector):
    """EWMA control chart for gradual metric drift detection (D1.4.2).

    Uses smoothing factor `lambda_ = 0.3` and control width `L = 3.0` over chronologically
    ordered windows per scope and metric. Tracks the drift `start_time` when the EWMA
    statistic first began rising above baseline before breaching UCL.
    """

    name = "ewma"
    version = "0.1.0"

    def __init__(
        self,
        *,
        lam: float = 0.3,
        control_limit: float = 3.0,
        min_events: int = 10,
        min_baseline_windows: int = 5,
        min_consecutive: int = 2,
        metrics: tuple[str, ...] = DEFAULT_EWMA_METRICS,
    ) -> None:
        if not (0.0 < lam <= 1.0):
            raise ValueError(f"lam must be in (0, 1], got {lam}")
        self.lam = lam
        self.control_limit = control_limit
        self.min_events = min_events
        self.min_baseline_windows = min_baseline_windows
        self.min_consecutive = max(1, min_consecutive)
        self.metrics = tuple(metrics)

        self._scope_baselines: dict[tuple[str, str, str, str], _MetricBaseline] = {}
        self._type_baselines: dict[tuple[str, str, str], _MetricBaseline] = {}
        self._fitted = False

    def fit(self, train: pl.DataFrame | pd.DataFrame, **kwargs: Any) -> EWMA:
        df = to_polars(train)
        self._scope_baselines.clear()
        self._type_baselines.clear()

        if df.is_empty():
            self._fitted = True
            return self

        eligible = df.filter(pl.col("n_events") >= self.min_events) if "n_events" in df.columns else df
        available_metrics = [m for m in self.metrics if m in eligible.columns]

        for (scope_type, scope_id, win_size), grp in eligible.group_by(
            ["scope_type", "scope_id", "window_size"], maintain_order=False
        ):
            for metric in available_metrics:
                vals = grp[metric].drop_nulls().to_numpy().astype(np.float64, copy=False)
                if vals.size >= self.min_baseline_windows:
                    self._scope_baselines[(str(scope_type), str(scope_id), str(win_size), metric)] = (
                        _compute_baseline(vals, metric)
                    )

        for (scope_type, win_size), grp in eligible.group_by(
            ["scope_type", "window_size"], maintain_order=False
        ):
            for metric in available_metrics:
                vals = grp[metric].drop_nulls().to_numpy().astype(np.float64, copy=False)
                if vals.size >= 1:
                    self._type_baselines[(str(scope_type), str(win_size), metric)] = _compute_baseline(
                        vals, metric
                    )

        self._fitted = True
        return self

    def score(self, data: pl.DataFrame | pd.DataFrame, **kwargs: Any) -> list[ScoredItem]:
        if not self._fitted:
            raise RuntimeError("EWMA must be fitted before calling score().")

        df = to_polars(data)
        if df.is_empty():
            return []

        available_metrics = [m for m in self.metrics if m in df.columns]
        items: list[ScoredItem] = []

        for (dataset, scope_type, scope_id, win_size), grp in df.group_by(
            ["dataset", "scope_type", "scope_id", "window_size"], maintain_order=False
        ):
            sorted_grp = grp.sort("window_start")
            rows = list(sorted_grp.iter_rows(named=True))
            ds_str = str(dataset)
            st_str = str(scope_type)
            sid_str = str(scope_id)
            ws_str = str(win_size)
            dur = window_duration(ws_str)

            for metric in available_metrics:
                base = self._scope_baselines.get((st_str, sid_str, ws_str, metric))
                if base is None:
                    base = self._type_baselines.get((st_str, ws_str, metric))
                if base is None:
                    continue

                mu0 = base.median
                sigma0 = base.scale
                lam = self.lam
                asymptotic_factor = math.sqrt(lam / (2.0 - lam))

                z_prev = mu0
                step = 0
                consecutive_breaches = 0
                drift_start_ts = None

                for row in rows:
                    n_events = int(row.get("n_events") or 0)
                    if n_events < self.min_events:
                        continue
                    val_raw = row.get(metric)
                    if val_raw is None:
                        continue
                    x = float(val_raw)
                    if not math.isfinite(x):
                        continue

                    step += 1
                    win_start = ensure_utc_datetime(row["window_start"])
                    win_end = win_start + dur

                    z_t = lam * x + (1.0 - lam) * z_prev
                    z_prev = z_t

                    exact_factor = math.sqrt((lam / (2.0 - lam)) * (1.0 - (1.0 - lam) ** (2 * step)))
                    sigma_z = max(sigma0 * exact_factor, sigma0 * asymptotic_factor * 0.25, 1e-9)
                    ucl = mu0 + self.control_limit * sigma_z
                    control_z = (z_t - mu0) / sigma_z

                    # Track when sustained upward drift began above baseline + 0.5*sigma_z
                    if z_t > mu0 + 0.5 * sigma_z:
                        if drift_start_ts is None:
                            drift_start_ts = win_start
                    else:
                        drift_start_ts = None

                    if z_t > ucl:
                        consecutive_breaches += 1
                    else:
                        consecutive_breaches = 0

                    is_anom = consecutive_breaches >= self.min_consecutive
                    effective_drift_start = drift_start_ts or win_start
                    metric_ref = make_metric_ref(ds_str, st_str, sid_str, win_start, ws_str)

                    summary = (
                        f"EWMA drift on {metric} ({st_str}:{sid_str}): "
                        f"ewma={z_t:.4g} > UCL={ucl:.4g} (baseline={mu0:.4g}, "
                        f"drift started {effective_drift_start.isoformat()})"
                    )
                    attr = Attribution(
                        feature=f"ewma:{metric}",
                        value=round(z_t, 6),
                        baseline=round(mu0, 6),
                        description=(
                            f"raw={x:.4g}, UCL={ucl:.4g}, L={control_z:.2f}, "
                            f"drift_start={effective_drift_start.isoformat()}"
                        ),
                    )
                    items.append(
                        ScoredItem(
                            dataset=ds_str,
                            detector=self.name,
                            scope=Scope(type=st_str, id=sid_str),
                            window=TimeWindow(start=win_start, end=win_end),
                            score=float(control_z),
                            threshold=float(self.control_limit),
                            is_anomaly=is_anom,
                            signal=f"{metric}_drift",
                            summary=summary,
                            metric_refs=[metric_ref],
                            attributions=[attr],
                            metadata={
                                "metric": metric,
                                "window_size": ws_str,
                                "ewma_value": z_t,
                                "raw_value": x,
                                "baseline_mu0": mu0,
                                "ucl": ucl,
                                "drift_start": effective_drift_start.isoformat(),
                                "consecutive_breaches": consecutive_breaches,
                            },
                        )
                    )

        return items

    def explain(self, item: ScoredItem, **kwargs: Any) -> list[Attribution]:
        return list(item.attributions)
