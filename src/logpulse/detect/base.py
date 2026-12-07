"""Base detector protocol, shared scoring record, and window/time utilities (D1.4)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

import pandas as pd
import polars as pl

from logpulse.evidence.models import Anomaly, Attribution, Scope, TimeWindow

WINDOW_DURATIONS: dict[str, timedelta] = {
    "1m": timedelta(minutes=1),
    "5m": timedelta(minutes=5),
    "15m": timedelta(minutes=15),
    "1h": timedelta(hours=1),
    "1d": timedelta(days=1),
}


def window_duration(window_size: str) -> timedelta:
    """Parse window size strings like '1m', '5m', '1h' into a timedelta."""
    if window_size in WINDOW_DURATIONS:
        return WINDOW_DURATIONS[window_size]
    s = window_size.strip().lower()
    if s.endswith("m") and s[:-1].isdigit():
        return timedelta(minutes=int(s[:-1]))
    if s.endswith("h") and s[:-1].isdigit():
        return timedelta(hours=int(s[:-1]))
    if s.endswith("s") and s[:-1].isdigit():
        return timedelta(seconds=int(s[:-1]))
    raise ValueError(f"Unsupported window_size: {window_size!r}")


def ensure_utc_datetime(value: Any) -> datetime:
    """Coerce datetime / pandas Timestamp / numpy datetime64 / ISO string into UTC datetime."""
    if isinstance(value, pd.Timestamp):
        dt = value.to_pydatetime()
    elif isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        dt = pd.Timestamp(value).to_pydatetime()
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def to_polars(df: pl.DataFrame | pd.DataFrame) -> pl.DataFrame:
    """Normalize Polars or Pandas input frames into a Polars DataFrame."""
    if isinstance(df, pl.DataFrame):
        return df
    if isinstance(df, pd.DataFrame):
        return pl.from_pandas(df)
    raise TypeError(f"Expected Polars or Pandas DataFrame, got {type(df)!r}")


def make_metric_ref(
    dataset: str,
    scope_type: str,
    scope_id: str,
    window_start: datetime,
    window_size: str,
) -> str:
    ts_str = ensure_utc_datetime(window_start).strftime("%Y-%m-%dT%H:%M")
    return f"{dataset}/{scope_type}/{scope_id}/{ts_str}/{window_size}"


@dataclass(slots=True)
class ScoredItem:
    """Uniform detector output for a scored window or session."""

    dataset: str
    detector: str
    scope: Scope
    window: TimeWindow
    score: float
    threshold: float
    is_anomaly: bool
    signal: str
    summary: str = ""
    metric_refs: list[str] = field(default_factory=list)
    log_ids: list[int] = field(default_factory=list)
    attributions: list[Attribution] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class Detector(ABC):
    """Common interface for all LogPulse detectors (ARCHITECTURE §5, PLAN.md D1.4)."""

    name: str = "base"
    version: str = "0.1.0"

    @abstractmethod
    def fit(self, train: Any, **kwargs: Any) -> Detector:
        """Fit baseline statistics or model parameters on training data."""

    @abstractmethod
    def score(self, data: Any, **kwargs: Any) -> list[ScoredItem]:
        """Score every eligible item (window or session) and return ScoredItems."""

    @abstractmethod
    def explain(self, item: ScoredItem, **kwargs: Any) -> list[Attribution]:
        """Return structured attributions explaining why `item` was scored/flagged."""

    def to_evidence(
        self,
        items: list[ScoredItem],
        *,
        only_anomalies: bool = True,
        log_id_resolver: Any | None = None,
    ) -> list[Anomaly]:
        """Convert ScoredItems into `Anomaly` evidence objects."""
        anomalies: list[Anomaly] = []
        for item in items:
            if only_anomalies and not item.is_anomaly:
                continue
            attrs = item.attributions or self.explain(item)
            log_ids = list(item.log_ids)
            if not log_ids and log_id_resolver is not None:
                log_ids = list(log_id_resolver(item))
            anomalies.append(
                Anomaly(
                    anomaly_id="",
                    dataset=item.dataset,
                    detector=self.name,
                    detectors=[self.name],
                    detector_version=self.version,
                    scope=item.scope,
                    window=item.window,
                    score=float(item.score),
                    raw_score=float(item.score),
                    threshold=float(item.threshold),
                    signal=item.signal,
                    summary=item.summary or f"{self.name} flagged {item.signal} on {item.scope.type}:{item.scope.id}",
                    attributions=attrs,
                    log_ids=log_ids,
                    metric_refs=list(item.metric_refs),
                    metadata=dict(item.metadata),
                )
            )
        return anomalies
