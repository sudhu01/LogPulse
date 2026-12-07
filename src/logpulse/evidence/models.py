"""Pydantic models for LogPulse anomalies, findings, and verification results."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


class Scope(BaseModel):
    """Entity scope where an anomaly was observed."""

    type: str = Field(..., description="global | service | rack | midplane | nodecard | host | node | instance")
    id: str = Field(..., description="Identifier within the scope type")


class TimeWindow(BaseModel):
    """UTC time interval [start, end]."""

    start: datetime
    end: datetime

    @field_validator("start", "end", mode="after")
    @classmethod
    def _normalize_tz(cls, v: datetime) -> datetime:
        return _ensure_utc(v)

    @model_validator(mode="after")
    def _validate_order(self) -> TimeWindow:
        if self.end < self.start:
            raise ValueError(f"TimeWindow end ({self.end}) cannot precede start ({self.start})")
        return self

    @property
    def duration_seconds(self) -> float:
        return (self.end - self.start).total_seconds()

    def overlaps(self, other: TimeWindow, slack_seconds: float = 0.0) -> bool:
        """Return True if this window overlaps `other` (inclusive, with optional slack)."""
        return (
            self.start.timestamp() <= other.end.timestamp() + slack_seconds
            and other.start.timestamp() <= self.end.timestamp() + slack_seconds
        )

    def contains(self, ts: datetime, slack_seconds: float = 0.0) -> bool:
        t = _ensure_utc(ts).timestamp()
        return (self.start.timestamp() - slack_seconds) <= t <= (self.end.timestamp() + slack_seconds)


class Attribution(BaseModel):
    """Feature attribution (statistical delta, SHAP contribution, or transition detail)."""

    feature: str
    value: float
    baseline: float | None = None
    shap: float | None = None
    template_id: int | None = None
    description: str | None = None


class Anomaly(BaseModel):
    """Evidence object written by detectors and read by agents/graph/eval (ARCHITECTURE §4.3)."""

    anomaly_id: str = ""
    dataset: str
    detector: str
    detectors: list[str] = Field(default_factory=list)
    detector_version: str = "0.1.0"
    scope: Scope
    window: TimeWindow
    score: float
    raw_score: float | None = None
    threshold: float
    signal: str
    summary: str
    attributions: list[Attribution] = Field(default_factory=list)
    log_ids: list[int] = Field(default_factory=list)
    metric_refs: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("created_at", mode="after")
    @classmethod
    def _normalize_created(cls, v: datetime) -> datetime:
        return _ensure_utc(v)

    @model_validator(mode="after")
    def _populate_detectors(self) -> Anomaly:
        if not self.detectors:
            self.detectors = [self.detector]
        if self.raw_score is None:
            self.raw_score = self.score
        return self


class CitedValue(BaseModel):
    """Structured quantitative citation checked by `verify_finding`."""

    anomaly_id: str
    field: str = Field(
        ...,
        description=(
            "Field path on the anomaly, e.g. 'score', 'threshold', 'raw_score', "
            "'attribution:<feature>:value', 'attribution:<feature>:baseline', "
            "'attribution:<feature>:shap', or 'metadata:<key>'."
        ),
    )
    expected: float
    tolerance: float = Field(default=0.05, ge=0.0, description="Allowed relative or absolute tolerance")


class Finding(BaseModel):
    """Agent-written finding backed by cited anomalies and log IDs (ARCHITECTURE §4.4)."""

    finding_id: str = ""
    agent: str
    title: str
    claim: str
    severity: Literal["low", "medium", "high", "critical"] = "medium"
    dataset: str | None = None
    anomaly_ids: list[str] = Field(default_factory=list)
    log_ids: list[int] = Field(default_factory=list)
    cited_values: list[CitedValue] = Field(default_factory=list)
    time_window: TimeWindow | None = None
    status: Literal["proposed", "verified", "rejected"] = "proposed"
    verifier_notes: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("created_at", mode="after")
    @classmethod
    def _normalize_created(cls, v: datetime) -> datetime:
        return _ensure_utc(v)


class VerificationCheck(BaseModel):
    """Single check performed by `verify_finding`."""

    name: str
    passed: bool
    detail: str


class VerificationResult(BaseModel):
    """Aggregate result of verifying a finding's citations."""

    finding_id: str
    valid: bool
    checks: list[VerificationCheck] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    summary: str = ""
