"""Deterministic prose & store grounding checks (zero-LLM faithfulness verification).

Extracts entities, IDs, relational pairs, negative/universal claims, and quantitative claims
from free text (Finding.claim, AgentEvent text/done outputs) and verifies them against
EvidenceStore, DuckDB (events, templates, window_metrics, predictions), and the knowledge graph.

Never reads ground-truth evaluation labels.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal

import duckdb
import networkx as nx
from pydantic import BaseModel, Field

from logpulse.evidence.models import (
    Anomaly,
    MetricCitation,
    PredictionCitation,
    TimeWindow,
)

if TYPE_CHECKING:
    from logpulse.evidence.store import EvidenceStore

EventLookupFn = Callable[[list[int], str | None], dict[int, dict[str, Any]]]
PredictionLookupFn = Callable[[PredictionCitation], dict[str, Any] | None]
MetricLookupFn = Callable[[MetricCitation], dict[str, Any] | None]

CheckCategory = Literal[
    "entity_existence",
    "timestamp_range",
    "relational",
    "prediction_citation",
    "metric_citation",
    "sql_negative_claim",
    "sql_quantitative_claim",
]

# Allowed scalar/categorical columns on `predictions`
PREDICTION_SCALAR_FIELDS: frozenset[str] = frozenset(
    {
        "probability",
        "threshold",
        "estimated_lead_time_min",
        "current_error_rate",
        "error_rate_ewma",
        "error_rate_slope_1w",
        "det_n_flagged",
        "n_affected_racks",
    }
)
PREDICTION_CATEGORICAL_FIELDS: frozenset[str] = frozenset(
    {
        "risk_level",
        "is_alarm",
        "model_backend",
    }
)

# Whitelisted metric columns for prose metric=value extraction
KNOWN_METRIC_COLUMNS: frozenset[str] = frozenset(
    {
        "n_events",
        "n_error",
        "error_rate",
        "n_unique_templates",
        "n_new_templates",
        "latency_p50",
        "latency_p95",
        "latency_max",
        "http_5xx",
    }
)

KNOWN_BGL_SERVICES: frozenset[str] = frozenset(
    {
        "KERNEL",
        "APP",
        "MMCS",
        "DISCOVERY",
        "LINKCARD",
        "HARDWARE",
        "MONITOR",
        "CIOD",
        "SERV_NET",
        "BGLMASTER",
    }
)
KNOWN_OPENSTACK_SERVICES: frozenset[str] = frozenset(
    {
        "nova-api",
        "nova-compute",
        "nova-scheduler",
        "nova-metadata",
        "nova-conductor",
    }
)

# ---- Regex patterns ----

_ANOMALY_ID_RE = re.compile(r"\bA-(?:[a-z0-9_]+)-\d{3,}\b")
_FINDING_ID_RE = re.compile(r"\bF-\d{4,}\b")
_BGL_HOST_RE = re.compile(r"\bR\d{2}-M\d-N[0-9A-F]-[CI]:J\d{2}-U\d{2}\b")
_BGL_NODECARD_RE = re.compile(r"\bR\d{2}-M\d-N[0-9A-F]\b(?![-\w:])")
_BGL_MIDPLANE_RE = re.compile(r"\bR\d{2}-M\d\b(?![-\w:])")
_BGL_RACK_RE = re.compile(r"(?<![A-Za-z0-9_-])(R\d{2})\b(?!-M\d)")
_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    re.IGNORECASE,
)

# Template references: E142, tpl:E142, template 427, templates 592/593, template #142
_TEMPLATE_E_RE = re.compile(r"(?<![0-9A-Za-z.])(?:tpl:)?E(\d{1,5})\b")
_TEMPLATE_PHRASE_RE = re.compile(
    r"\btemplates?\s+(?:(?:id|ids|#)\s*)?((?:(?:#|E)?\d{1,5})(?:\s*(?:,|/|and)\s*(?:#|E)?\d{1,5})*)",
    re.IGNORECASE,
)

# Explicit event / log ID references
_EXPLICIT_EVENT_ID_RE = re.compile(r"\b(?:event_id|log_id)\s*[:=]\s*(\d{1,12})\b", re.IGNORECASE)
_CONTEXT_EVENT_LIST_RE = re.compile(
    r"\b(?:sample\s+lines?|log[_\s]+ids?|event[_\s]+ids?|e\.g\.?)\s*[:(]?\s*"
    r"(\d{4,12}(?:\s*(?:[-–,]|and)\s*\d{4,12})*)",
    re.IGNORECASE,
)

# ISO timestamps & dates & HH:MM ranges
_ISO_TS_RE = re.compile(
    r"\b(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)(Z|[+-]\d{2}:?\d{2})?\b"
)
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_TIME_RANGE_RE = re.compile(
    r"(?:(\d{4}-\d{2}-\d{2})[T ])?(\d{2}:\d{2}(?::\d{2})?)\s*(?:UTC\s*)?(?:[-–]|to|->)\s*"
    r"(?:(\d{4}-\d{2}-\d{2})[T ])?(\d{2}:\d{2}(?::\d{2})?)",
    re.IGNORECASE,
)

# Anomaly-to-scope pairing patterns in prose
_ANOMALY_SCOPE_AFTER_RE = re.compile(
    r"\b(A-(?:[a-z0-9_]+)-\d{3,})\s*(?:\(\s*|on\s+|for\s+|in\s+)"
    r"(?:(rack|service|host|node|instance)\s*:?\s*)?"
    r"(R\d{2}-M\d-N[0-9A-F]-[CI]:J\d{2}-U\d{2}|R\d{2}-M\d-N[0-9A-F]|R\d{2}-M\d|R\d{2}|"
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|"
    r"KERNEL|APP|MMCS|DISCOVERY|LINKCARD|HARDWARE|MONITOR|CIOD|nova-[a-z-]+)\b",
    re.IGNORECASE,
)
_ANOMALY_SCOPE_BEFORE_RE = re.compile(
    r"\b(?:(rack|service|host|node|instance)\s+)?"
    r"(R\d{2}|KERNEL|APP|MMCS|DISCOVERY|LINKCARD|HARDWARE|MONITOR|CIOD|nova-[a-z-]+)\s+"
    r"(A-(?:[a-z0-9_]+)-\d{3,})\b",
)

# Negative / universal log-level claims (e.g. "No FATAL events on R75 in 06:30-09:00")
_NEGATIVE_LEVEL_RE = re.compile(
    r"\b(?:no|zero|0)\s+(FATAL|ERROR|WARN|WARNING|SEVERE|FAILURE)\s+"
    r"(?:events?|logs?|lines?|messages?)"
    r"(?:\s+(?:on|in|for|at|from)\s+(?:(rack|service|host|node|instance)\s+)?"
    r"(R\d{2}-M\d-N[0-9A-F]-[CI]:J\d{2}-U\d{2}|R\d{2}|"
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|"
    r"KERNEL|APP|MMCS|DISCOVERY|LINKCARD|HARDWARE|MONITOR|CIOD|nova-[a-z-]+))?"
    r"(?:\s+(?:in|during|between|from|over)\s+([^.;,\n)]{3,64}))?",
    re.IGNORECASE,
)

# Metric key=value claims (e.g. n_events=1415, error_rate=0.61)
_METRIC_KV_RE = re.compile(
    r"\b(n_events|n_error|error_rate|n_unique_templates|n_new_templates|"
    r"latency_p50|latency_p95|latency_max|http_5xx)\s*[:=]\s*"
    r"(~)?(\d[\d,]*(?:\.\d+)?)([kKmM])?\b"
)

# Dataset-level totals in overview / summary prose or markdown tables
_TOTAL_LINES_RE = re.compile(
    r"(?:(~|about|approx\.?|approximately)\s*)?\*{0,2}(\d[\d,]*(?:\.\d+)?)\s*(k|m|million)?\s+"
    r"(?:total\s+)?(?:system\s+|log\s+)lines?\*{0,2}\b|"
    r"\|\s*Log\s+lines\s*\|\s*\*{0,2}(\d[\d,]+)\*{0,2}\s*\|",
    re.IGNORECASE,
)
_TOTAL_RACKS_RE = re.compile(
    r"(?:(?:dataset|overview|hosts\s+in|total(?:\s+of)?|log\s+lines[^.\n]{0,80}?)\s*\*{0,2}(\d[\d,]*)\s+racks?\*{0,2}\b)|"
    r"\|\s*Racks\s*\|\s*\*{0,2}(\d[\d,]+)\*{0,2}\s*\|",
    re.IGNORECASE,
)
_TOTAL_TEMPLATES_RE = re.compile(
    r"(?<!new )(?<!unique )(?<!rare )(?<!top )"
    r"\*{0,2}(\d[\d,]*)\s+(?:Drain3\s+|log\s+)?templates\*{0,2}\b|"
    r"\|\s*(?:Drain3\s+)?Templates\s*\|\s*\*{0,2}(\d[\d,]+)\*{0,2}\s*\|",
    re.IGNORECASE,
)
_TOTAL_ANOMALIES_RE = re.compile(
    r"(?:flagged|total|has|contains)\s+\*{0,2}(\d[\d,]*)\s+anomalies\*{0,2}\b|"
    r"\*{0,2}(\d[\d,]*)\s+anomalies\*{0,2}\s+in\s+the\s+evidence\s+store\b|"
    r"\|\s*Anomalies\s*\|\s*\*{0,2}(\d[\d,]+)\*{0,2}\s*\|",
    re.IGNORECASE,
)

# Scoped event count claims (e.g., "633 events at 06:45", "~39.4k events", "2048 events")
_SCOPED_EVENTS_COUNT_RE = re.compile(
    r"(?:(~|about|approx\.?|approximately)\s*)?(\d[\d,]*(?:\.\d+)?)([kKmM])?\s+events\b"
    r"(?:\s+at\s+(\d{2}:\d{2}))?",
    re.IGNORECASE,
)


class ExtractedEntities(BaseModel):
    """Structured entities and IDs regex-extracted from free-text LLM output."""

    anomaly_ids: list[str] = Field(default_factory=list)
    finding_ids: list[str] = Field(default_factory=list)
    template_ids: list[int] = Field(default_factory=list)
    event_ids: list[int] = Field(default_factory=list)
    racks: list[str] = Field(default_factory=list)
    midplanes: list[str] = Field(default_factory=list)
    nodecards: list[str] = Field(default_factory=list)
    hosts: list[str] = Field(default_factory=list)
    instances: list[str] = Field(default_factory=list)
    services: list[str] = Field(default_factory=list)
    timestamps: list[datetime] = Field(default_factory=list)
    inferred_windows: list[TimeWindow] = Field(default_factory=list)


class GroundingCheck(BaseModel):
    """Single deterministic faithfulness check against stored data."""

    name: str
    category: CheckCategory
    passed: bool
    claim_text: str = ""
    detail: str = ""
    expected: Any = None
    actual: Any = None


class ProseGroundingResult(BaseModel):
    """Aggregate result of deterministic prose and store grounding checks."""

    dataset: str | None = None
    valid: bool
    grounding_score: float
    extracted: ExtractedEntities = Field(default_factory=ExtractedEntities)
    checks: list[GroundingCheck] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


# ---- Utility helpers ----


def _dedupe(items: list[Any]) -> list[Any]:
    seen: set[Any] = set()
    out: list[Any] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _values_match(actual: float, expected: float, tolerance: float) -> bool:
    if math.isnan(actual) or math.isnan(expected):
        return False
    abs_diff = abs(actual - expected)
    rel_limit = tolerance * max(abs(actual), abs(expected), 1.0)
    return abs_diff <= max(tolerance, rel_limit)


def _parse_scaled_number(num_str: str, suffix: str | None) -> float:
    val = float(num_str.replace(",", ""))
    if suffix:
        s = suffix.lower()
        if s == "k":
            val *= 1_000.0
        elif s in ("m", "million"):
            val *= 1_000_000.0
    return val


def _parse_iso_datetime(date_str: str, time_str: str, tz_str: str | None = None) -> datetime | None:
    try:
        iso = f"{date_str}T{time_str}"
        if tz_str:
            iso += "+00:00" if tz_str == "Z" else tz_str
        dt = datetime.fromisoformat(iso)
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    except ValueError:
        return None


def _parse_hhmm_on_date(anchor: date, hhmm: str) -> datetime | None:
    parts = hhmm.split(":")
    try:
        h = int(parts[0])
        m = int(parts[1])
        s = int(parts[2]) if len(parts) >= 3 else 0
        if not (0 <= h <= 23 and 0 <= m <= 59 and 0 <= s <= 59):
            return None
        return datetime(anchor.year, anchor.month, anchor.day, h, m, s, tzinfo=UTC)
    except (ValueError, IndexError):
        return None


def _has_view(con: duckdb.DuckDBPyConnection | None, view_name: str) -> bool:
    if con is None:
        return False
    rows = con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_name = ?",
        [view_name],
    ).fetchall()
    return len(rows) > 0


def _table_columns(con: duckdb.DuckDBPyConnection, view_name: str) -> set[str]:
    rows = con.execute(f"DESCRIBE {view_name}").fetchall()
    return {str(r[0]) for r in rows if str(r[0]).lower() != "label"}


def _infer_dataset(
    text: str,
    extracted: ExtractedEntities,
    store: EvidenceStore | None = None,
    explicit_dataset: str | None = None,
) -> str | None:
    if explicit_dataset:
        return explicit_dataset.lower().strip()
    if store is not None:
        ds_set: set[str] = set()
        for aid in extracted.anomaly_ids:
            anom = store.get_anomaly(aid)
            if anom is not None:
                ds_set.add(anom.dataset)
        if len(ds_set) == 1:
            return next(iter(ds_set))
    for aid in extracted.anomaly_ids:
        if aid.startswith("A-bgl-"):
            return "bgl"
        if aid.startswith("A-os-"):
            return "openstack"
    if extracted.racks or extracted.hosts or extracted.midplanes or extracted.nodecards:
        return "bgl"
    if extracted.instances or any(s.startswith("nova-") for s in extracted.services):
        return "openstack"
    lower = text.lower()
    has_bgl = bool(re.search(r"\bbgl\b", lower))
    has_os = bool(re.search(r"\bopenstack\b", lower))
    if has_bgl and not has_os:
        return "bgl"
    if has_os and not has_bgl:
        return "openstack"
    return None


def _split_clauses(text: str) -> list[str]:
    """Split prose into sentence/line clauses for local relational & SQL claim checks."""
    # Preserve decimals (0.81 has no space after '.') and abbreviations (e.g., i.e., approx.)
    raw_lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    clauses: list[str] = []
    for ln in raw_lines:
        parts = re.split(r"(?<!e\.g)(?<!i\.e)(?<!approx)\.\s+|;\s+", ln)
        for p in parts:
            p = p.strip()
            if p:
                clauses.append(p)
    return clauses


def _nearest_date(text: str, reference_window: TimeWindow | None = None) -> date | None:
    m = _DATE_RE.search(text)
    if m:
        try:
            return date.fromisoformat(m.group(1))
        except ValueError:
            pass
    if reference_window is not None:
        return reference_window.start.date()
    return None


def _parse_window_from_clause(
    clause: str,
    fallback_date: date | None,
    reference_window: TimeWindow | None = None,
) -> TimeWindow | None:
    m = _TIME_RANGE_RE.search(clause)
    if m:
        d1_str, t1_str, d2_str, t2_str = m.group(1), m.group(2), m.group(3), m.group(4)
        d1 = date.fromisoformat(d1_str) if d1_str else fallback_date
        d2 = date.fromisoformat(d2_str) if d2_str else d1
        if d1 is not None and d2 is not None:
            dt1 = _parse_hhmm_on_date(d1, t1_str)
            dt2 = _parse_hhmm_on_date(d2, t2_str)
            if dt1 is not None and dt2 is not None:
                if dt2 < dt1 and d2_str is None:
                    dt2 = dt2 + timedelta(days=1)
                if dt2 >= dt1:
                    return TimeWindow(start=dt1, end=dt2)
    return reference_window


# ---- 1. Entity & ID Extraction ----


def extract_prose_entities(
    text: str,
    *,
    reference_window: TimeWindow | None = None,
) -> ExtractedEntities:
    """Deterministically extract LogPulse IDs, entities, and timestamps from free text."""
    if not text:
        return ExtractedEntities()

    anomaly_ids = _dedupe(_ANOMALY_ID_RE.findall(text))
    finding_ids = _dedupe(_FINDING_ID_RE.findall(text))

    hosts = _dedupe(_BGL_HOST_RE.findall(text))
    nodecards = _dedupe([m for m in _BGL_NODECARD_RE.findall(text) if not any(m in h for h in hosts)])
    midplanes = _dedupe(
        [
            m
            for m in _BGL_MIDPLANE_RE.findall(text)
            if not any(m in h for h in hosts) and not any(m in nc for nc in nodecards)
        ]
    )
    racks = _dedupe(_BGL_RACK_RE.findall(text))
    instances = _dedupe([u.lower() for u in _UUID_RE.findall(text)])

    # Template IDs
    tpl_ids: list[int] = []
    for m in _TEMPLATE_E_RE.finditer(text):
        tpl_ids.append(int(m.group(1)))
    for m in _TEMPLATE_PHRASE_RE.finditer(text):
        for num_str in re.findall(r"\d{1,5}", m.group(1)):
            tpl_ids.append(int(num_str))
    template_ids = _dedupe(tpl_ids)

    # Event / log IDs (avoid confusing calendar years like 2005 in dates)
    date_spans = [m.span() for m in _DATE_RE.finditer(text)]

    def _overlaps_date(pos: int) -> bool:
        return any(s <= pos < e for s, e in date_spans)

    ev_ids: list[int] = []
    for m in _EXPLICIT_EVENT_ID_RE.finditer(text):
        ev_ids.append(int(m.group(1)))
    for m in _CONTEXT_EVENT_LIST_RE.finditer(text):
        base = m.start(1)
        for nm in re.finditer(r"\d{4,12}", m.group(1)):
            if _overlaps_date(base + nm.start()):
                continue
            val = int(nm.group(0))
            if 1900 <= val <= 2100:
                continue
            ev_ids.append(val)
    event_ids = _dedupe(ev_ids)

    # Services
    services_found: list[str] = []
    for svc in sorted(KNOWN_OPENSTACK_SERVICES):
        if re.search(rf"\b{re.escape(svc)}\b", text, re.IGNORECASE):
            services_found.append(svc)
    for svc in sorted(KNOWN_BGL_SERVICES):
        if re.search(rf"\b{re.escape(svc)}\b", text):
            services_found.append(svc)
    services = _dedupe(services_found)

    # Timestamps and inferred time windows
    timestamps: list[datetime] = []
    for m in _ISO_TS_RE.finditer(text):
        dt = _parse_iso_datetime(m.group(1), m.group(2), m.group(3))
        if dt is not None:
            timestamps.append(dt)
    timestamps = _dedupe(timestamps)

    anchor = _nearest_date(text, reference_window=reference_window)
    windows: list[TimeWindow] = []
    for m in _TIME_RANGE_RE.finditer(text):
        d1_str, t1_str, d2_str, t2_str = m.group(1), m.group(2), m.group(3), m.group(4)
        d1 = date.fromisoformat(d1_str) if d1_str else anchor
        d2 = date.fromisoformat(d2_str) if d2_str else d1
        if d1 is None or d2 is None:
            continue
        dt1 = _parse_hhmm_on_date(d1, t1_str)
        dt2 = _parse_hhmm_on_date(d2, t2_str)
        if dt1 is None or dt2 is None:
            continue
        if dt2 < dt1 and d2_str is None:
            dt2 = dt2 + timedelta(days=1)
        if dt2 >= dt1:
            tw = TimeWindow(start=dt1, end=dt2)
            if tw not in windows:
                windows.append(tw)

    return ExtractedEntities(
        anomaly_ids=anomaly_ids,
        finding_ids=finding_ids,
        template_ids=template_ids,
        event_ids=event_ids,
        racks=racks,
        midplanes=midplanes,
        nodecards=nodecards,
        hosts=hosts,
        instances=instances,
        services=services,
        timestamps=timestamps,
        inferred_windows=windows,
    )


# ---- 2. Structured Prediction & Metric Citation Verification ----


def _lookup_prediction_duckdb(
    con: duckdb.DuckDBPyConnection,
    cit: PredictionCitation,
) -> dict[str, Any] | None:
    if not _has_view(con, "predictions"):
        return None
    row = con.execute(
        """
        SELECT
            dataset, scope_type, scope_id, window_start, horizon_minutes,
            probability, threshold, is_alarm, risk_level, estimated_lead_time_min,
            model_backend, top_drivers_json, current_error_rate, error_rate_ewma,
            error_rate_slope_1w, det_n_flagged, n_affected_racks
        FROM predictions
        WHERE dataset = ?
          AND scope_type = ?
          AND scope_id = ?
          AND horizon_minutes = ?
          AND window_start = ?
        LIMIT 1
        """,
        [
            cit.dataset.lower().strip(),
            cit.scope_type.lower().strip(),
            cit.scope_id.strip(),
            int(cit.horizon_minutes),
            cit.window_start,
        ],
    ).fetchone()
    if row is None:
        return None
    cols = [
        "dataset",
        "scope_type",
        "scope_id",
        "window_start",
        "horizon_minutes",
        "probability",
        "threshold",
        "is_alarm",
        "risk_level",
        "estimated_lead_time_min",
        "model_backend",
        "top_drivers_json",
        "current_error_rate",
        "error_rate_ewma",
        "error_rate_slope_1w",
        "det_n_flagged",
        "n_affected_racks",
    ]
    return dict(zip(cols, row, strict=True))


def _extract_prediction_field(row: dict[str, Any], field_path: str) -> Any:
    if field_path in PREDICTION_SCALAR_FIELDS or field_path in PREDICTION_CATEGORICAL_FIELDS:
        return row.get(field_path)
    if field_path.startswith("driver:"):
        parts = field_path.split(":")
        if len(parts) < 3:
            return None
        attr_field = parts[-1]
        feature_name = ":".join(parts[1:-1])
        raw_drivers = row.get("top_drivers_json")
        if raw_drivers is None:
            raw_drivers = row.get("drivers")
        if isinstance(raw_drivers, str):
            try:
                drivers = json.loads(raw_drivers)
            except Exception:
                drivers = []
        elif isinstance(raw_drivers, list):
            drivers = raw_drivers
        else:
            drivers = []
        for drv in drivers:
            if isinstance(drv, dict) and str(drv.get("feature", "")) == feature_name:
                return drv.get(attr_field)
    return None


def verify_prediction_citations(
    citations: list[PredictionCitation],
    *,
    con: duckdb.DuckDBPyConnection | None = None,
    prediction_lookup: PredictionLookupFn | None = None,
) -> tuple[GroundingCheck | None, list[str]]:
    """Verify structured `PredictionCitation` items against `predictions.parquet`."""
    if not citations:
        return None, []

    lookup_fn: PredictionLookupFn | None = prediction_lookup
    if lookup_fn is None and con is not None and _has_view(con, "predictions"):
        lookup_fn = lambda c: _lookup_prediction_duckdb(con, c)  # noqa: E731

    if lookup_fn is None:
        issue = "Predictions store is unavailable to verify prediction_citations."
        return (
            GroundingCheck(
                name="prediction_citations_match",
                category="prediction_citation",
                passed=False,
                detail=issue,
            ),
            [issue],
        )

    mismatches: list[str] = []
    for cit in citations:
        row = lookup_fn(cit)
        ref = f"{cit.dataset}/{cit.scope_type}:{cit.scope_id}@{cit.window_start.isoformat()}(H={cit.horizon_minutes}m).{cit.field}"
        if row is None:
            mismatches.append(f"{ref}: prediction row not found")
            continue
        actual = _extract_prediction_field(row, cit.field)
        if actual is None:
            mismatches.append(f"{ref}: field not found on prediction row")
            continue
        if isinstance(cit.expected, bool):
            if bool(actual) != cit.expected:
                mismatches.append(f"{ref}: cited {cit.expected} != stored {bool(actual)}")
        elif isinstance(cit.expected, str):
            if str(actual).strip().lower() != cit.expected.strip().lower():
                mismatches.append(f"{ref}: cited {cit.expected!r} != stored {actual!r}")
        else:
            try:
                actual_f = float(actual)
            except (TypeError, ValueError):
                mismatches.append(f"{ref}: stored value {actual!r} is not numeric")
                continue
            if not _values_match(actual_f, float(cit.expected), cit.tolerance):
                mismatches.append(f"{ref}: cited {cit.expected} != stored {actual_f:.6g}")

    passed = len(mismatches) == 0
    return (
        GroundingCheck(
            name="prediction_citations_match",
            category="prediction_citation",
            passed=passed,
            detail=(
                f"All {len(citations)} prediction citation(s) match stored predictions."
                if passed
                else "; ".join(mismatches)
            ),
        ),
        mismatches,
    )


def _lookup_metric_duckdb(
    con: duckdb.DuckDBPyConnection,
    cit: MetricCitation,
) -> dict[str, Any] | None:
    if not _has_view(con, "window_metrics"):
        return None
    cols = _table_columns(con, "window_metrics")
    if cit.metric not in cols:
        return {"__missing_column__": cit.metric}
    row = con.execute(
        f'SELECT "{cit.metric}" FROM window_metrics '
        "WHERE dataset = ? AND scope_type = ? AND scope_id = ? "
        "AND window_size = ? AND window_start = ? LIMIT 1",
        [
            cit.dataset.lower().strip(),
            cit.scope_type.lower().strip(),
            cit.scope_id.strip(),
            cit.window_size.strip(),
            cit.window_start,
        ],
    ).fetchone()
    if row is None:
        return None
    return {cit.metric: row[0]}


def verify_metric_citations(
    citations: list[MetricCitation],
    *,
    con: duckdb.DuckDBPyConnection | None = None,
    metric_lookup: MetricLookupFn | None = None,
) -> tuple[GroundingCheck | None, list[str]]:
    """Verify structured `MetricCitation` items against `window_metrics.parquet`."""
    if not citations:
        return None, []

    lookup_fn: MetricLookupFn | None = metric_lookup
    if lookup_fn is None and con is not None and _has_view(con, "window_metrics"):
        lookup_fn = lambda c: _lookup_metric_duckdb(con, c)  # noqa: E731

    if lookup_fn is None:
        issue = "Window metrics store is unavailable to verify metric_citations."
        return (
            GroundingCheck(
                name="metric_citations_match",
                category="metric_citation",
                passed=False,
                detail=issue,
            ),
            [issue],
        )

    mismatches: list[str] = []
    for cit in citations:
        row = lookup_fn(cit)
        ref = f"{cit.dataset}/{cit.scope_type}:{cit.scope_id}@{cit.window_start.isoformat()}({cit.window_size}).{cit.metric}"
        if row is None:
            mismatches.append(f"{ref}: window_metrics row not found")
            continue
        if "__missing_column__" in row or cit.metric not in row or row[cit.metric] is None:
            mismatches.append(f"{ref}: metric column not found or null")
            continue
        actual_f = float(row[cit.metric])
        if not _values_match(actual_f, float(cit.expected), cit.tolerance):
            mismatches.append(f"{ref}: cited {cit.expected} != stored {actual_f:.6g}")

    passed = len(mismatches) == 0
    return (
        GroundingCheck(
            name="metric_citations_match",
            category="metric_citation",
            passed=passed,
            detail=(
                f"All {len(citations)} metric citation(s) match stored window_metrics."
                if passed
                else "; ".join(mismatches)
            ),
        ),
        mismatches,
    )


# ---- 3. Prose Entity, Timestamp, Relational & SQL Grounding ----


def _entity_exists_in_graph(
    graph: nx.MultiDiGraph | None,
    entity_type: str,
    entity_id: str,
    dataset: str | None,
) -> bool:
    if graph is None:
        return False
    from logpulse.graph.build import make_node_id
    from logpulse.graph.query import resolve_entity

    if dataset:
        nid = make_node_id(entity_type, entity_id, dataset)
        if nid in graph:
            return True
    return resolve_entity(graph, entity_id, dataset=dataset) is not None


def _check_prose_entities(
    extracted: ExtractedEntities,
    *,
    dataset: str | None,
    store: EvidenceStore | None,
    con: duckdb.DuckDBPyConnection | None,
    graph: nx.MultiDiGraph | None,
    events_lookup: EventLookupFn | None,
    self_finding_id: str | None = None,
) -> tuple[list[GroundingCheck], list[str]]:
    checks: list[GroundingCheck] = []
    issues: list[str] = []

    # 3a. Prose anomaly IDs
    if extracted.anomaly_ids and (store is not None or graph is not None):
        missing_aids: list[str] = []
        for aid in extracted.anomaly_ids:
            in_store = store.get_anomaly(aid) is not None if store is not None else False
            in_graph = f"anomaly:{aid}" in graph if graph is not None else False
            if not (in_store or in_graph):
                missing_aids.append(aid)
        ok = len(missing_aids) == 0
        detail = (
            f"All {len(extracted.anomaly_ids)} anomaly ID(s) in prose exist."
            if ok
            else f"Fabricated or missing anomaly ID(s) in prose: {missing_aids}"
        )
        checks.append(
            GroundingCheck(
                name="prose_anomalies_exist",
                category="entity_existence",
                passed=ok,
                detail=detail,
                expected=extracted.anomaly_ids,
                actual=missing_aids if not ok else extracted.anomaly_ids,
            )
        )
        if not ok:
            issues.append(detail)

    # 3b. Prose finding IDs
    fids = [fid for fid in extracted.finding_ids if fid != self_finding_id]
    if fids and store is not None:
        missing_fids = [fid for fid in fids if store.get_finding(fid) is None]
        ok = len(missing_fids) == 0
        detail = (
            f"All {len(fids)} finding ID(s) in prose exist."
            if ok
            else f"Missing finding ID(s) in prose: {missing_fids}"
        )
        checks.append(
            GroundingCheck(
                name="prose_findings_exist",
                category="entity_existence",
                passed=ok,
                detail=detail,
            )
        )
        if not ok:
            issues.append(detail)

    # 3c. Prose template IDs
    if extracted.template_ids:
        has_tpl_view = _has_view(con, "templates")
        if has_tpl_view or graph is not None:
            existing_tids: set[int] = set()
            if has_tpl_view and con is not None:
                marks = ", ".join("?" * len(extracted.template_ids))
                params: list[Any] = list(extracted.template_ids)
                where = f"template_id IN ({marks})"
                if dataset:
                    where += " AND dataset = ?"
                    params.append(dataset)
                rows = con.execute(
                    f"SELECT DISTINCT template_id FROM templates WHERE {where}",
                    params,
                ).fetchall()
                existing_tids.update(int(r[0]) for r in rows)
            if graph is not None:
                for tid in extracted.template_ids:
                    if tid not in existing_tids and _entity_exists_in_graph(
                        graph, "template", str(tid), dataset
                    ):
                        existing_tids.add(tid)
            missing_tids = [t for t in extracted.template_ids if t not in existing_tids]
            ok = len(missing_tids) == 0
            detail = (
                f"All {len(extracted.template_ids)} template ID(s) in prose exist."
                if ok
                else f"Missing template ID(s) in prose: {missing_tids}"
            )
            checks.append(
                GroundingCheck(
                    name="prose_templates_exist",
                    category="entity_existence",
                    passed=ok,
                    detail=detail,
                )
            )
            if not ok:
                issues.append(detail)

    # 3d. Prose event / log IDs
    if extracted.event_ids:
        resolved_ids: set[int] | None = None
        if events_lookup is not None:
            resolved_ids = set(events_lookup(extracted.event_ids, dataset).keys())
        elif _has_view(con, "events") and con is not None:
            marks = ", ".join("?" * len(extracted.event_ids))
            params = list(extracted.event_ids)
            where = f"event_id IN ({marks})"
            if dataset:
                where += " AND dataset = ?"
                params.append(dataset)
            rows = con.execute(
                f"SELECT DISTINCT event_id FROM events WHERE {where}",
                params,
            ).fetchall()
            resolved_ids = {int(r[0]) for r in rows}

        if resolved_ids is not None:
            missing_eids = [eid for eid in extracted.event_ids if eid not in resolved_ids]
            ok = len(missing_eids) == 0
            detail = (
                f"All {len(extracted.event_ids)} event_id(s) in prose exist."
                if ok
                else f"Missing event_id(s) in prose: {missing_eids}"
            )
            checks.append(
                GroundingCheck(
                    name="prose_events_exist",
                    category="entity_existence",
                    passed=ok,
                    detail=detail,
                )
            )
            if not ok:
                issues.append(detail)

    # 3e. Prose racks, midplanes, nodecards, hosts, instances
    entity_groups: list[tuple[str, str, list[str]]] = [
        ("rack", "rack", extracted.racks),
        ("midplane", "midplane", extracted.midplanes),
        ("nodecard", "nodecard", extracted.nodecards),
        ("node", "host", extracted.hosts),
        ("instance", "instance_id", extracted.instances),
    ]
    has_events = _has_view(con, "events")
    ev_cols = _table_columns(con, "events") if (has_events and con is not None) else set()

    for graph_type, col_name, values in entity_groups:
        if not values:
            continue
        can_check_db = has_events and con is not None and col_name in ev_cols
        if not can_check_db and graph is None:
            continue

        found_vals: set[str] = set()
        if can_check_db and con is not None:
            marks = ", ".join("?" * len(values))
            params = list(values)
            where = f"{col_name} IN ({marks})"
            if dataset and "dataset" in ev_cols:
                where += " AND dataset = ?"
                params.append(dataset)
            rows = con.execute(
                f"SELECT DISTINCT {col_name} FROM events WHERE {where}",
                params,
            ).fetchall()
            found_vals.update(str(r[0]) for r in rows if r[0] is not None)
        if graph is not None:
            for val in values:
                if val not in found_vals and _entity_exists_in_graph(graph, graph_type, val, dataset):
                    found_vals.add(val)

        # Case-insensitive comparison for UUID instances
        if graph_type == "instance":
            found_lower = {v.lower() for v in found_vals}
            missing = [v for v in values if v.lower() not in found_lower]
        else:
            missing = [v for v in values if v not in found_vals]

        ok = len(missing) == 0
        detail = (
            f"All {len(values)} {graph_type}(s) in prose exist."
            if ok
            else f"Fabricated or missing {graph_type}(s) in prose: {missing}"
        )
        checks.append(
            GroundingCheck(
                name=f"prose_{graph_type}s_exist",
                category="entity_existence",
                passed=ok,
                detail=detail,
            )
        )
        if not ok:
            issues.append(detail)

    # 3f. Prose timestamps within dataset span
    if extracted.timestamps and has_events and con is not None and "ts" in ev_cols:
        where_ds = "WHERE dataset = ?" if (dataset and "dataset" in ev_cols) else ""
        params = [dataset] if (dataset and "dataset" in ev_cols) else []
        span_row = con.execute(
            f"SELECT MIN(ts), MAX(ts) FROM events {where_ds}",
            params,
        ).fetchone()
        if span_row and span_row[0] is not None and span_row[1] is not None:
            min_ts: datetime = span_row[0]
            max_ts: datetime = span_row[1]
            min_ts = min_ts.replace(tzinfo=UTC) if min_ts.tzinfo is None else min_ts.astimezone(UTC)
            max_ts = max_ts.replace(tzinfo=UTC) if max_ts.tzinfo is None else max_ts.astimezone(UTC)
            slack = timedelta(days=1)
            out_of_range = [
                ts.isoformat()
                for ts in extracted.timestamps
                if ts < (min_ts - slack) or ts > (max_ts + slack)
            ]
            ok = len(out_of_range) == 0
            detail = (
                f"All {len(extracted.timestamps)} prose timestamp(s) fall within dataset span "
                f"[{min_ts.isoformat()}, {max_ts.isoformat()}]."
                if ok
                else f"Prose timestamp(s) outside dataset span [{min_ts.isoformat()}, {max_ts.isoformat()}]: {out_of_range}"
            )
            checks.append(
                GroundingCheck(
                    name="prose_timestamps_in_span",
                    category="timestamp_range",
                    passed=ok,
                    detail=detail,
                )
            )
            if not ok:
                issues.append(detail)

    return checks, issues


def _anomaly_matches_scope(
    anom: Anomaly,
    claimed_scope_id: str,
    graph: nx.MultiDiGraph | None = None,
) -> bool:
    actual_id = anom.scope.id.strip()
    claimed = claimed_scope_id.strip()
    if actual_id.lower() == claimed.lower():
        return True
    # Rack prefix matches node/midplane/nodecard inside that rack (e.g. R23 vs R23-M1-N8-...)
    if re.fullmatch(r"R\d{2}", claimed) and actual_id.startswith(f"{claimed}-"):
        return True
    if re.fullmatch(r"R\d{2}", actual_id) and claimed.startswith(f"{actual_id}-"):
        return True
    # Graph structural check: anomaly observed_on entity or connected via contains
    if graph is not None:
        from logpulse.graph.query import resolve_entity

        anom_nid = f"anomaly:{anom.anomaly_id}"
        target_nid = resolve_entity(graph, claimed, dataset=anom.dataset)
        if anom_nid in graph and target_nid is not None:
            if graph.has_edge(anom_nid, target_nid):
                return True
    return False


def _check_relational_claims(
    text: str,
    *,
    dataset: str | None,
    store: EvidenceStore | None,
    con: duckdb.DuckDBPyConnection | None,
    graph: nx.MultiDiGraph | None,
    reference_window: TimeWindow | None = None,
) -> tuple[list[GroundingCheck], list[str]]:
    checks: list[GroundingCheck] = []
    issues: list[str] = []

    # 1. Anomaly <-> Scope pairings in prose
    if store is not None:
        scope_mismatches: list[str] = []
        n_pairs = 0
        seen_pairs: set[tuple[str, str]] = set()

        for m in _ANOMALY_SCOPE_AFTER_RE.finditer(text):
            aid, scope_id = m.group(1), m.group(3)
            if (aid, scope_id) in seen_pairs:
                continue
            seen_pairs.add((aid, scope_id))
            anom = store.get_anomaly(aid)
            if anom is None:
                continue
            n_pairs += 1
            if not _anomaly_matches_scope(anom, scope_id, graph=graph):
                scope_mismatches.append(
                    f"{aid} paired with {scope_id!r} in prose, but stored scope is {anom.scope.type}:{anom.scope.id}"
                )

        for m in _ANOMALY_SCOPE_BEFORE_RE.finditer(text):
            scope_id, aid = m.group(2), m.group(3)
            if (aid, scope_id) in seen_pairs:
                continue
            seen_pairs.add((aid, scope_id))
            anom = store.get_anomaly(aid)
            if anom is None:
                continue
            n_pairs += 1
            if not _anomaly_matches_scope(anom, scope_id, graph=graph):
                scope_mismatches.append(
                    f"{aid} paired with {scope_id!r} in prose, but stored scope is {anom.scope.type}:{anom.scope.id}"
                )

        if n_pairs > 0:
            ok = len(scope_mismatches) == 0
            detail = (
                f"All {n_pairs} anomaly-scope pairing(s) in prose match stored evidence."
                if ok
                else "; ".join(scope_mismatches)
            )
            checks.append(
                GroundingCheck(
                    name="prose_anomaly_scope_matches",
                    category="relational",
                    passed=ok,
                    detail=detail,
                )
            )
            if not ok:
                issues.extend(scope_mismatches)

    # 2. Entity <-> Template emission claims (checked in DuckDB events / graph)
    has_events = _has_view(con, "events")
    ev_cols = _table_columns(con, "events") if (has_events and con is not None) else set()
    if has_events or graph is not None:
        anchor_date = _nearest_date(text, reference_window=reference_window)
        rel_failures: list[str] = []
        n_rel_checked = 0
        checked_triples: set[tuple[str, str, int]] = set()

        for clause in _split_clauses(text):
            sub_ext = extract_prose_entities(clause, reference_window=reference_window)
            if not sub_ext.template_ids:
                continue
            # Identify unambiguous entity candidates in the clause
            entity_candidates: list[tuple[str, str, str]] = []  # (graph_type, db_col, id)
            if len(sub_ext.hosts) == 1:
                entity_candidates.append(("node", "host", sub_ext.hosts[0]))
            elif len(sub_ext.racks) == 1:
                entity_candidates.append(("rack", "rack", sub_ext.racks[0]))
            if len(sub_ext.instances) == 1:
                entity_candidates.append(("instance", "instance_id", sub_ext.instances[0]))
            if len(sub_ext.services) == 1:
                entity_candidates.append(("service", "service", sub_ext.services[0]))

            if not entity_candidates:
                continue

            # Only check clauses that actually associate entity + template (skip comparative/negated clauses)
            if re.search(r"\b(?:no|not|never|without|zero)\b", clause, re.IGNORECASE):
                continue

            clause_win = _parse_window_from_clause(clause, anchor_date, reference_window=reference_window)

            for gtype, col_name, eid in entity_candidates:
                for tid in sub_ext.template_ids:
                    key = (col_name, eid, tid)
                    if key in checked_triples:
                        continue
                    checked_triples.add(key)
                    verified_rel: bool | None = None

                    if has_events and con is not None and col_name in ev_cols and "template_id" in ev_cols:
                        where = [f"{col_name} = ?", "template_id = ?"]
                        params: list[Any] = [eid, tid]
                        if dataset and "dataset" in ev_cols:
                            where.append("dataset = ?")
                            params.append(dataset)
                        if clause_win is not None and "ts" in ev_cols:
                            where.append("ts >= ? AND ts <= ?")
                            params.extend([clause_win.start, clause_win.end])
                        cnt_row = con.execute(
                            f"SELECT COUNT(*) FROM events WHERE {' AND '.join(where)}",
                            params,
                        ).fetchone()
                        cnt = int(cnt_row[0]) if cnt_row else 0
                        verified_rel = cnt > 0
                    elif graph is not None and dataset is not None:
                        from logpulse.graph.build import make_node_id

                        src_nid = make_node_id(gtype, eid, dataset)
                        dst_nid = make_node_id("template", tid, dataset)
                        if src_nid in graph and dst_nid in graph:
                            if graph.has_edge(src_nid, dst_nid, key="emits"):
                                verified_rel = True
                            elif gtype == "rack":
                                # Rack -> midplane/nodecard/node -> emits template
                                verified_rel = False
                                stack = [src_nid]
                                visited = {src_nid}
                                while stack and not verified_rel:
                                    cur = stack.pop()
                                    if graph.has_edge(cur, dst_nid, key="emits"):
                                        verified_rel = True
                                        break
                                    for _, nxt, k in graph.out_edges(cur, keys=True):
                                        if k == "contains" and nxt not in visited:
                                            visited.add(nxt)
                                            stack.append(nxt)
                            else:
                                verified_rel = False

                    if verified_rel is not None:
                        n_rel_checked += 1
                        if not verified_rel:
                            win_note = (
                                f" in [{clause_win.start.isoformat()}, {clause_win.end.isoformat()}]"
                                if clause_win is not None
                                else ""
                            )
                            rel_failures.append(
                                f"{col_name}={eid} did not emit template E{tid}{win_note}"
                            )

        if n_rel_checked > 0:
            ok = len(rel_failures) == 0
            detail = (
                f"All {n_rel_checked} entity-template emission relation(s) verified."
                if ok
                else "; ".join(rel_failures)
            )
            checks.append(
                GroundingCheck(
                    name="prose_entity_template_relations",
                    category="relational",
                    passed=ok,
                    detail=detail,
                )
            )
            if not ok:
                issues.extend(rel_failures)

    return checks, issues


def _check_negative_claims_sql(
    text: str,
    *,
    dataset: str | None,
    con: duckdb.DuckDBPyConnection | None,
    reference_window: TimeWindow | None = None,
) -> tuple[list[GroundingCheck], list[str]]:
    """Verify negative/universal log-level claims like 'No FATAL events on R75 in 06:30-09:00' via DuckDB."""
    if not _has_view(con, "events") or con is None:
        return [], []

    ev_cols = _table_columns(con, "events")
    if "level" not in ev_cols:
        return [], []

    checks: list[GroundingCheck] = []
    issues: list[str] = []
    anchor_date = _nearest_date(text, reference_window=reference_window)
    text_ext = extract_prose_entities(text, reference_window=reference_window)

    for idx, clause in enumerate(_split_clauses(text)):
        for m in _NEGATIVE_LEVEL_RE.finditer(clause):
            level = m.group(1).upper()
            scope_id = m.group(3)
            time_phrase = m.group(4)

            # Determine scope filter
            scope_col: str | None = None
            scope_val: str | None = None
            if scope_id:
                if _BGL_HOST_RE.fullmatch(scope_id):
                    scope_col, scope_val = "host", scope_id
                elif re.fullmatch(r"R\d{2}", scope_id):
                    scope_col, scope_val = "rack", scope_id
                elif _UUID_RE.fullmatch(scope_id):
                    scope_col, scope_val = "instance_id", scope_id.lower()
                else:
                    scope_col, scope_val = "service", scope_id
            else:
                # Infer unambiguous scope from the same clause if present
                sub = extract_prose_entities(clause, reference_window=reference_window)
                if len(sub.racks) == 1:
                    scope_col, scope_val = "rack", sub.racks[0]
                elif len(sub.services) == 1:
                    scope_col, scope_val = "service", sub.services[0]
                elif len(sub.instances) == 1:
                    scope_col, scope_val = "instance_id", sub.instances[0]
                elif len(text_ext.racks) == 1 and len(text_ext.services) == 0:
                    scope_col, scope_val = "rack", text_ext.racks[0]

            # Determine time window
            tw: TimeWindow | None = None
            if time_phrase:
                tw = _parse_window_from_clause(time_phrase, anchor_date, reference_window=None)
            if tw is None:
                tw = _parse_window_from_clause(clause, anchor_date, reference_window=reference_window)

            # Require at least a scope or time window so we don't misinterpret generic statements
            if scope_col is None and tw is None:
                continue
            if scope_col is not None and scope_col not in ev_cols:
                continue

            where = ["UPPER(level) = ?"]
            params: list[Any] = [level]
            if dataset and "dataset" in ev_cols:
                where.append("dataset = ?")
                params.append(dataset)
            if scope_col is not None and scope_val is not None:
                where.append(f"{scope_col} = ?")
                params.append(scope_val)
            if tw is not None and "ts" in ev_cols:
                where.append("ts >= ? AND ts <= ?")
                params.extend([tw.start, tw.end])

            cnt_row = con.execute(
                f"SELECT COUNT(*) FROM events WHERE {' AND '.join(where)}",
                params,
            ).fetchone()
            actual_cnt = int(cnt_row[0]) if cnt_row else 0
            passed = actual_cnt == 0

            scope_desc = f"{scope_col}={scope_val}" if scope_col else "dataset-wide"
            win_desc = f" [{tw.start.isoformat()}..{tw.end.isoformat()}]" if tw else ""
            claim_snippet = m.group(0).strip()
            detail = (
                f"Confirmed 0 {level} events on {scope_desc}{win_desc}."
                if passed
                else f"Contradicted negative claim '{claim_snippet}': found {actual_cnt} {level} event(s) on {scope_desc}{win_desc}."
            )
            checks.append(
                GroundingCheck(
                    name=f"sql_negative_claim_{idx}",
                    category="sql_negative_claim",
                    passed=passed,
                    claim_text=claim_snippet,
                    detail=detail,
                    expected=0,
                    actual=actual_cnt,
                )
            )
            if not passed:
                issues.append(detail)

    return checks, issues


def _resolve_scope_for_clause(
    clause: str,
    store: EvidenceStore | None,
) -> tuple[str | None, str | None, TimeWindow | None]:
    """Infer (scope_type, scope_id, anomaly_window) from a clause."""
    sub = extract_prose_entities(clause)
    # If clause mentions a specific anomaly_id in store, prefer its scope + window
    if store is not None and len(sub.anomaly_ids) == 1:
        anom = store.get_anomaly(sub.anomaly_ids[0])
        if anom is not None:
            return anom.scope.type, anom.scope.id, anom.window
    if len(sub.racks) == 1:
        return "rack", sub.racks[0], None
    if len(sub.services) == 1:
        return "service", sub.services[0], None
    if re.search(r"\bglobal\b", clause, re.IGNORECASE):
        return "global", "all", None
    return None, None, None


def _check_quantitative_claims_sql(
    text: str,
    *,
    dataset: str | None,
    store: EvidenceStore | None,
    con: duckdb.DuckDBPyConnection | None,
    reference_window: TimeWindow | None = None,
) -> tuple[list[GroundingCheck], list[str]]:
    """Verify dataset totals and scoped window_metrics / event-count claims via DuckDB."""
    checks: list[GroundingCheck] = []
    issues: list[str] = []

    has_events = _has_view(con, "events")
    has_templates = _has_view(con, "templates")
    has_wm = _has_view(con, "window_metrics")
    ev_cols = _table_columns(con, "events") if (has_events and con is not None) else set()
    wm_cols = _table_columns(con, "window_metrics") if (has_wm and con is not None) else set()

    # 1. Dataset overview totals (e.g. "4,747,963 log lines", "64 racks", "610 templates", "4,211 anomalies")
    if dataset:
        if has_events and con is not None:
            for m in _TOTAL_LINES_RE.finditer(text):
                if m.group(4):
                    approx_flag = False
                    expected = float(m.group(4).replace(",", ""))
                    scaled = False
                else:
                    approx_flag = bool(m.group(1))
                    expected = _parse_scaled_number(m.group(2), m.group(3))
                    scaled = bool(m.group(3))
                # Only treat large counts or explicit "log lines" dataset totals (>= 100 or M/k scaled)
                if expected < 100:
                    continue
                tol = 0.05 if approx_flag or scaled else 0.01
                row = con.execute(
                    "SELECT COUNT(*) FROM events WHERE dataset = ?",
                    [dataset],
                ).fetchone()
                actual = float(row[0]) if row else 0.0
                ok = _values_match(actual, expected, tol)
                detail = (
                    f"Dataset '{dataset}' line count matches ({int(actual):,} vs claimed {m.group(0).strip()})."
                    if ok
                    else f"Dataset '{dataset}' line count mismatch: claimed {m.group(0).strip()} ({expected:,.0f}) != actual {int(actual):,}."
                )
                checks.append(
                    GroundingCheck(
                        name="sql_dataset_line_count",
                        category="sql_quantitative_claim",
                        passed=ok,
                        claim_text=m.group(0).strip(),
                        detail=detail,
                        expected=expected,
                        actual=actual,
                    )
                )
                if not ok:
                    issues.append(detail)
                break

            if "rack" in ev_cols and dataset == "bgl":
                for m in _TOTAL_RACKS_RE.finditer(text):
                    raw_num = m.group(1) or m.group(2)
                    if not raw_num:
                        continue
                    expected = float(raw_num.replace(",", ""))
                    if expected < 10:
                        continue
                    row = con.execute(
                        "SELECT COUNT(DISTINCT rack) FROM events WHERE dataset = ? AND rack IS NOT NULL AND rack != ''",
                        [dataset],
                    ).fetchone()
                    actual = float(row[0]) if row else 0.0
                    if actual <= 0:
                        continue
                    ok = _values_match(actual, expected, 0.02)
                    detail = (
                        f"Dataset '{dataset}' rack count matches ({int(actual)} vs claimed {int(expected)})."
                        if ok
                        else f"Dataset '{dataset}' rack count mismatch: claimed {int(expected)} != actual {int(actual)}."
                    )
                    checks.append(
                        GroundingCheck(
                            name="sql_dataset_rack_count",
                            category="sql_quantitative_claim",
                            passed=ok,
                            claim_text=m.group(0).strip(),
                            detail=detail,
                            expected=expected,
                            actual=actual,
                        )
                    )
                    if not ok:
                        issues.append(detail)
                    break

        if has_templates and con is not None:
            for m in _TOTAL_TEMPLATES_RE.finditer(text):
                raw_num = m.group(1) or m.group(2)
                if not raw_num:
                    continue
                prefix = text[max(0, m.start() - 32) : m.start()].lower()
                if any(w in prefix for w in ("new", "unique", "rare", "top", "only", "most", "both", "these")):
                    continue
                expected = float(raw_num.replace(",", ""))
                if expected < 10:
                    continue
                row = con.execute(
                    "SELECT COUNT(*) FROM templates WHERE dataset = ?",
                    [dataset],
                ).fetchone()
                actual = float(row[0]) if row else 0.0
                if actual <= 0:
                    continue
                ok = _values_match(actual, expected, 0.02)
                detail = (
                    f"Dataset '{dataset}' template count matches ({int(actual)} vs claimed {int(expected)})."
                    if ok
                    else f"Dataset '{dataset}' template count mismatch: claimed {int(expected)} != actual {int(actual)}."
                )
                checks.append(
                    GroundingCheck(
                        name="sql_dataset_template_count",
                        category="sql_quantitative_claim",
                        passed=ok,
                        claim_text=m.group(0).strip(),
                        detail=detail,
                        expected=expected,
                        actual=actual,
                    )
                )
                if not ok:
                    issues.append(detail)
                break

        if store is not None:
            for m in _TOTAL_ANOMALIES_RE.finditer(text):
                raw_num = m.group(1) or m.group(2) or m.group(3)
                if not raw_num:
                    continue
                expected = float(raw_num.replace(",", ""))
                actual = float(len(store.list_anomalies(dataset=dataset)))
                if actual <= 0:
                    continue
                ok = _values_match(actual, expected, 0.02)
                detail = (
                    f"Dataset '{dataset}' anomaly count matches ({int(actual):,} vs claimed {int(expected):,})."
                    if ok
                    else f"Dataset '{dataset}' anomaly count mismatch: claimed {int(expected):,} != actual {int(actual):,}."
                )
                checks.append(
                    GroundingCheck(
                        name="sql_dataset_anomaly_count",
                        category="sql_quantitative_claim",
                        passed=ok,
                        claim_text=m.group(0).strip(),
                        detail=detail,
                        expected=expected,
                        actual=actual,
                    )
                )
                if not ok:
                    issues.append(detail)
                break

    # 2. Clause-level metric key=value claims (e.g. "n_events=1415", "error_rate=0.61")
    anchor_date = _nearest_date(text, reference_window=reference_window)
    if has_wm and con is not None and dataset:
        for idx, clause in enumerate(_split_clauses(text)):
            scope_type, scope_id, anom_win = _resolve_scope_for_clause(clause, store)
            clause_win = _parse_window_from_clause(clause, anchor_date, reference_window=anom_win or reference_window)

            for m in _METRIC_KV_RE.finditer(clause):
                metric_name = m.group(1)
                approx = bool(m.group(2))
                expected = _parse_scaled_number(m.group(3), m.group(4))
                if metric_name not in wm_cols:
                    continue
                if scope_type is None or scope_id is None or clause_win is None:
                    continue

                rows = con.execute(
                    f'SELECT "{metric_name}" FROM window_metrics '
                    "WHERE dataset = ? AND scope_type = ? AND scope_id = ? "
                    "AND window_start >= ? AND window_start <= ? "
                    f'AND "{metric_name}" IS NOT NULL',
                    [dataset, scope_type, scope_id, clause_win.start, clause_win.end],
                ).fetchall()
                vals = [float(r[0]) for r in rows]
                if not vals:
                    continue
                tol = 0.10 if approx else 0.05
                # Match either any individual bucket or sum (for additive count metrics)
                candidates = list(vals)
                if metric_name in ("n_events", "n_error", "http_5xx"):
                    candidates.append(sum(vals))
                matched = any(_values_match(v, expected, tol) for v in candidates)
                closest = min(candidates, key=lambda v: abs(v - expected))
                detail = (
                    f"{metric_name}={expected:g} on {scope_type}:{scope_id} matches stored window_metrics ({closest:.6g})."
                    if matched
                    else f"{metric_name}={expected:g} on {scope_type}:{scope_id} in [{clause_win.start.isoformat()}..{clause_win.end.isoformat()}] does not match window_metrics (closest={closest:.6g})."
                )
                checks.append(
                    GroundingCheck(
                        name=f"sql_metric_kv_{metric_name}_{idx}",
                        category="sql_quantitative_claim",
                        passed=matched,
                        claim_text=m.group(0).strip(),
                        detail=detail,
                        expected=expected,
                        actual=closest,
                    )
                )
                if not matched:
                    issues.append(detail)

            # 3. Scoped event counts with explicit timestamp (e.g. "633 events at 06:45")
            if scope_type is not None and scope_id is not None:
                for m in _SCOPED_EVENTS_COUNT_RE.finditer(clause):
                    approx = bool(m.group(1))
                    expected = _parse_scaled_number(m.group(2), m.group(3))
                    at_hhmm = m.group(4)
                    if at_hhmm is None:
                        continue
                    d_anchor = (clause_win.start.date() if clause_win else anchor_date)
                    if d_anchor is None:
                        continue
                    ts_point = _parse_hhmm_on_date(d_anchor, at_hhmm)
                    if ts_point is None:
                        continue
                    rows = con.execute(
                        "SELECT n_events FROM window_metrics "
                        "WHERE dataset = ? AND scope_type = ? AND scope_id = ? "
                        "AND window_start = ? AND n_events IS NOT NULL",
                        [dataset, scope_type, scope_id, ts_point],
                    ).fetchall()
                    vals = [float(r[0]) for r in rows]
                    if not vals:
                        continue
                    tol = 0.10 if (approx or m.group(3)) else 0.05
                    matched = any(_values_match(v, expected, tol) for v in vals)
                    closest = min(vals, key=lambda v: abs(v - expected))
                    detail = (
                        f"Claimed {m.group(0).strip()} on {scope_type}:{scope_id} matches window_metrics ({closest:.6g})."
                        if matched
                        else f"Claimed {m.group(0).strip()} on {scope_type}:{scope_id} at {ts_point.isoformat()} != stored {closest:.6g}."
                    )
                    checks.append(
                        GroundingCheck(
                            name=f"sql_event_count_at_{at_hhmm.replace(':', '')}_{idx}",
                            category="sql_quantitative_claim",
                            passed=matched,
                            claim_text=m.group(0).strip(),
                            detail=detail,
                            expected=expected,
                            actual=closest,
                        )
                    )
                    if not matched:
                        issues.append(detail)

    return checks, issues


# ---- Public entry point ----


def audit_prose_grounding(
    text: str,
    *,
    store: EvidenceStore | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
    graph: nx.MultiDiGraph | None = None,
    events_lookup: EventLookupFn | None = None,
    dataset: str | None = None,
    reference_window: TimeWindow | None = None,
    self_finding_id: str | None = None,
) -> ProseGroundingResult:
    """Run all deterministic prose & store grounding checks against a free-text output."""
    extracted = extract_prose_entities(text, reference_window=reference_window)
    inferred_ds = _infer_dataset(text, extracted, store=store, explicit_dataset=dataset)

    effective_win = reference_window
    if effective_win is None and extracted.inferred_windows:
        effective_win = TimeWindow(
            start=min(w.start for w in extracted.inferred_windows),
            end=max(w.end for w in extracted.inferred_windows),
        )

    all_checks: list[GroundingCheck] = []
    all_issues: list[str] = []

    c_ent, i_ent = _check_prose_entities(
        extracted,
        dataset=inferred_ds,
        store=store,
        con=con,
        graph=graph,
        events_lookup=events_lookup,
        self_finding_id=self_finding_id,
    )
    all_checks.extend(c_ent)
    all_issues.extend(i_ent)

    c_rel, i_rel = _check_relational_claims(
        text,
        dataset=inferred_ds,
        store=store,
        con=con,
        graph=graph,
        reference_window=effective_win,
    )
    all_checks.extend(c_rel)
    all_issues.extend(i_rel)

    c_neg, i_neg = _check_negative_claims_sql(
        text,
        dataset=inferred_ds,
        con=con,
        reference_window=effective_win,
    )
    all_checks.extend(c_neg)
    all_issues.extend(i_neg)

    c_qty, i_qty = _check_quantitative_claims_sql(
        text,
        dataset=inferred_ds,
        store=store,
        con=con,
        reference_window=effective_win,
    )
    all_checks.extend(c_qty)
    all_issues.extend(i_qty)

    n_total = len(all_checks)
    n_passed = sum(1 for c in all_checks if c.passed)
    score = (n_passed / n_total) if n_total > 0 else 1.0

    return ProseGroundingResult(
        dataset=inferred_ds,
        valid=len(all_issues) == 0,
        grounding_score=round(score, 4),
        extracted=extracted,
        checks=all_checks,
        issues=all_issues,
    )
