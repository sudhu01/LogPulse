"""Guardrails and compact serialization helpers shared by all LogPulse tools (D1.7.2)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

DEFAULT_LIMIT = 20
HARD_LIMIT_CAP = 100
MAX_MESSAGE_CHARS = 200
MAX_SERIES_POINTS = 200
MAX_GRAPH_NODES = 50
MAX_GRAPH_HOPS = 3

FORBIDDEN_KEYS = frozenset({"label", "labels", "ground_truth", "alert_label", "is_alert"})


def clamp_limit(
    limit: int | None,
    *,
    default: int = DEFAULT_LIMIT,
    cap: int = HARD_LIMIT_CAP,
    minimum: int = 1,
) -> int:
    if limit is None:
        return default
    return max(minimum, min(int(limit), cap))


def truncate_text(text: Any, max_chars: int = MAX_MESSAGE_CHARS) -> str:
    if text is None:
        return ""
    s = str(text)
    if len(s) <= max_chars:
        return s
    return s[: max(0, max_chars - 3)] + "..."


def parse_timestamp(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return None
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    raise ValueError(f"Unsupported timestamp value: {value!r}")


def parse_time_range(
    time_range: Any,
) -> tuple[datetime | None, datetime | None]:
    """Parse time_range given as None, [start, end], (start, end), or {'start': ..., 'end': ...}."""
    if time_range is None:
        return None, None
    if isinstance(time_range, dict):
        return parse_timestamp(time_range.get("start")), parse_timestamp(time_range.get("end"))
    if isinstance(time_range, (list, tuple)) and len(time_range) == 2:
        return parse_timestamp(time_range[0]), parse_timestamp(time_range[1])
    raise ValueError(f"Invalid time_range {time_range!r}; expected {{start, end}} or [start, end]")


def to_iso(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
        return dt.isoformat()
    return str(value)


def sanitize_value(value: Any) -> Any:
    """Recursively convert datetimes to ISO UTC strings and strip any forbidden label keys."""
    if isinstance(value, datetime):
        return to_iso(value)
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, dict):
        return {
            str(k): sanitize_value(v)
            for k, v in value.items()
            if str(k).lower() not in FORBIDDEN_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [sanitize_value(item) for item in value]
    return value


def downsample_series(
    points: list[dict[str, Any]],
    *,
    max_points: int = MAX_SERIES_POINTS,
    value_key: str = "value",
) -> tuple[list[dict[str, Any]], bool]:
    """Downsample a time-ordered series to <= max_points while preserving peak values per bucket."""
    n = len(points)
    if n <= max_points:
        return points, False
    if max_points <= 2:
        return [points[0], points[-1]][:max_points], True

    # Always retain first and last points; pick the maximum-value point from each interior bucket
    # so anomaly spikes are never averaged away.
    interior = points[1:-1]
    n_buckets = max_points - 2
    bucket_size = len(interior) / n_buckets
    chosen: list[dict[str, Any]] = [points[0]]

    for i in range(n_buckets):
        lo = int(i * bucket_size)
        hi = max(lo + 1, int((i + 1) * bucket_size))
        chunk = interior[lo:hi]
        if not chunk:
            continue
        best = max(
            chunk,
            key=lambda row: (
                float(row[value_key]) if row.get(value_key) is not None else float("-inf")
            ),
        )
        chosen.append(best)

    chosen.append(points[-1])
    return chosen, True
