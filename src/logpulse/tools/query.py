"""Data query tools: dataset_overview, query_logs, get_templates, get_metrics (D1.7.1)."""

from __future__ import annotations

from typing import Any

from logpulse.store.duck import (
    EVENT_COLUMNS,
    TEMPLATE_SORTS,
    fetch_dicts,
    query_metrics,
    query_templates,
)
from logpulse.tools.context import ToolContext, get_default_context
from logpulse.tools.guardrails import (
    DEFAULT_LIMIT,
    MAX_MESSAGE_CHARS,
    MAX_SERIES_POINTS,
    clamp_limit,
    downsample_series,
    parse_time_range,
    sanitize_value,
    to_iso,
    truncate_text,
)


def dataset_overview(
    dataset: str,
    *,
    ctx: ToolContext | None = None,
) -> dict[str, Any]:
    """Return high-level stats for a dataset: line count, time range, services, levels, templates."""
    context = ctx or get_default_context()
    ds = dataset.lower().strip()
    if not context.has_view("events"):
        return {"dataset": ds, "found": False, "error": "events table not available"}

    with context.connection() as cur:
        summary_row = cur.execute(
            """
            SELECT
                COUNT(*) AS line_count,
                MIN(ts) AS start_ts,
                MAX(ts) AS end_ts,
                COUNT(DISTINCT host) AS host_count,
                COUNT(DISTINCT rack) AS rack_count,
                COUNT(DISTINCT instance_id) AS instance_count
            FROM events
            WHERE dataset = ?
            """,
            [ds],
        ).fetchone()
        if summary_row is None or int(summary_row[0]) == 0:
            return {"dataset": ds, "found": False, "error": f"No events found for dataset {ds!r}"}

        services = [
            {"service": str(r[0]), "count": int(r[1])}
            for r in cur.execute(
                "SELECT service, COUNT(*) AS cnt FROM events WHERE dataset = ? "
                "GROUP BY service ORDER BY cnt DESC LIMIT 30",
                [ds],
            ).fetchall()
        ]
        levels = [
            {"level": str(r[0]), "count": int(r[1])}
            for r in cur.execute(
                "SELECT level, COUNT(*) AS cnt FROM events WHERE dataset = ? "
                "GROUP BY level ORDER BY cnt DESC LIMIT 20",
                [ds],
            ).fetchall()
        ]

        template_count = 0
        event_classes: list[dict[str, Any]] = []
        if context.has_view("templates"):
            tpl_cnt = cur.execute(
                "SELECT COUNT(*) FROM templates WHERE dataset = ?",
                [ds],
            ).fetchone()
            template_count = int(tpl_cnt[0]) if tpl_cnt else 0
            event_classes = [
                {"event_class": str(r[0]), "template_count": int(r[1]), "event_count": int(r[2])}
                for r in cur.execute(
                    "SELECT event_class, COUNT(*) AS tcnt, SUM(count) AS ecnt "
                    "FROM templates WHERE dataset = ? "
                    "GROUP BY event_class ORDER BY ecnt DESC",
                    [ds],
                ).fetchall()
            ]

    anomaly_count = len(context.evidence_store.list_anomalies(dataset=ds))

    payload: dict[str, Any] = {
        "dataset": ds,
        "found": True,
        "line_count": int(summary_row[0]),
        "time_range": {"start": to_iso(summary_row[1]), "end": to_iso(summary_row[2])},
        "host_count": int(summary_row[3]),
        "template_count": template_count,
        "anomaly_count": anomaly_count,
        "services": services,
        "levels": levels,
        "event_classes": event_classes,
    }
    if int(summary_row[4]) > 0:
        payload["rack_count"] = int(summary_row[4])
    if int(summary_row[5]) > 0:
        payload["instance_count"] = int(summary_row[5])
    return sanitize_value(payload)


def query_logs(
    dataset: str,
    filters: dict[str, Any] | None = None,
    limit: int = DEFAULT_LIMIT,
    *,
    ctx: ToolContext | None = None,
) -> dict[str, Any]:
    """Query matching log events with hard limit (<=100), truncated messages (<=200 chars), and no labels."""
    context = ctx or get_default_context()
    ds = dataset.lower().strip()
    eff_limit = clamp_limit(limit)
    flt = dict(filters or {})

    start_dt, end_dt = parse_time_range(flt.get("time_range"))
    if start_dt is None and flt.get("start") is not None:
        start_dt, _ = parse_time_range([flt.get("start"), None])
    if end_dt is None and flt.get("end") is not None:
        _, end_dt = parse_time_range([None, flt.get("end")])

    where = ["dataset = ?"]
    params: list[Any] = [ds]
    for clause, key in (
        ("service = ?", "service"),
        ("host = ?", "host"),
        ("rack = ?", "rack"),
        ("level = ?", "level"),
        ("template_id = ?", "template_id"),
        ("instance_id = ?", "instance_id"),
        ("request_id = ?", "request_id"),
    ):
        val = flt.get(key)
        if val is not None:
            where.append(clause)
            params.append(int(val) if key == "template_id" else val)

    if start_dt is not None:
        where.append("ts >= ?")
        params.append(start_dt)
    if end_dt is not None:
        where.append("ts < ?")
        params.append(end_dt)
    if flt.get("text"):
        where.append("contains(lower(message), lower(?))")
        params.append(str(flt["text"]))

    params.append(eff_limit)
    with context.connection() as cur:
        rows = fetch_dicts(
            cur,
            f"SELECT {EVENT_COLUMNS} FROM events WHERE {' AND '.join(where)} "
            "ORDER BY ts, event_id LIMIT ?",
            params,
        )

    events = [
        {
            "event_id": int(r["event_id"]),
            "ts": to_iso(r["ts"]),
            "service": r["service"],
            "host": r["host"],
            "level": r["level"],
            "template_id": int(r["template_id"]) if r["template_id"] is not None else None,
            "message": truncate_text(r["message"], MAX_MESSAGE_CHARS),
        }
        for r in rows
    ]
    return sanitize_value(
        {
            "dataset": ds,
            "count": len(events),
            "limit": eff_limit,
            "events": events,
        }
    )


def get_templates(
    dataset: str,
    sort: str = "count",
    service: str | None = None,
    event_class: str | None = None,
    limit: int = DEFAULT_LIMIT,
    *,
    ctx: ToolContext | None = None,
) -> dict[str, Any]:
    """Return mined log templates sorted by count, rarity, or first_seen."""
    context = ctx or get_default_context()
    ds = dataset.lower().strip()
    if sort not in TEMPLATE_SORTS:
        raise ValueError(f"sort must be one of {sorted(TEMPLATE_SORTS)}, got {sort!r}")
    eff_limit = clamp_limit(limit)

    with context.connection() as cur:
        rows = query_templates(
            cur,
            ds,
            sort=sort,
            service=service,
            event_class=event_class,
            limit=eff_limit,
        )

    templates = [
        {
            "template_id": int(r["template_id"]),
            "template": truncate_text(r.get("template"), MAX_MESSAGE_CHARS),
            "count": int(r["count"]),
            "first_seen": to_iso(r.get("first_seen")),
            "last_seen": to_iso(r.get("last_seen")),
            "services": list(r.get("services") or []),
            "level": r.get("level"),
            "event_class": r.get("event_class"),
        }
        for r in rows
    ]
    return sanitize_value(
        {
            "dataset": ds,
            "sort": sort,
            "count": len(templates),
            "limit": eff_limit,
            "templates": templates,
        }
    )


def get_metrics(
    dataset: str,
    scope_type: str = "global",
    scope_id: str | None = None,
    metric: str = "error_rate",
    window: str = "5m",
    time_range: Any = None,
    *,
    ctx: ToolContext | None = None,
) -> dict[str, Any]:
    """Return a window metric time series (with baselines) downsampled to <= 200 points."""
    context = ctx or get_default_context()
    ds = dataset.lower().strip()
    st = scope_type.lower().strip()
    sid = scope_id if scope_id is not None else ("all" if st == "global" else None)
    start_dt, end_dt = parse_time_range(time_range)

    with context.connection() as cur:
        rows = query_metrics(
            cur,
            ds,
            metric=metric,
            window_size=window,
            scope_type=st,
            scope_id=sid,
            start=start_dt,
            end=end_dt,
        )

    values = [float(r["value"]) for r in rows if r.get("value") is not None]
    summary = (
        {
            "min": round(min(values), 6),
            "max": round(max(values), 6),
            "mean": round(sum(values) / len(values), 6),
            "latest": round(values[-1], 6),
        }
        if values
        else None
    )

    sampled, downsampled = downsample_series(rows, max_points=MAX_SERIES_POINTS)
    points = [sanitize_value(r) for r in sampled]

    return sanitize_value(
        {
            "dataset": ds,
            "scope_type": st,
            "scope_id": sid,
            "metric": metric,
            "window": window,
            "total_points": len(rows),
            "returned_points": len(points),
            "downsampled": downsampled,
            "summary": summary,
            "points": points,
        }
    )
