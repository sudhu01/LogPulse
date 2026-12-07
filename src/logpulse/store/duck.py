"""DuckDB views over the processed Parquet tables, plus the standard queries.

Labels are deliberately not exposed here: only ``logpulse.eval`` reads them.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import duckdb

from logpulse.config import LogPulseConfig, config

VIEWS = ("events", "templates", "window_metrics", "sessions", "predictions")
EVENT_COLUMNS = "event_id, ts, service, host, level, template_id, message"
TEMPLATE_SORTS = {
    "count": "count DESC, template_id",
    "rarity": "count ASC, template_id",
    "first_seen": "first_seen DESC, template_id",
}


def connect_raw() -> duckdb.DuckDBPyConnection:
    """In-memory connection with UTC time zone, so time buckets don't depend on the machine."""
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    return con


def connect(cfg: LogPulseConfig | None = None) -> duckdb.DuckDBPyConnection:
    """Connection with one view per processed table that exists on disk."""
    cfg = cfg or config
    con = connect_raw()
    for view in VIEWS:
        if any((cfg.processed_dir / view).glob(f"dataset=*/{view}.parquet")):
            pattern = (cfg.processed_dir / view / "dataset=*" / f"{view}.parquet").as_posix()
            pattern = pattern.replace("'", "''")
            con.execute(
                f"CREATE VIEW {view} AS SELECT * FROM "
                f"read_parquet('{pattern}', hive_partitioning = true, union_by_name = true)"
            )
    return con


def fetch_dicts(
    con: duckdb.DuckDBPyConnection, sql: str, params: list[Any] | None = None
) -> list[dict]:
    cursor = con.execute(sql, params or [])
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row, strict=True)) for row in cursor.fetchall()]


def query_events(
    con: duckdb.DuckDBPyConnection,
    dataset: str,
    *,
    service: str | None = None,
    host: str | None = None,
    level: str | None = None,
    template_id: int | None = None,
    instance_id: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    text: str | None = None,
    limit: int = 20,
) -> list[dict]:
    """Matching events in time order. ``start`` is inclusive, ``end`` exclusive."""
    where, params = ["dataset = ?"], [dataset]
    for clause, value in (
        ("service = ?", service),
        ("host = ?", host),
        ("level = ?", level),
        ("template_id = ?", template_id),
        ("instance_id = ?", instance_id),
        ("ts >= ?", start),
        ("ts < ?", end),
        ("contains(lower(message), lower(?))", text),
    ):
        if value is not None:
            where.append(clause)
            params.append(value)
    params.append(limit)
    return fetch_dicts(
        con,
        f"SELECT {EVENT_COLUMNS} FROM events WHERE {' AND '.join(where)} "
        "ORDER BY ts, event_id LIMIT ?",
        params,
    )


def events_by_id(con: duckdb.DuckDBPyConnection, dataset: str, event_ids: list[int]) -> list[dict]:
    if not event_ids:
        return []
    marks = ", ".join("?" * len(event_ids))
    return fetch_dicts(
        con,
        f"SELECT {EVENT_COLUMNS} FROM events WHERE dataset = ? AND event_id IN ({marks}) "
        "ORDER BY event_id",
        [dataset, *event_ids],
    )


def query_templates(
    con: duckdb.DuckDBPyConnection,
    dataset: str,
    *,
    sort: str = "count",
    service: str | None = None,
    event_class: str | None = None,
    limit: int = 20,
) -> list[dict]:
    if sort not in TEMPLATE_SORTS:
        raise ValueError(f"sort must be one of {sorted(TEMPLATE_SORTS)}")
    where, params = ["dataset = ?"], [dataset]
    if service is not None:
        where.append("list_contains(services, ?)")
        params.append(service)
    if event_class is not None:
        where.append("event_class = ?")
        params.append(event_class)
    params.append(limit)
    return fetch_dicts(
        con,
        f"SELECT * FROM templates WHERE {' AND '.join(where)} "
        f"ORDER BY {TEMPLATE_SORTS[sort]} LIMIT ?",
        params,
    )


def query_metrics(
    con: duckdb.DuckDBPyConnection,
    dataset: str,
    *,
    metric: str,
    window_size: str = "5m",
    scope_type: str = "global",
    scope_id: str | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
) -> list[dict]:
    """Time series of one window metric with its baseline columns where they exist."""
    columns = {row[0] for row in con.execute("DESCRIBE window_metrics").fetchall()}
    if metric not in columns:
        raise ValueError(f"unknown metric {metric!r}")
    extras = [
        f'"{metric}_{suffix}"'
        for suffix in ("median", "mad", "roll_median", "roll_mad")
        if f"{metric}_{suffix}" in columns
    ]
    where = ["dataset = ?", "window_size = ?", "scope_type = ?"]
    params: list[Any] = [dataset, window_size, scope_type]
    for clause, value in (
        ("scope_id = ?", scope_id),
        ("window_start >= ?", start),
        ("window_start < ?", end),
    ):
        if value is not None:
            where.append(clause)
            params.append(value)
    select = ", ".join(["window_start", "scope_id", f'"{metric}" AS value', *extras])
    return fetch_dicts(
        con,
        f"SELECT {select} FROM window_metrics WHERE {' AND '.join(where)} "
        "ORDER BY window_start, scope_id",
        params,
    )
