"""Window metrics per scope, with static (train-period) and trailing rolling baselines.

Only non-empty windows get a row, so baselines describe active windows.

"History order" is chronological, except that a reference split sorts before the data it is
compared with: OpenStack's abnormal file is dated two days *before* the normal ones, so plain
time order would make every template in it look new.
"""

from __future__ import annotations

import duckdb
import pyarrow as pa

from logpulse.config import LogPulseConfig

WINDOWS = {"1m": "1 minute", "5m": "5 minutes", "1h": "1 hour"}
SCOPE_COLUMNS = {"global": "'all'", "service": "service", "rack": "rack"}
REFERENCE_SPLIT = {"bgl": "train", "openstack": "normal"}
BASELINE_METRICS = (
    "n_events",
    "n_error",
    "error_rate",
    "n_unique_templates",
    "n_new_templates",
    "latency_p95",
)


def history_rank(dataset: str) -> str:
    """SQL expression that sorts before ``ts``."""
    return "CASE split WHEN 'abnormal' THEN 1 ELSE 0 END" if dataset == "openstack" else "0"


def _sql_list(values: tuple[str, ...]) -> str:
    return ", ".join("'" + v.replace("'", "''") + "'" for v in values)


def prepare_events(con: duckdb.DuckDBPyConnection, dataset: str, cfg: LogPulseConfig) -> None:
    """Temp table ``w``: the event columns windowing needs, flagged for errors and novelty.

    Needs a ``templates_classed(template_id, event_class)`` relation on the connection.
    """
    events = cfg.table_path("events", dataset).as_posix().replace("'", "''")
    con.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE w AS
        WITH e AS (
            SELECT event_id, ts, split, service, rack, level, template_id, latency_s, http_status,
                   {history_rank(dataset)} AS rank
            FROM read_parquet('{events}')
        ),
        first_events AS (
            SELECT template_id, arg_min(event_id, (rank, ts, event_id)) AS event_id
            FROM e GROUP BY template_id
        )
        SELECT e.ts, e.split, e.service, e.rack, e.template_id, e.latency_s, e.http_status,
               (coalesce(e.level IN ({_sql_list(cfg.features.error_levels)}), FALSE)
                OR t.event_class IN ({_sql_list(cfg.features.error_classes)})) AS is_error,
               f.event_id IS NOT NULL AS is_new
        FROM e
        JOIN templates_classed t USING (template_id)
        LEFT JOIN first_events f ON f.event_id = e.event_id
        """
    )


def window_metrics(
    con: duckdb.DuckDBPyConnection, dataset: str, cfg: LogPulseConfig
) -> pa.Table:
    """All window sizes and scopes for one dataset. Call ``prepare_events`` first."""
    parts = []
    for size, interval in WINDOWS.items():
        for scope_type in cfg.features.scopes[dataset]:
            column = SCOPE_COLUMNS[scope_type]
            parts.append(
                f"""
                SELECT '{dataset}' AS dataset,
                       time_bucket(INTERVAL '{interval}', ts) AS window_start,
                       '{size}' AS window_size,
                       '{scope_type}' AS scope_type,
                       {column} AS scope_id,
                       split,
                       count(*) AS n_events,
                       count(*) FILTER (is_error) AS n_error,
                       count(*) FILTER (is_error) / count(*) AS error_rate,
                       count(DISTINCT template_id) AS n_unique_templates,
                       count(*) FILTER (is_new) AS n_new_templates,
                       quantile_cont(latency_s, 0.5) AS latency_p50,
                       quantile_cont(latency_s, 0.95) AS latency_p95,
                       max(latency_s) AS latency_max,
                       CASE WHEN count(http_status) > 0
                            THEN count(*) FILTER (http_status >= 500) END AS http_5xx
                FROM w
                WHERE {column} IS NOT NULL
                GROUP BY ALL
                """
            )
    con.execute(f"CREATE OR REPLACE TEMP TABLE m AS {' UNION ALL '.join(parts)}")

    keys = "window_size, scope_type, scope_id"
    static = ", ".join(
        f"median({m}) AS {m}_median, mad({m}) AS {m}_mad" for m in BASELINE_METRICS
    )
    rolling = ", ".join(
        f"median({m}) OVER prev_windows AS {m}_roll_median, mad({m}) OVER prev_windows AS {m}_roll_mad"
        for m in BASELINE_METRICS
    )
    return con.sql(
        f"""
        WITH static AS (
            SELECT {keys}, {static}
            FROM m WHERE split = '{REFERENCE_SPLIT[dataset]}'
            GROUP BY {keys}
        ),
        rolled AS (
            SELECT *, {rolling}
            FROM m
            WINDOW prev_windows AS (
                PARTITION BY {keys}
                ORDER BY {history_rank(dataset)}, window_start
                ROWS BETWEEN {int(cfg.features.rolling_baseline_windows)} PRECEDING AND 1 PRECEDING
            )
        )
        SELECT rolled.*, static.* EXCLUDE ({keys})
        FROM rolled LEFT JOIN static USING ({keys})
        ORDER BY window_size, scope_type, scope_id, window_start
        """
    ).to_arrow_table()


def seasonality(con: duckdb.DuckDBPyConnection, dataset: str) -> dict:
    """Hour-of-day profile of the reference period, from hourly global windows in ``m``."""
    rows = con.execute(
        f"""
        SELECT hour(window_start), count(*), median(n_events), median(error_rate),
               avg(n_error) / avg(n_events)
        FROM m
        WHERE window_size = '1h' AND scope_type = 'global' AND split = '{REFERENCE_SPLIT[dataset]}'
        GROUP BY 1 ORDER BY 1
        """
    ).fetchall()
    hours = [
        {
            "hour": hour,
            "windows": n,
            "median_events": events,
            "median_error_rate": error_rate,
            "pooled_error_rate": pooled,
        }
        for hour, n, events, error_rate, pooled in rows
    ]
    volumes = [h["median_events"] for h in hours if h["median_events"]]
    return {
        "dataset": dataset,
        "period": REFERENCE_SPLIT[dataset],
        "hours": hours,
        "volume_peak_to_trough": max(volumes) / min(volumes) if volumes else None,
        "min_windows_per_hour": min((h["windows"] for h in hours), default=0),
    }
