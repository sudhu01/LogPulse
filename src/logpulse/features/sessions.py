"""Template sequences: one per VM instance (OpenStack), per node and hour (BGL)."""

from __future__ import annotations

import duckdb

from logpulse.config import LogPulseConfig
from logpulse.features.windows import WINDOWS


def build_sessions(con: duckdb.DuckDBPyConnection, dataset: str, cfg: LogPulseConfig) -> int:
    events = cfg.table_path("events", dataset).as_posix().replace("'", "''")
    path = cfg.table_path("sessions", dataset)
    path.parent.mkdir(parents=True, exist_ok=True)

    if dataset == "openstack":
        select = """
            SELECT 'openstack' AS dataset, instance_id AS session_id, 'instance' AS kind, split,
                   min(ts) AS "start", max(ts) AS "end",
                   CAST(NULL AS VARCHAR) AS host, instance_id,
                   list(template_id ORDER BY ts, event_id) AS template_seq,
                   list(event_id ORDER BY ts, event_id) AS event_ids
            FROM read_parquet('{events}')
            WHERE instance_id IS NOT NULL
            GROUP BY instance_id, split
        """
    else:
        interval = WINDOWS[cfg.features.bgl_session_window]
        select = f"""
            SELECT 'bgl' AS dataset,
                   host || '@' || strftime(bucket, '%Y-%m-%dT%H:%M') AS session_id,
                   'node_window' AS kind, split,
                   min(ts) AS "start", max(ts) AS "end",
                   host, CAST(NULL AS VARCHAR) AS instance_id,
                   list(template_id ORDER BY ts, event_id) AS template_seq,
                   list(event_id ORDER BY ts, event_id) AS event_ids
            FROM (
                SELECT *, time_bucket(INTERVAL '{interval}', ts) AS bucket
                FROM read_parquet('{{events}}')
                WHERE host IS NOT NULL
            )
            GROUP BY host, bucket, split
        """
    target = path.as_posix().replace("'", "''")
    con.execute(
        f"COPY ({select.format(events=events)} ORDER BY \"start\", session_id) "
        f"TO '{target}' (FORMAT parquet, COMPRESSION zstd)"
    )
    return con.execute(f"SELECT count(*) FROM read_parquet('{target}')").fetchone()[0]
