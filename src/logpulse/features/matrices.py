"""Window x template count matrices, raw and as row proportions.

Columns are the top-K templates of the reference split (so test data never picks the
features) plus an ``other`` bucket for everything else, including unseen templates.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from logpulse.config import LogPulseConfig
from logpulse.features.windows import REFERENCE_SPLIT, SCOPE_COLUMNS, WINDOWS


def top_templates(con: duckdb.DuckDBPyConnection, dataset: str, k: int) -> list[int]:
    rows = con.execute(
        "SELECT template_id FROM w WHERE split = ? GROUP BY 1 "
        "ORDER BY count(*) DESC, template_id LIMIT ?",
        [REFERENCE_SPLIT[dataset], k],
    ).fetchall()
    return [r[0] for r in rows]


def build_matrices(
    con: duckdb.DuckDBPyConnection, dataset: str, cfg: LogPulseConfig
) -> list[Path]:
    """Write ``counts_<scope>_<window>`` and ``props_<scope>_<window>``. Needs temp table ``w``."""
    templates = top_templates(con, dataset, cfg.features.top_k_templates)
    names = [f"t{tid}" for tid in templates] + ["other"]
    other = len(templates)
    con.register(
        "columns_map",
        pa.table(
            {
                "template_id": pa.array(templates, pa.int32()),
                "col": pa.array(range(len(templates)), pa.int32()),
            }
        ),
    )

    directory = cfg.processed_dir / "matrices" / f"dataset={dataset}"
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for size, interval in WINDOWS.items():
        for scope_type in cfg.features.scopes[dataset]:
            column = SCOPE_COLUMNS[scope_type]
            cells = con.sql(
                f"""
                WITH c AS (
                    SELECT time_bucket(INTERVAL '{interval}', ts) AS window_start,
                           {column} AS scope_id, split,
                           coalesce(col, {other}) AS col, count(*) AS n
                    FROM w LEFT JOIN columns_map USING (template_id)
                    WHERE {column} IS NOT NULL
                    GROUP BY ALL
                )
                SELECT dense_rank() OVER (ORDER BY window_start, scope_id, split) - 1 AS row,
                       window_start, scope_id, split, col, n
                FROM c
                ORDER BY row
                """
            ).to_arrow_table()

            rows = cells.column("row").to_numpy()
            n_rows = int(rows[-1]) + 1 if len(rows) else 0
            counts = np.zeros((n_rows, len(names)), dtype=np.int32)
            counts[rows, cells.column("col").to_numpy()] = cells.column("n").to_numpy()
            totals = counts.sum(axis=1, keepdims=True)
            props = (counts / np.maximum(totals, 1)).astype(np.float32)

            first_of_row = np.unique(rows, return_index=True)[1]
            keys = cells.select(["window_start", "scope_id", "split"]).take(first_of_row)
            for kind, matrix in (("counts", counts), ("props", props)):
                table = keys
                for index, name in enumerate(names):
                    table = table.append_column(name, pa.array(matrix[:, index]))
                path = directory / f"{kind}_{scope_type}_{size}.parquet"
                pq.write_table(table, path, compression="zstd")
                written.append(path)
    con.unregister("columns_map")
    return written
