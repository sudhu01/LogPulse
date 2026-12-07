"""D1.3: event classes, window metrics with baselines, matrices and sessions."""

from __future__ import annotations

import json
import time

import pyarrow as pa
import pyarrow.parquet as pq

from logpulse.config import LogPulseConfig, config
from logpulse.features.matrices import build_matrices
from logpulse.features.sessions import build_sessions
from logpulse.features.taxonomy import classify
from logpulse.features.windows import prepare_events, seasonality, window_metrics
from logpulse.store.duck import connect_raw


def classify_templates(dataset: str, cfg: LogPulseConfig | None = None) -> pa.Table:
    """Add ``level`` (the usual one) and ``event_class`` to the templates table."""
    cfg = cfg or config
    path = cfg.table_path("templates", dataset)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `logpulse parse -d {dataset}` first")

    con = connect_raw()
    levels = dict(
        con.execute(
            """
            SELECT template_id, arg_max(level, (n, level))
            FROM (
                SELECT template_id, level, count(*) AS n
                FROM read_parquet(?) GROUP BY ALL
            )
            GROUP BY template_id
            """,
            [str(cfg.table_path("events", dataset))],
        ).fetchall()
    )
    con.close()

    table = pq.ParquetFile(path).read()
    table = table.drop_columns([c for c in ("level", "event_class") if c in table.column_names])
    usual = [levels.get(tid) for tid in table.column("template_id").to_pylist()]
    classes = [
        classify(text, level, cfg.features.error_levels)
        for text, level in zip(table.column("template").to_pylist(), usual, strict=True)
    ]
    table = table.append_column("level", pa.array(usual, pa.string()))
    table = table.append_column("event_class", pa.array(classes, pa.string()))
    pq.write_table(table, path, compression="zstd")
    _write_review(dataset, cfg, table)
    return table


def _write_review(dataset: str, cfg: LogPulseConfig, table: pa.Table, top: int = 50) -> None:
    """Top templates with their class, for checking by hand."""
    rows = sorted(table.to_pylist(), key=lambda r: (-r["count"], r["template_id"]))[:top]
    lines = [
        f"# Top {len(rows)} templates: {dataset}",
        "",
        "| id | count | level | class | template |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        text = r["template"][:160].replace("|", "\\|")
        lines.append(
            f"| {r['template_id']} | {r['count']:,} | {r['level']} | {r['event_class']} | `{text}` |"
        )
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (cfg.reports_dir / f"templates_{dataset}.md").write_text("\n".join(lines) + "\n", "utf-8")


def build_features(dataset: str, cfg: LogPulseConfig | None = None) -> dict:
    cfg = cfg or config
    started = time.perf_counter()
    templates = classify_templates(dataset, cfg)

    con = connect_raw()
    con.register("templates_classed", templates.select(["template_id", "event_class"]))
    prepare_events(con, dataset, cfg)

    metrics = window_metrics(con, dataset, cfg)
    metrics_path = cfg.table_path("window_metrics", dataset)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(metrics, metrics_path, compression="zstd")

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (cfg.reports_dir / f"seasonality_{dataset}.json").write_text(
        json.dumps(seasonality(con, dataset), indent=2), "utf-8"
    )

    matrices = build_matrices(con, dataset, cfg)
    sessions = build_sessions(con, dataset, cfg)
    con.close()
    return {
        "dataset": dataset,
        "window_rows": metrics.num_rows,
        "matrices": len(matrices),
        "sessions": sessions,
        "seconds": time.perf_counter() - started,
    }
