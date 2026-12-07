"""Template mining over a whole dataset: writes ``events``, ``templates`` and Drain3 state.

Two passes: the first mines templates, which keep generalising until the last line; the
second writes events with parameters taken against the final templates.
Uses the native Rust Parquet pipeline (`logpulse_parse_rs`) by default when installed.
"""

from __future__ import annotations

import json
import time
from array import array

import pyarrow as pa
import pyarrow.parquet as pq

from logpulse.config import DEFAULT_MASKS, LogPulseConfig, config
from logpulse.ingest.writer import interim_path
from logpulse.parse.drain import DrainParser, extract_params, variable_positions
from logpulse.parse.masking import Backend, _resolve_backend
from logpulse.store.duck import connect_raw
from logpulse.store.schema import EVENT_SCHEMA, TIMESTAMP

try:
    import logpulse_parse_rs as _rs
except ImportError:  # pragma: no cover
    _rs = None

TEMPLATE_SCHEMA = pa.schema(
    [
        ("template_id", pa.int32()),
        ("dataset", pa.string()),
        ("template", pa.string()),
        ("count", pa.int64()),
        ("first_seen", TIMESTAMP),
        ("last_seen", TIMESTAMP),
        ("services", pa.list_(pa.string())),
    ]
)


def parse_dataset(
    dataset: str,
    cfg: LogPulseConfig | None = None,
    *,
    backend: Backend = "auto",
) -> dict:
    cfg = cfg or config
    source_path = interim_path(cfg, dataset)
    if not source_path.exists():
        raise FileNotFoundError(f"{source_path} not found; run `logpulse ingest -d {dataset}` first")

    resolved = _resolve_backend(backend)
    if resolved == "rust":
        assert _rs is not None
        rules = None if tuple(cfg.parse.masks) == DEFAULT_MASKS else list(cfg.parse.masks)
        stats = _rs.parse_dataset_parquet(
            dataset=dataset,
            source_path=source_path,
            events_path=cfg.table_path("events", dataset),
            templates_path=cfg.table_path("templates", dataset),
            state_path=cfg.processed_dir / f"drain_{dataset}.bin",
            depth=cfg.parse.depth,
            sim_th=cfg.parse.sim_th[dataset],
            max_children=cfg.parse.max_children,
            batch_size=cfg.ingest.chunk_size,
            rules=rules,
        )
        cfg.reports_dir.mkdir(parents=True, exist_ok=True)
        (cfg.reports_dir / f"parse_{dataset}.json").write_text(
            json.dumps(stats, indent=2), encoding="utf-8"
        )
        return stats

    started = time.perf_counter()
    batch_size = cfg.ingest.chunk_size
    parser = DrainParser(dataset, cfg, backend="python")

    template_ids = array("i")
    source = pq.ParquetFile(source_path)
    for batch in source.iter_batches(batch_size=batch_size, columns=["message"]):
        template_ids.extend(parser.add(m) for m in batch.column(0).to_pylist())
    mine_seconds = time.perf_counter() - started

    templates = parser.templates()
    positions = {tid: variable_positions(text) for tid, text in templates.items()}

    events_path = cfg.table_path("events", dataset)
    events_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = events_path.with_suffix(".tmp")
    offset = 0
    with pq.ParquetWriter(tmp, EVENT_SCHEMA, compression="zstd") as writer:
        for batch in source.iter_batches(batch_size=batch_size):
            ids = template_ids[offset : offset + batch.num_rows]
            offset += batch.num_rows
            messages = batch.column("message").to_pylist()
            params = [extract_params(m, positions[t]) for m, t in zip(messages, ids, strict=True)]
            columns = {name: batch.column(name) for name in batch.schema.names}
            columns["template_id"] = pa.array(ids, pa.int32())
            columns["params"] = pa.array(params, pa.list_(pa.string()))
            writer.write_table(
                pa.Table.from_arrays([columns[n] for n in EVENT_SCHEMA.names], schema=EVENT_SCHEMA)
            )
    tmp.replace(events_path)

    _write_templates(cfg, dataset, templates)
    parser.save(cfg.processed_dir / f"drain_{dataset}.bin")

    stats = {
        "dataset": dataset,
        "events": offset,
        "templates": len(templates),
        "distinct_masked_messages": len(parser.cache),
        "cache_hit_rate": parser.cache_hit_rate,
        "mine_seconds": mine_seconds,
        "seconds": time.perf_counter() - started,
    }
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    (cfg.reports_dir / f"parse_{dataset}.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return stats


def _write_templates(cfg: LogPulseConfig, dataset: str, templates: dict[int, str]) -> None:
    path = cfg.table_path("templates", dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = connect_raw()
    rows = con.execute(
        """
        SELECT template_id, count(*), min(ts), max(ts),
               list_sort(list(DISTINCT service) FILTER (service IS NOT NULL))
        FROM read_parquet(?)
        GROUP BY template_id
        ORDER BY template_id
        """,
        [str(cfg.table_path("events", dataset))],
    ).fetchall()
    con.close()
    table = pa.Table.from_pylist(
        [
            {
                "template_id": tid,
                "dataset": dataset,
                "template": templates[tid],
                "count": count,
                "first_seen": first,
                "last_seen": last,
                "services": services or [],
            }
            for tid, count, first, last, services in rows
        ],
        schema=TEMPLATE_SCHEMA,
    )
    pq.write_table(table, path, compression="zstd")
