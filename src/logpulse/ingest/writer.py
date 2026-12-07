"""Chunked streaming ingest: raw lines -> interim Parquet, plus the label sink.

Memory is bounded by ``ingest.chunk_size``; the raw file is never loaded whole.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from operator import attrgetter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from logpulse.config import LogPulseConfig, config
from logpulse.ingest.base import LogAdapter
from logpulse.ingest.bgl import BGLAdapter
from logpulse.ingest.openstack import OpenStackAdapter
from logpulse.store.schema import LABEL_SCHEMA, RAW_EVENT_SCHEMA

ADAPTERS = {"bgl": BGLAdapter, "openstack": OpenStackAdapter}


def interim_path(cfg: LogPulseConfig, dataset: str) -> Path:
    return cfg.interim_dir / dataset / "raw_events.parquet"


def stats_path(cfg: LogPulseConfig, dataset: str) -> Path:
    return cfg.interim_dir / dataset / "ingest_stats.json"


def ingest_dataset(
    dataset: str, cfg: LogPulseConfig | None = None, adapter: LogAdapter | None = None
) -> dict:
    cfg = cfg or config
    adapter = adapter or ADAPTERS[dataset](cfg)
    events_path = interim_path(cfg, dataset)
    labels_path = cfg.table_path("labels", dataset)
    events_path.parent.mkdir(parents=True, exist_ok=True)
    labels_path.parent.mkdir(parents=True, exist_ok=True)

    columns = [name for name in RAW_EVENT_SCHEMA.names if name != "event_id"]
    getters = [attrgetter(name) for name in columns]
    started = time.perf_counter()

    files: dict[str, dict] = {}
    irregular: Counter[str] = Counter()
    samples: dict[str, list[str]] = {}
    # (level, is_alert) counts are taken here so no later stage needs to read the labels.
    level_label: Counter[tuple[str, bool]] = Counter()
    categories: Counter[str] = Counter()
    event_id = 0

    # Write to temporary names so a failed run never leaves a half-written table behind.
    events_tmp = events_path.with_suffix(".tmp")
    labels_tmp = labels_path.with_suffix(".tmp")

    with (
        pq.ParquetWriter(events_tmp, RAW_EVENT_SCHEMA, compression="zstd") as events,
        pq.ParquetWriter(labels_tmp, LABEL_SCHEMA, compression="zstd") as labels,
    ):
        records: list = []
        label_ids: list[int] = []
        label_values: list[str] = []

        def flush() -> None:
            if records:
                first_id = event_id - len(records)
                arrays = [pa.array(range(first_id, event_id), pa.int64())]
                for name, get in zip(columns, getters, strict=True):
                    field_type = RAW_EVENT_SCHEMA.field(name).type
                    arrays.append(pa.array([get(r) for r in records], field_type))
                events.write_table(pa.Table.from_arrays(arrays, schema=RAW_EVENT_SCHEMA))
                records.clear()
            if label_ids:
                labels.write_table(
                    pa.Table.from_arrays(
                        [pa.array(label_ids, pa.int64()), pa.array(label_values, pa.string())],
                        schema=LABEL_SCHEMA,
                    )
                )
                label_ids.clear()
                label_values.clear()

        def note(kind: str, file: Path, number: int, line: str) -> None:
            irregular[kind] += 1
            bucket = samples.setdefault(kind, [])
            if len(bucket) < cfg.ingest.malformed_sample_size:
                bucket.append(f"{file.name}:{number}: {line[:300]}")

        for file in adapter.files():
            n_lines = n_events = 0
            instances: set[str] = set()
            with open(file, encoding="utf-8", errors="replace", newline="\n") as handle:
                for number, line in enumerate(handle, start=1):
                    n_lines += 1
                    line = line.rstrip("\r\n")
                    record = adapter.parse_line(line, file)
                    if record is None:
                        note("dropped", file, number, line)
                        continue
                    if record.irregular:
                        note(record.irregular, file, number, line)
                    records.append(record)
                    if record.label is not None:
                        label_ids.append(event_id)
                        label_values.append(record.label)
                        categories[record.label] += 1
                    level_label[(record.level or "UNKNOWN", record.label is not None)] += 1
                    if record.instance_id:
                        instances.add(record.instance_id)
                    event_id += 1
                    n_events += 1
                    if len(records) >= cfg.ingest.chunk_size:
                        flush()
            files[file.name] = {
                "lines": n_lines,
                "events": n_events,
                "distinct_instances": len(instances),
            }
        flush()

    events_tmp.replace(events_path)
    labels_tmp.replace(labels_path)

    stats = {
        "dataset": dataset,
        "lines": sum(f["lines"] for f in files.values()),
        "events": event_id,
        "dropped": irregular.get("dropped", 0),
        "malformed": sum(irregular.values()),
        "irregular_kinds": dict(irregular),
        "irregular_samples": samples,
        "files": files,
        "eval_only_labels": {
            "labelled_events": sum(categories.values()),
            "categories": dict(categories.most_common()),
            "level_by_label": [
                {"level": level, "alert": alert, "count": count}
                for (level, alert), count in sorted(level_label.items())
            ],
        },
        "seconds": time.perf_counter() - started,
    }
    stats_path(cfg, dataset).write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats
