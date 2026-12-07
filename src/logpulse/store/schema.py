"""Arrow schemas for the tables the data pipeline writes."""

from __future__ import annotations

import pyarrow as pa

TIMESTAMP = pa.timestamp("us", tz="UTC")

# Ingest output: events before template mining.
RAW_EVENT_SCHEMA = pa.schema(
    [
        ("event_id", pa.int64()),
        ("dataset", pa.string()),
        ("split", pa.string()),
        ("ts", TIMESTAMP),
        ("service", pa.string()),
        ("host", pa.string()),
        ("rack", pa.string()),
        ("midplane", pa.string()),
        ("nodecard", pa.string()),
        ("level", pa.string()),
        ("logger", pa.string()),
        ("message", pa.string()),
        ("request_id", pa.string()),
        ("instance_id", pa.string()),
        ("http_status", pa.int16()),
        ("latency_s", pa.float64()),
    ]
)

_split_at = RAW_EVENT_SCHEMA.get_field_index("request_id")
EVENT_SCHEMA = pa.schema(
    [
        *list(RAW_EVENT_SCHEMA)[:_split_at],
        pa.field("template_id", pa.int32()),
        pa.field("params", pa.list_(pa.string())),
        *list(RAW_EVENT_SCHEMA)[_split_at:],
    ]
)

LABEL_SCHEMA = pa.schema([("event_id", pa.int64()), ("label", pa.string())])
