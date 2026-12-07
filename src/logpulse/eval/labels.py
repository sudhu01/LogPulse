"""Ground-truth label reader — the ONLY module in LogPulse that reads `labels.parquet`."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from logpulse.config import LogPulseConfig, get_config


def resolve_labels_path(dataset: str, config: LogPulseConfig | None = None) -> Path | None:
    """Resolve sparse `labels.parquet` matching the D1.0-D1.3 data contract."""
    cfg = config or get_config()
    candidates = [
        cfg.processed_dir / "labels" / f"dataset={dataset}" / "labels.parquet",
        cfg.processed_dir / "labels" / f"dataset={dataset}",
        cfg.processed_dir / dataset / "labels.parquet",
        cfg.processed_dir / f"labels_{dataset}.parquet",
        cfg.processed_dir / "labels.parquet",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def resolve_events_path(dataset: str, config: LogPulseConfig | None = None) -> Path | None:
    cfg = config or get_config()
    candidates = [
        cfg.processed_dir / "events" / f"dataset={dataset}" / "events.parquet",
        cfg.processed_dir / "events" / f"dataset={dataset}",
        cfg.processed_dir / dataset / "events.parquet",
        cfg.processed_dir / f"events_{dataset}.parquet",
        cfg.processed_dir / "events.parquet",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _read_parquet_any(path: Path) -> pl.DataFrame:
    if path.is_dir():
        files = sorted(path.glob("*.parquet"))
        if not files:
            return pl.DataFrame()
        return pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    return pl.read_parquet(path)


def load_labels(
    dataset: str,
    *,
    config: LogPulseConfig | None = None,
    labels_path: Path | str | None = None,
) -> pl.DataFrame:
    """Load sparse ground-truth labels `(event_id, label)` for `dataset`.

    Per the data contract, `labels.parquet` is sparse: only alert / anomalous-instance rows
    are present. Missing `event_id`s are normal (non-alert).
    """
    path = Path(labels_path) if labels_path is not None else resolve_labels_path(dataset, config)
    if path is None or not path.exists():
        return pl.DataFrame(schema={"event_id": pl.Int64, "label": pl.Utf8})

    df = _read_parquet_any(path)
    if df.is_empty():
        return pl.DataFrame(schema={"event_id": pl.Int64, "label": pl.Utf8})

    if "dataset" in df.columns:
        df = df.filter(pl.col("dataset") == dataset)

    df = df.select(
        pl.col("event_id").cast(pl.Int64),
        pl.col("label").cast(pl.Utf8),
    ).filter(pl.col("label").is_not_null() & (pl.col("label") != "") & (pl.col("label") != "-"))
    return df


def load_labeled_events(
    dataset: str,
    *,
    config: LogPulseConfig | None = None,
    events_path: Path | str | None = None,
    labels_path: Path | str | None = None,
    columns: list[str] | None = None,
) -> pl.DataFrame:
    """Left-join `events.parquet` with sparse `labels.parquet` for evaluation only."""
    ev_path = Path(events_path) if events_path is not None else resolve_events_path(dataset, config)
    if ev_path is None or not ev_path.exists():
        return pl.DataFrame()

    if ev_path.is_dir():
        ev_lf = pl.scan_parquet(str(ev_path / "*.parquet"))
    else:
        ev_lf = pl.scan_parquet(str(ev_path))

    schema_names = ev_lf.collect_schema().names()
    if columns is not None:
        keep = [c for c in columns if c in schema_names]
        ev_lf = ev_lf.select(keep)
    if "dataset" in schema_names and (columns is None or "dataset" in columns):
        ev_lf = ev_lf.filter(pl.col("dataset") == dataset)

    events_df = ev_lf.collect()
    labels_df = load_labels(dataset, config=config, labels_path=labels_path)
    return join_events_with_labels(events_df, labels_df)


def join_events_with_labels(events_df: pl.DataFrame, labels_df: pl.DataFrame) -> pl.DataFrame:
    """Left-join events with sparse labels; adds `label` and boolean `is_alert` columns."""
    clean_events = events_df.drop([c for c in events_df.columns if c.lower() == "label"])
    if labels_df.is_empty():
        return clean_events.with_columns(
            pl.lit(None, dtype=pl.Utf8).alias("label"),
            pl.lit(False).alias("is_alert"),
        )
    lbl = labels_df.select(
        pl.col("event_id").cast(pl.Int64),
        pl.col("label").cast(pl.Utf8),
    ).unique(subset=["event_id"], keep="first")

    joined = clean_events.with_columns(pl.col("event_id").cast(pl.Int64)).join(
        lbl, on="event_id", how="left"
    )
    return joined.with_columns(
        (pl.col("label").is_not_null() & (pl.col("label") != "") & (pl.col("label") != "-")).alias(
            "is_alert"
        )
    )
