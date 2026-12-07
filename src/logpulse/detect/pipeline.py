"""End-to-end Day 1 detection pipeline over processed Parquet tables (D1.4)."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from logpulse.config import LogPulseConfig, get_config
from logpulse.detect.base import ScoredItem
from logpulse.detect.ensemble import EnsembleRanker
from logpulse.detect.iforest import IForestWindow
from logpulse.detect.markov import MarkovSequence
from logpulse.detect.rare import RareTemplate
from logpulse.detect.stats import EWMA, RobustZScore
from logpulse.evidence.models import Anomaly
from logpulse.evidence.store import EvidenceStore


@dataclass
class DetectionRunResult:
    """Outputs of a detection pipeline run for one dataset."""

    dataset: str
    per_detector_anomalies: dict[str, list[Anomaly]] = field(default_factory=dict)
    per_detector_scores: dict[str, list[ScoredItem]] = field(default_factory=dict)
    ranked_anomalies: list[Anomaly] = field(default_factory=list)
    scores_table_path: Path | None = None


def _split_train_eval(df: pl.DataFrame, dataset: str, config: LogPulseConfig) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split a processed table into (train_df, score_df) without ever reading labels."""
    if "split" in df.columns:
        train_val = "normal" if dataset == "openstack" else "train"
        train_df = df.filter(pl.col("split") == train_val)
        if not train_df.is_empty():
            return train_df, df

    time_col = "window_start" if "window_start" in df.columns else ("start" if "start" in df.columns else None)
    if dataset == "bgl" and time_col is not None:
        train_df = df.filter(
            (pl.col(time_col) >= config.bgl_split.train_start)
            & (pl.col(time_col) <= config.bgl_split.train_end)
        )
        if not train_df.is_empty():
            return train_df, df

    return df, df


def _resolve_contract_parquet(processed_dir: Path, table: str, dataset: str) -> Path | None:
    """Resolve Parquet paths matching the D1.0-D1.3 data contract and flat fallbacks."""
    candidates = [
        processed_dir / table / f"dataset={dataset}" / f"{table}.parquet",
        processed_dir / table / f"dataset={dataset}",
        processed_dir / dataset / f"{table}.parquet",
        processed_dir / f"{table}_{dataset}.parquet",
        processed_dir / f"{table}.parquet",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def _read_parquet_filtered(path: Path, dataset: str) -> pl.DataFrame:
    if path.is_dir():
        files = sorted(path.glob("*.parquet"))
        if not files:
            return pl.DataFrame()
        df = pl.concat([pl.read_parquet(f) for f in files], how="diagonal_relaxed")
    else:
        df = pl.read_parquet(path)
    if "dataset" in df.columns:
        df = df.filter(pl.col("dataset") == dataset)
    return df


def _resolve_matrix_files(processed_dir: Path, dataset: str, prefix: str, window_size: str) -> list[tuple[str, Path]]:
    """Find matrix Parquet files under `matrices/dataset=<ds>/{counts,props}_<scope>_<window>.parquet`."""
    dirs = [
        processed_dir / "matrices" / f"dataset={dataset}",
        processed_dir / dataset / "matrices",
        processed_dir / "matrices",
    ]
    found: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    pattern = f"{prefix}_*_{window_size}.parquet"
    for d in dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob(pattern)):
            if p in seen:
                continue
            seen.add(p)
            stem = p.stem  # e.g. props_rack_5m
            middle = stem[len(prefix) + 1 : -(len(window_size) + 1)]
            found.append((middle or "global", p))
    return found


def _enrich_anomalies_with_log_ids(
    anomalies: list[Anomaly],
    events_path: Path | None,
    dataset: str,
    *,
    max_anomalies: int = 2500,
    max_ids: int = 10,
) -> list[Anomaly]:
    """Attach sample non-label `event_id`s to top ranked anomalies using a single DuckDB temp table."""
    if not anomalies or events_path is None or not events_path.exists():
        return anomalies

    need_indices = [i for i, a in enumerate(anomalies[:max_anomalies]) if not a.log_ids]
    if not need_indices:
        return anomalies

    glob_target = (
        str(events_path / "**" / "*.parquet") if events_path.is_dir() else str(events_path)
    ).replace("\\", "/")

    con = duckdb.connect(":memory:")
    try:
        desc = con.execute(f"DESCRIBE SELECT * FROM read_parquet('{glob_target}')").fetchall()
        cols = {row[0] for row in desc if row[0].lower() != "label"}
        if "event_id" not in cols or "ts" not in cols:
            return anomalies

        keep_cols = [c for c in ("event_id", "ts", "rack", "service", "host", "instance_id") if c in cols]
        where_ds = f"WHERE dataset = '{dataset}'" if "dataset" in cols else ""
        con.execute(
            f"CREATE TEMP TABLE _ev AS SELECT {', '.join(keep_cols)} "
            f"FROM read_parquet('{glob_target}') {where_ds} ORDER BY ts"
        )

        updated = list(anomalies)
        for idx in need_indices:
            anom = updated[idx]
            where = ["ts >= ?", "ts <= ?"]
            params: list[Any] = [anom.window.start, anom.window.end]
            st, sid = anom.scope.type, anom.scope.id
            if st == "rack" and "rack" in cols:
                where.append("rack = ?")
                params.append(sid)
            elif st == "service" and "service" in cols:
                where.append("service = ?")
                params.append(sid)
            elif st in ("host", "node") and "host" in cols:
                where.append("host = ?")
                params.append(sid)
            elif st == "instance" and "instance_id" in cols:
                where.append("instance_id = ?")
                params.append(sid)

            sql = f"SELECT event_id FROM _ev WHERE {' AND '.join(where)} LIMIT {int(max_ids)}"
            ids = [int(r[0]) for r in con.execute(sql, params).fetchall()]
            if ids:
                updated[idx] = anom.model_copy(update={"log_ids": ids})
        return updated
    finally:
        con.close()


def _save_scores_parquet(
    per_detector_scores: dict[str, list[ScoredItem]],
    out_path: Path,
) -> Path:
    """Persist continuous per-detector scores for evaluation (PR-AUC & instance ranking)."""
    rows: list[dict[str, Any]] = []
    for det_name, items in per_detector_scores.items():
        for it in items:
            rows.append(
                {
                    "dataset": it.dataset,
                    "detector": det_name,
                    "scope_type": it.scope.type,
                    "scope_id": it.scope.id,
                    "window_start": it.window.start,
                    "window_end": it.window.end,
                    "window_size": str(it.metadata.get("window_size", "")),
                    "score": float(it.score),
                    "threshold": float(it.threshold),
                    "is_anomaly": bool(it.is_anomaly),
                    "signal": it.signal,
                }
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        pl.DataFrame(rows).write_parquet(out_path)
    else:
        pl.DataFrame(
            schema={
                "dataset": pl.Utf8,
                "detector": pl.Utf8,
                "scope_type": pl.Utf8,
                "scope_id": pl.Utf8,
                "window_start": pl.Datetime("us", "UTC"),
                "window_end": pl.Datetime("us", "UTC"),
                "window_size": pl.Utf8,
                "score": pl.Float64,
                "threshold": pl.Float64,
                "is_anomaly": pl.Boolean,
                "signal": pl.Utf8,
            }
        ).write_parquet(out_path)
    return out_path


def _select_top_anomalies(items: list[ScoredItem], limit: int) -> list[ScoredItem]:
    """Select up to `limit` highest-scoring flagged items before evidence materialisation."""
    flagged = [it for it in items if it.is_anomaly]
    if len(flagged) <= limit:
        return flagged
    flagged.sort(key=lambda it: it.score, reverse=True)
    return flagged[:limit]


def run_detection_pipeline(
    dataset: str,
    *,
    config: LogPulseConfig | None = None,
    store: EvidenceStore | None = None,
    window_size: str | None = None,
    save_models: bool = True,
    max_evidence_per_detector: int = 2000,
    max_ranked_anomalies: int = 5000,
) -> DetectionRunResult:
    """Run all Day 1 detectors + SHAP + ensemble ranking for `dataset` (D1.4).

    Strictly reads only non-label tables (`window_metrics`, `templates`, `matrices`, `sessions`,
    and non-label `events` columns for sample log_ids). Never touches ground-truth labels.
    """
    cfg = config or get_config()
    cfg.ensure_dirs()
    win_size = window_size or cfg.default_window_size
    evidence_store = store or EvidenceStore(cfg.evidence_dir)

    templates_path = _resolve_contract_parquet(cfg.processed_dir, "templates", dataset)
    templates_df = _read_parquet_filtered(templates_path, dataset) if templates_path else pl.DataFrame()

    wm_path = _resolve_contract_parquet(cfg.processed_dir, "window_metrics", dataset)
    wm_df = _read_parquet_filtered(wm_path, dataset) if wm_path else pl.DataFrame()
    if not wm_df.is_empty() and "window_size" in wm_df.columns:
        wm_filtered = wm_df.filter(pl.col("window_size") == win_size)
        if not wm_filtered.is_empty():
            wm_df = wm_filtered

    sessions_path = _resolve_contract_parquet(cfg.processed_dir, "sessions", dataset)
    sessions_df = _read_parquet_filtered(sessions_path, dataset) if sessions_path else pl.DataFrame()

    events_path = _resolve_contract_parquet(cfg.processed_dir, "events", dataset)

    result = DetectionRunResult(dataset=dataset)
    all_raw_anomalies: list[Anomaly] = []

    # 1. RobustZScore + EWMA on window_metrics
    if not wm_df.is_empty():
        train_wm, eval_wm = _split_train_eval(wm_df, dataset, cfg)

        z_det = RobustZScore(
            threshold=cfg.detectors.zscore_threshold,
            min_events=cfg.detectors.zscore_min_events,
            min_baseline_windows=cfg.detectors.zscore_min_baseline_windows,
            metrics=cfg.detectors.zscore_metrics,
        ).fit(train_wm)
        z_items = z_det.score(eval_wm)
        z_anoms = z_det.to_evidence(_select_top_anomalies(z_items, max_evidence_per_detector), only_anomalies=True)
        result.per_detector_scores[z_det.name] = z_items
        result.per_detector_anomalies[z_det.name] = z_anoms
        all_raw_anomalies.extend(z_anoms)

        ewma_det = EWMA(
            lam=cfg.detectors.ewma_lambda,
            control_limit=cfg.detectors.ewma_l,
            min_events=cfg.detectors.ewma_min_events,
            min_consecutive=cfg.detectors.ewma_min_consecutive,
            metrics=cfg.detectors.ewma_metrics,
        ).fit(train_wm)
        ewma_items = ewma_det.score(eval_wm)
        ewma_anoms = ewma_det.to_evidence(_select_top_anomalies(ewma_items, max_evidence_per_detector), only_anomalies=True)
        result.per_detector_scores[ewma_det.name] = ewma_items
        result.per_detector_anomalies[ewma_det.name] = ewma_anoms
        all_raw_anomalies.extend(ewma_anoms)

    # 2. RareTemplate on count matrices
    count_matrices = _resolve_matrix_files(cfg.processed_dir, dataset, "counts", win_size)
    rare_items_all: list[ScoredItem] = []
    rare_anoms_all: list[Anomaly] = []
    for scope_type, mat_path in count_matrices:
        mat_df = pl.read_parquet(mat_path)
        if mat_df.is_empty():
            continue
        train_m, eval_m = _split_train_eval(mat_df, dataset, cfg)
        rare_det = RareTemplate(
            frequency_percentile=cfg.detectors.rare_frequency_percentile,
            threshold=cfg.detectors.rare_min_score,
            class_weights=cfg.detectors.event_class_weights,
            default_dataset=dataset,
            default_scope_type=scope_type,
            default_window_size=win_size,
        )
        if not templates_df.is_empty():
            rare_det.register_templates(templates_df)
        rare_det.fit(train_m, dataset=dataset, scope_type=scope_type, window_size=win_size)
        items = rare_det.score(eval_m, dataset=dataset, scope_type=scope_type, window_size=win_size)
        rare_items_all.extend(items)
        rare_anoms_all.extend(rare_det.to_evidence(items, only_anomalies=True))
    if rare_items_all:
        result.per_detector_scores[RareTemplate.name] = rare_items_all
        result.per_detector_anomalies[RareTemplate.name] = rare_anoms_all
        all_raw_anomalies.extend(rare_anoms_all)

    # 3. IForestWindow + SHAP on proportion matrices
    prop_matrices = _resolve_matrix_files(cfg.processed_dir, dataset, "props", win_size)
    if_items_all: list[ScoredItem] = []
    if_anoms_all: list[Anomaly] = []
    for scope_type, mat_path in prop_matrices:
        mat_df = pl.read_parquet(mat_path)
        if mat_df.height < 5:
            continue
        train_m, eval_m = _split_train_eval(mat_df, dataset, cfg)
        if train_m.height < 5:
            continue
        if_det = IForestWindow(
            n_estimators=cfg.detectors.iforest_n_estimators,
            contamination=cfg.detectors.iforest_contamination,
            threshold_percentile=cfg.detectors.iforest_threshold_percentile,
            random_state=cfg.seed,
            shap_top_k=cfg.detectors.shap_top_k,
            default_dataset=dataset,
            default_scope_type=scope_type,
            default_window_size=win_size,
        )
        if not templates_df.is_empty():
            if_det.register_templates(templates_df)
        if_det.fit(
            train_m,
            metrics=wm_df if not wm_df.is_empty() else None,
            scope_type=scope_type,
            window_size=win_size,
        )
        items = if_det.score(
            eval_m,
            metrics=wm_df if not wm_df.is_empty() else None,
            dataset=dataset,
            scope_type=scope_type,
            window_size=win_size,
        )
        if_items_all.extend(items)
        if_anoms_all.extend(if_det.to_evidence(items, only_anomalies=True))
        if save_models:
            model_path = cfg.models_dir / f"iforest_{dataset}_{scope_type}_{win_size}.pkl"
            with model_path.open("wb") as fh:
                pickle.dump(if_det.model_, fh)
    if if_items_all:
        result.per_detector_scores[IForestWindow.name] = if_items_all
        result.per_detector_anomalies[IForestWindow.name] = if_anoms_all
        all_raw_anomalies.extend(if_anoms_all)

    # 4. MarkovSequence on sessions
    if not sessions_df.is_empty():
        train_s, eval_s = _split_train_eval(sessions_df, dataset, cfg)
        markov_det = MarkovSequence(
            smoothing=cfg.detectors.markov_smoothing,
            low_prob_epsilon=cfg.detectors.markov_low_prob_epsilon,
            low_prob_weight=cfg.detectors.markov_low_prob_weight,
            threshold_percentile=cfg.detectors.markov_threshold_percentile,
            min_seq_len=cfg.detectors.markov_min_seq_len,
        )
        if not templates_df.is_empty():
            markov_det.register_templates(templates_df)
        markov_det.fit(train_s)
        m_items = markov_det.score(eval_s)
        m_anoms = markov_det.to_evidence(
            _select_top_anomalies(m_items, max_evidence_per_detector), only_anomalies=True
        )
        result.per_detector_scores[markov_det.name] = m_items
        result.per_detector_anomalies[markov_det.name] = m_anoms
        all_raw_anomalies.extend(m_anoms)

    # 5. Ensemble ranking, post-merge log_id enrichment & persistence
    ranker = EnsembleRanker(min_score=cfg.detectors.ensemble_min_score)
    ranked = ranker.rank(all_raw_anomalies)[:max_ranked_anomalies]
    ranked = _enrich_anomalies_with_log_ids(ranked, events_path, dataset)
    saved_ranked = evidence_store.replace_anomalies(dataset, ranked)
    result.ranked_anomalies = saved_ranked

    # Persist continuous per-detector scores for evaluation (PR-AUC / OpenStack ranking)
    scores_path = cfg.evidence_dir / f"detector_scores_{dataset}.parquet"
    result.scores_table_path = _save_scores_parquet(result.per_detector_scores, scores_path)

    return result
