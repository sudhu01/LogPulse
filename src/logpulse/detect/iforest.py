"""IsolationForest window detector with SHAP TreeExplainer attributions (D1.4.4-4.5)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sklearn.ensemble import IsolationForest

from logpulse.detect.base import (
    Detector,
    ScoredItem,
    ensure_utc_datetime,
    make_metric_ref,
    to_polars,
    window_duration,
)
from logpulse.evidence.models import Anomaly, Attribution, Scope, TimeWindow
from logpulse.explain.shap_explain import ShapIForestExplainer, parse_template_id_from_feature

_META_COLS = frozenset(
    {
        "dataset",
        "window_start",
        "window_size",
        "scope_type",
        "scope_id",
        "split",
    }
)


class IForestWindow(Detector):
    """IsolationForest over proportion-normalised template counts + error_rate + n_unique_templates (D1.4.4).

    Uses `shap.TreeExplainer` (D1.4.5) to attach the top-5 feature attributions mapped back to
    template text on every anomaly evidence object.
    """

    name = "iforest_window"
    version = "0.1.0"

    def __init__(
        self,
        *,
        n_estimators: int = 300,
        contamination: str | float = "auto",
        threshold_percentile: float = 99.0,
        random_state: int = 42,
        extra_features: tuple[str, ...] = ("error_rate", "n_unique_templates"),
        shap_top_k: int = 5,
        auto_normalize_templates: bool = True,
        template_texts: dict[int, str] | None = None,
        default_dataset: str = "unknown",
        default_scope_type: str = "rack",
        default_window_size: str = "5m",
    ) -> None:
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.threshold_percentile = threshold_percentile
        self.random_state = random_state
        self.extra_features = tuple(extra_features)
        self.shap_top_k = shap_top_k
        self.auto_normalize_templates = auto_normalize_templates
        self.template_texts: dict[int, str] = dict(template_texts or {})
        self.default_dataset = default_dataset
        self.default_scope_type = default_scope_type
        self.default_window_size = default_window_size

        self.model_: IsolationForest | None = None
        self.feature_names_: list[str] = []
        self.template_cols_: list[str] = []
        self.feature_baselines_: dict[str, float] = {}
        self.threshold_: float = 0.0
        self._explainer: ShapIForestExplainer | None = None

    def register_templates(self, templates_df: pl.DataFrame | pd.DataFrame) -> IForestWindow:
        df = to_polars(templates_df)
        for row in df.iter_rows(named=True):
            tid = int(row["template_id"])
            if "template" in row and row["template"] is not None:
                self.template_texts[tid] = str(row["template"])
        if self._explainer is not None:
            self._explainer.template_lookup = dict(self.template_texts)
        return self

    def _prepare_frame(
        self,
        data: pl.DataFrame | pd.DataFrame,
        metrics: pl.DataFrame | pd.DataFrame | None = None,
        *,
        scope_type: str | None = None,
        window_size: str | None = None,
    ) -> pl.DataFrame:
        df = to_polars(data)
        if metrics is not None:
            mdf = to_polars(metrics)
            if scope_type is not None and "scope_type" in mdf.columns:
                mdf = mdf.filter(pl.col("scope_type") == scope_type)
            if window_size is not None and "window_size" in mdf.columns:
                mdf = mdf.filter(pl.col("window_size") == window_size)
            join_keys = [k for k in ("window_start", "scope_id") if k in df.columns and k in mdf.columns]
            extra_cols = [
                c
                for c in (*self.extra_features, "dataset", "scope_type", "window_size", "n_events")
                if c in mdf.columns and c not in df.columns
            ]
            if join_keys and extra_cols:
                df = df.join(mdf.select(join_keys + extra_cols), on=join_keys, how="left")
        return df

    def _extract_matrix(self, df: pl.DataFrame, *, fit_mode: bool) -> np.ndarray:
        if fit_mode:
            tpl_cols = [
                c
                for c in df.columns
                if parse_template_id_from_feature(c) is not None or c == "other"
            ]
            extra = [c for c in self.extra_features if c in df.columns and c not in tpl_cols]
            if not tpl_cols and not extra:
                # Fallback: any numeric column not in metadata
                numeric_dtypes = {
                    pl.Int8, pl.Int16, pl.Int32, pl.Int64,
                    pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
                    pl.Float32, pl.Float64,
                }
                extra = [
                    c for c in df.columns
                    if c not in _META_COLS and df.schema[c] in numeric_dtypes
                ]
            self.template_cols_ = tpl_cols
            self.feature_names_ = tpl_cols + extra

        if not self.feature_names_:
            return np.zeros((df.height, 0), dtype=np.float64)

        cols_arrays: list[np.ndarray] = []
        for col in self.feature_names_:
            if col in df.columns:
                arr = df[col].cast(pl.Float64).fill_null(0.0).fill_nan(0.0).to_numpy()
            else:
                arr = np.zeros(df.height, dtype=np.float64)
            cols_arrays.append(arr)

        mat = np.column_stack(cols_arrays).astype(np.float64, copy=False)

        # Auto row-normalize template columns if counts rather than proportions were provided
        if self.auto_normalize_templates and self.template_cols_:
            n_tpl = len(self.template_cols_)
            tpl_block = mat[:, :n_tpl]
            row_sums = tpl_block.sum(axis=1, keepdims=True)
            if row_sums.size > 0 and float(np.max(row_sums)) > 1.05:
                safe_sums = np.where(row_sums > 0.0, row_sums, 1.0)
                mat[:, :n_tpl] = tpl_block / safe_sums

        return mat

    def fit(
        self,
        train: pl.DataFrame | pd.DataFrame,
        *,
        metrics: pl.DataFrame | pd.DataFrame | None = None,
        templates: pl.DataFrame | pd.DataFrame | None = None,
        scope_type: str | None = None,
        window_size: str | None = None,
        **kwargs: Any,
    ) -> IForestWindow:
        if templates is not None:
            self.register_templates(templates)

        df = self._prepare_frame(train, metrics, scope_type=scope_type, window_size=window_size)
        if df.is_empty():
            raise ValueError("Cannot fit IForestWindow on an empty training DataFrame.")

        x_train = self._extract_matrix(df, fit_mode=True)
        if x_train.shape[1] == 0:
            raise ValueError("No feature columns found for IForestWindow.")

        model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        model.fit(x_train)
        self.model_ = model

        # Higher score = more anomalous (-decision_function)
        train_scores = -model.decision_function(x_train)
        self.threshold_ = float(np.percentile(train_scores, self.threshold_percentile))

        medians = np.median(x_train, axis=0)
        self.feature_baselines_ = {
            fname: float(medians[i]) for i, fname in enumerate(self.feature_names_)
        }
        self._explainer = ShapIForestExplainer(
            model=model,
            feature_names=self.feature_names_,
            feature_baselines=self.feature_baselines_,
            template_lookup=self.template_texts,
            top_k=self.shap_top_k,
        )
        return self

    def score(
        self,
        data: pl.DataFrame | pd.DataFrame,
        *,
        metrics: pl.DataFrame | pd.DataFrame | None = None,
        dataset: str | None = None,
        scope_type: str | None = None,
        window_size: str | None = None,
        **kwargs: Any,
    ) -> list[ScoredItem]:
        if self.model_ is None:
            raise RuntimeError("IForestWindow must be fitted before calling score().")

        df = self._prepare_frame(data, metrics, scope_type=scope_type, window_size=window_size)
        if df.is_empty():
            return []

        x_eval = self._extract_matrix(df, fit_mode=False)
        raw_scores = -self.model_.decision_function(x_eval)

        ds_default = dataset or self.default_dataset
        st_default = scope_type or self.default_scope_type
        ws_default = window_size or self.default_window_size

        items: list[ScoredItem] = []
        for idx, row in enumerate(df.iter_rows(named=True)):
            ds_str = str(row.get("dataset") or ds_default)
            st_str = str(row.get("scope_type") or st_default)
            sid_str = str(row.get("scope_id") or "global")
            ws_str = str(row.get("window_size") or ws_default)
            win_start = ensure_utc_datetime(row["window_start"])
            win_end = win_start + window_duration(ws_str)
            score_val = float(raw_scores[idx])
            is_anom = score_val > self.threshold_
            metric_ref = make_metric_ref(ds_str, st_str, sid_str, win_start, ws_str)

            items.append(
                ScoredItem(
                    dataset=ds_str,
                    detector=self.name,
                    scope=Scope(type=st_str, id=sid_str),
                    window=TimeWindow(start=win_start, end=win_end),
                    score=score_val,
                    threshold=self.threshold_,
                    is_anomaly=is_anom,
                    signal="template_mix",
                    summary=(
                        f"IsolationForest anomalous template mix on {st_str}:{sid_str} "
                        f"(score={score_val:.4f}, threshold={self.threshold_:.4f})"
                    ),
                    metric_refs=[metric_ref],
                    metadata={
                        "window_size": ws_str,
                        "_feature_vector": x_eval[idx].tolist(),
                    },
                )
            )
        return items

    def explain(self, item: ScoredItem, **kwargs: Any) -> list[Attribution]:
        if self._explainer is None:
            raise RuntimeError("IForestWindow must be fitted before calling explain().")
        vec = item.metadata.get("_feature_vector")
        if vec is None:
            return list(item.attributions)
        return self._explainer.explain_row(np.asarray(vec, dtype=np.float64), top_k=self.shap_top_k)

    def to_evidence(
        self,
        items: list[ScoredItem],
        *,
        only_anomalies: bool = True,
        log_id_resolver: Any | None = None,
    ) -> list[Anomaly]:
        """Batch-compute SHAP explanations for all emitted anomalies and build Evidence objects."""
        selected = [it for it in items if (not only_anomalies or it.is_anomaly)]
        if not selected:
            return []

        if self._explainer is not None:
            vectors: list[np.ndarray] = []
            vec_indices: list[int] = []
            for i, it in enumerate(selected):
                if not it.attributions and "_feature_vector" in it.metadata:
                    vectors.append(np.asarray(it.metadata["_feature_vector"], dtype=np.float64))
                    vec_indices.append(i)

            if vectors:
                batch_attrs = self._explainer.explain_batch(
                    np.vstack(vectors), top_k=self.shap_top_k
                )
                for idx_pos, attrs in zip(vec_indices, batch_attrs, strict=True):
                    selected[idx_pos].attributions = attrs
                    if attrs:
                        top = attrs[0]
                        top_desc = top.description or top.feature
                        selected[idx_pos].summary = (
                            f"Anomalous template mix on {selected[idx_pos].scope.type}:"
                            f"{selected[idx_pos].scope.id} driven by {top_desc} "
                            f"(val={top.value:.3g}, base={top.baseline if top.baseline is not None else 0.0:.3g}, "
                            f"shap={top.shap if top.shap is not None else 0.0:+.3f})"
                        )

        anomalies: list[Anomaly] = []
        for item in selected:
            clean_meta = {k: v for k, v in item.metadata.items() if k != "_feature_vector"}
            log_ids = list(item.log_ids)
            if not log_ids and log_id_resolver is not None:
                log_ids = list(log_id_resolver(item))
            anomalies.append(
                Anomaly(
                    anomaly_id="",
                    dataset=item.dataset,
                    detector=self.name,
                    detectors=[self.name],
                    detector_version=self.version,
                    scope=item.scope,
                    window=item.window,
                    score=float(item.score),
                    raw_score=float(item.score),
                    threshold=float(item.threshold),
                    signal=item.signal,
                    summary=item.summary,
                    attributions=list(item.attributions),
                    log_ids=log_ids,
                    metric_refs=list(item.metric_refs),
                    metadata=clean_meta,
                )
            )
        return anomalies
