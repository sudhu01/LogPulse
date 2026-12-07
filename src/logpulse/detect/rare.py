"""Rare and unseen template detector weighted by event class (D1.4.3)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from logpulse.detect.base import (
    Detector,
    ScoredItem,
    ensure_utc_datetime,
    make_metric_ref,
    to_polars,
    window_duration,
)
from logpulse.evidence.models import Attribution, Scope, TimeWindow
from logpulse.explain.shap_explain import parse_template_id_from_feature

DEFAULT_EVENT_CLASS_WEIGHTS: dict[str, float] = {
    "error": 3.0,
    "timeout": 2.5,
    "restart": 2.5,
    "resource": 2.0,
    "slow_request": 1.8,
    "warning": 1.5,
    "info": 0.6,
}


class RareTemplate(Detector):
    """Flags windows containing templates unseen in train or below the 1st frequency percentile (D1.4.3).

    Accepts either:
      1. Long-form template counts per window:
         columns `(dataset, window_start, window_size, scope_type, scope_id, template_id, count)`
      2. Wide count matrix (D1.3 contract `matrices/dataset=<ds>/counts_<scope_type>_<window>.parquet`):
         columns `(window_start, scope_id, t<id>..., [other], [dataset], [scope_type], [window_size])`
    """

    name = "rare_template"
    version = "0.1.0"

    def __init__(
        self,
        *,
        frequency_percentile: float = 1.0,
        threshold: float = 1.5,
        class_weights: dict[str, float] | None = None,
        template_classes: dict[int, str] | None = None,
        template_texts: dict[int, str] | None = None,
        default_dataset: str = "unknown",
        default_scope_type: str = "global",
        default_window_size: str = "5m",
    ) -> None:
        self.frequency_percentile = frequency_percentile
        self.threshold = threshold
        self.class_weights = dict(class_weights or DEFAULT_EVENT_CLASS_WEIGHTS)
        self.template_classes: dict[int, str] = dict(template_classes or {})
        self.template_texts: dict[int, str] = dict(template_texts or {})
        self.default_dataset = default_dataset
        self.default_scope_type = default_scope_type
        self.default_window_size = default_window_size

        self._train_counts: dict[int, int] = {}
        self._train_freq: dict[int, float] = {}
        self._total_train_events: int = 0
        self._n_train_windows: int = 0
        self._rare_freq_threshold: float = 0.0
        self._fitted = False

    def register_templates(self, templates_df: pl.DataFrame | pd.DataFrame) -> RareTemplate:
        """Load template text and `event_class` from `templates.parquet`."""
        df = to_polars(templates_df)
        for row in df.iter_rows(named=True):
            tid = int(row["template_id"])
            if "template" in row and row["template"] is not None:
                self.template_texts[tid] = str(row["template"])
            if "event_class" in row and row["event_class"] is not None:
                self.template_classes[tid] = str(row["event_class"]).lower()
        return self

    def _to_long(
        self,
        df: pl.DataFrame,
        *,
        dataset: str | None = None,
        scope_type: str | None = None,
        window_size: str | None = None,
    ) -> pl.DataFrame:
        """Convert either long-form or wide count matrix into standardized long form."""
        ds = dataset or self.default_dataset
        st = scope_type or self.default_scope_type
        ws = window_size or self.default_window_size

        if "template_id" in df.columns and "count" in df.columns:
            out = df
            if "dataset" not in out.columns:
                out = out.with_columns(pl.lit(ds).alias("dataset"))
            if "scope_type" not in out.columns:
                out = out.with_columns(pl.lit(st).alias("scope_type"))
            if "scope_id" not in out.columns:
                out = out.with_columns(pl.lit("global").alias("scope_id"))
            if "window_size" not in out.columns:
                out = out.with_columns(pl.lit(ws).alias("window_size"))
            return out.select(
                ["dataset", "window_start", "window_size", "scope_type", "scope_id", "template_id", "count"]
            )

        # Wide matrix form: columns like t12, tpl:12, etc.
        tpl_cols = [c for c in df.columns if parse_template_id_from_feature(c) is not None]
        if not tpl_cols:
            return pl.DataFrame(
                schema={
                    "dataset": pl.Utf8,
                    "window_start": pl.Datetime("us", "UTC"),
                    "window_size": pl.Utf8,
                    "scope_type": pl.Utf8,
                    "scope_id": pl.Utf8,
                    "template_id": pl.Int32,
                    "count": pl.Int64,
                }
            )

        id_cols = [c for c in ("dataset", "window_start", "window_size", "scope_type", "scope_id") if c in df.columns]
        melted = (
            df.unpivot(index=id_cols, on=tpl_cols, variable_name="_tpl_col", value_name="count")
            .filter(pl.col("count") > 0)
            .with_columns(
                pl.col("_tpl_col")
                .map_elements(parse_template_id_from_feature, return_dtype=pl.Int32)
                .alias("template_id"),
                pl.col("count").cast(pl.Int64),
            )
            .drop("_tpl_col")
        )
        if "dataset" not in melted.columns:
            melted = melted.with_columns(pl.lit(ds).alias("dataset"))
        if "scope_type" not in melted.columns:
            melted = melted.with_columns(pl.lit(st).alias("scope_type"))
        if "scope_id" not in melted.columns:
            melted = melted.with_columns(pl.lit("global").alias("scope_id"))
        if "window_size" not in melted.columns:
            melted = melted.with_columns(pl.lit(ws).alias("window_size"))
        return melted.select(
            ["dataset", "window_start", "window_size", "scope_type", "scope_id", "template_id", "count"]
        )

    def fit(
        self,
        train: pl.DataFrame | pd.DataFrame,
        *,
        templates: pl.DataFrame | pd.DataFrame | None = None,
        dataset: str | None = None,
        scope_type: str | None = None,
        window_size: str | None = None,
        **kwargs: Any,
    ) -> RareTemplate:
        if templates is not None:
            self.register_templates(templates)

        long_df = self._to_long(
            to_polars(train),
            dataset=dataset,
            scope_type=scope_type,
            window_size=window_size,
        )
        self._train_counts.clear()
        self._train_freq.clear()
        self._total_train_events = 0
        self._n_train_windows = 0
        self._rare_freq_threshold = 0.0

        if long_df.is_empty():
            self._fitted = True
            return self

        self._n_train_windows = int(
            long_df.select(["window_start", "scope_type", "scope_id"]).n_unique()
        )
        agg = long_df.group_by("template_id").agg(pl.col("count").sum().alias("total"))
        total_events = int(agg["total"].sum())
        self._total_train_events = max(total_events, 1)

        for row in agg.iter_rows(named=True):
            tid = int(row["template_id"])
            cnt = int(row["total"])
            self._train_counts[tid] = cnt
            self._train_freq[tid] = cnt / self._total_train_events

        freqs = np.array(list(self._train_freq.values()), dtype=np.float64)
        if freqs.size > 0:
            self._rare_freq_threshold = float(np.percentile(freqs, self.frequency_percentile))

        self._fitted = True
        return self

    def score(
        self,
        data: pl.DataFrame | pd.DataFrame,
        *,
        dataset: str | None = None,
        scope_type: str | None = None,
        window_size: str | None = None,
        **kwargs: Any,
    ) -> list[ScoredItem]:
        if not self._fitted:
            raise RuntimeError("RareTemplate must be fitted before calling score().")

        long_df = self._to_long(
            to_polars(data),
            dataset=dataset,
            scope_type=scope_type,
            window_size=window_size,
        )
        if long_df.is_empty():
            return []

        items: list[ScoredItem] = []
        n_train_win = max(self._n_train_windows, 1)

        for (ds, win_start_raw, ws, st, sid), grp in long_df.group_by(
            ["dataset", "window_start", "window_size", "scope_type", "scope_id"],
            maintain_order=False,
        ):
            ds_str = str(ds)
            ws_str = str(ws)
            st_str = str(st)
            sid_str = str(sid)
            win_start = ensure_utc_datetime(win_start_raw)
            win_end = win_start + window_duration(ws_str)

            rare_hits: list[tuple[float, Attribution, dict[str, Any]]] = []
            for row in grp.iter_rows(named=True):
                tid = int(row["template_id"])
                cnt = int(row["count"])
                if cnt <= 0:
                    continue

                train_cnt = self._train_counts.get(tid, 0)
                train_freq = self._train_freq.get(tid, 0.0)
                is_unseen = train_cnt == 0
                is_rare = (not is_unseen) and (train_freq <= self._rare_freq_threshold)
                if not (is_unseen or is_rare):
                    continue

                ev_class = self.template_classes.get(tid, "info")
                cls_weight = self.class_weights.get(ev_class, 1.0)
                rarity_mult = 2.0 if is_unseen else 1.0 + max(
                    0.0,
                    (self._rare_freq_threshold - train_freq)
                    / max(self._rare_freq_threshold, 1e-12),
                )
                contrib = cls_weight * rarity_mult * math.log1p(cnt)

                tag = "UNSEEN" if is_unseen else "RARE"
                tpl_text = self.template_texts.get(tid, "")
                desc = f"[{tag}] ({ev_class}) {tpl_text}".strip()
                attr = Attribution(
                    feature=f"tpl:E{tid}",
                    value=float(cnt),
                    baseline=round(train_cnt / n_train_win, 6),
                    template_id=tid,
                    description=desc,
                )
                rare_hits.append(
                    (
                        contrib,
                        attr,
                        {
                            "template_id": tid,
                            "count": cnt,
                            "train_count": train_cnt,
                            "train_freq": train_freq,
                            "event_class": ev_class,
                            "status": tag.lower(),
                            "contribution": round(contrib, 4),
                        },
                    )
                )

            rare_hits.sort(key=lambda x: x[0], reverse=True)
            total_score = float(sum(h[0] for h in rare_hits))
            top_attrs = [h[1] for h in rare_hits[:5]]
            is_anom = total_score >= self.threshold and len(rare_hits) > 0

            if rare_hits:
                top_info = rare_hits[0][2]
                top_tid = top_info["template_id"]
                top_cls = top_info["event_class"]
                top_status = top_info["status"]
                summary = (
                    f"{len(rare_hits)} {top_status}/rare template(s) on {st_str}:{sid_str}; "
                    f"top tpl:E{top_tid} ({top_cls}, count={top_info['count']})"
                )
            else:
                summary = f"No rare templates on {st_str}:{sid_str}"

            metric_ref = make_metric_ref(ds_str, st_str, sid_str, win_start, ws_str)
            items.append(
                ScoredItem(
                    dataset=ds_str,
                    detector=self.name,
                    scope=Scope(type=st_str, id=sid_str),
                    window=TimeWindow(start=win_start, end=win_end),
                    score=total_score,
                    threshold=float(self.threshold),
                    is_anomaly=is_anom,
                    signal="new_or_rare_template",
                    summary=summary,
                    metric_refs=[metric_ref],
                    attributions=top_attrs,
                    metadata={
                        "window_size": ws_str,
                        "n_rare_templates": len(rare_hits),
                        "rare_freq_threshold": self._rare_freq_threshold,
                        "top_rare_templates": [h[2] for h in rare_hits[:5]],
                    },
                )
            )

        return items

    def explain(self, item: ScoredItem, **kwargs: Any) -> list[Attribution]:
        return list(item.attributions)
