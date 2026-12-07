"""First-order Markov sequence anomaly detector over template sessions (D1.4.6)."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from logpulse.detect.base import Detector, ScoredItem, ensure_utc_datetime, to_polars
from logpulse.evidence.models import Attribution, Scope, TimeWindow

_START_TOKEN = -1
_END_TOKEN = -2
_UNK_TOKEN = -3


class MarkovSequence(Detector):
    """First-order Markov chain over per-session template sequences with Laplace smoothing (D1.4.6).

    Fits transition probabilities `P(next | prev)` on OpenStack normal sessions or BGL train-period
    node-window sessions. Scores each session by:
        `score = mean_nll + low_prob_weight * count(P(next | prev) < epsilon)`
    and records the most surprising transitions as evidence attributions.
    """

    name = "markov_sequence"
    version = "0.1.0"

    def __init__(
        self,
        *,
        smoothing: float = 1.0,
        low_prob_epsilon: float = 0.01,
        low_prob_weight: float = 0.5,
        threshold_percentile: float = 95.0,
        min_seq_len: int = 2,
        top_k_transitions: int = 5,
        max_log_ids: int = 20,
        template_texts: dict[int, str] | None = None,
    ) -> None:
        self.smoothing = smoothing
        self.low_prob_epsilon = low_prob_epsilon
        self.low_prob_weight = low_prob_weight
        self.threshold_percentile = threshold_percentile
        self.min_seq_len = min_seq_len
        self.top_k_transitions = top_k_transitions
        self.max_log_ids = max_log_ids
        self.template_texts: dict[int, str] = dict(template_texts or {})

        self._vocab: set[int] = set()
        self._bigram_counts: Counter[tuple[int, int]] = Counter()
        self._prev_counts: Counter[int] = Counter()
        self._vocab_size: int = 2  # <END> + <UNK>
        self.threshold_: float = 0.0
        self._fitted = False

    def register_templates(self, templates_df: pl.DataFrame | pd.DataFrame) -> MarkovSequence:
        df = to_polars(templates_df)
        for row in df.iter_rows(named=True):
            tid = int(row["template_id"])
            if "template" in row and row["template"] is not None:
                self.template_texts[tid] = str(row["template"])
        return self

    def _transition_prob(self, prev_tok: int, next_tok: int) -> float:
        p_mapped = prev_tok if (prev_tok == _START_TOKEN or prev_tok in self._vocab) else _UNK_TOKEN
        n_mapped = next_tok if (next_tok == _END_TOKEN or next_tok in self._vocab) else _UNK_TOKEN
        count = self._bigram_counts.get((p_mapped, n_mapped), 0)
        denom = self._prev_counts.get(p_mapped, 0) + self.smoothing * self._vocab_size
        return (count + self.smoothing) / max(denom, 1e-12)

    def _score_sequence_fast(self, seq: list[int]) -> tuple[float, float, int]:
        """Fast inner scorer without allocating per-transition dicts (used for fit & non-anomalies)."""
        vocab = self._vocab
        bigram_get = self._bigram_counts.get
        prev_get = self._prev_counts.get
        alpha = self.smoothing
        alpha_v = alpha * self._vocab_size
        eps = self.low_prob_epsilon

        prev_tok = _START_TOKEN
        nll_sum = 0.0
        n_low_prob = 0
        n_steps = len(seq) + 1

        for raw_tok in seq:
            tok = int(raw_tok)
            p_m = prev_tok if (prev_tok == _START_TOKEN or prev_tok in vocab) else _UNK_TOKEN
            n_m = tok if tok in vocab else _UNK_TOKEN
            prob = (bigram_get((p_m, n_m), 0) + alpha) / (prev_get(p_m, 0) + alpha_v)
            nll_sum -= math.log(prob if prob > 1e-12 else 1e-12)
            if prob < eps:
                n_low_prob += 1
            prev_tok = tok

        # Final transition -> <END>
        p_m = prev_tok if (prev_tok == _START_TOKEN or prev_tok in vocab) else _UNK_TOKEN
        prob = (bigram_get((p_m, _END_TOKEN), 0) + alpha) / (prev_get(p_m, 0) + alpha_v)
        nll_sum -= math.log(prob if prob > 1e-12 else 1e-12)
        if prob < eps:
            n_low_prob += 1

        mean_nll = nll_sum / n_steps if n_steps > 0 else 0.0
        total_score = mean_nll + self.low_prob_weight * n_low_prob
        return total_score, mean_nll, n_low_prob

    def _score_sequence(
        self,
        seq: list[int],
        event_ids: list[int] | None = None,
    ) -> tuple[float, float, int, list[dict[str, Any]], list[int]]:
        """Score a single template sequence and return offending transitions & log IDs."""
        tokens = [_START_TOKEN, *[int(t) for t in seq], _END_TOKEN]
        nlls: list[float] = []
        n_low_prob = 0
        transitions: list[dict[str, Any]] = []

        for pos in range(len(tokens) - 1):
            prev_tok = tokens[pos]
            next_tok = tokens[pos + 1]
            prob = self._transition_prob(prev_tok, next_tok)
            nll = -math.log(max(prob, 1e-12))
            nlls.append(nll)
            is_low = prob < self.low_prob_epsilon
            if is_low:
                n_low_prob += 1

            # Map transition position back to the triggering event_id in `seq`
            ev_id: int | None = None
            if event_ids:
                # pos == 0 is <START> -> seq[0]; pos == len(seq) is seq[-1] -> <END>
                seq_idx = min(pos, len(event_ids) - 1)
                if 0 <= seq_idx < len(event_ids):
                    ev_id = int(event_ids[seq_idx])

            transitions.append(
                {
                    "position": pos,
                    "prev_template": prev_tok,
                    "next_template": next_tok,
                    "probability": prob,
                    "nll": nll,
                    "is_low_prob": is_low,
                    "event_id": ev_id,
                }
            )

        mean_nll = float(np.mean(nlls)) if nlls else 0.0
        total_score = mean_nll + self.low_prob_weight * n_low_prob

        transitions.sort(key=lambda t: t["nll"], reverse=True)
        top_transitions = transitions[: self.top_k_transitions]

        cited_log_ids: list[int] = []
        seen_ids: set[int] = set()
        for tr in transitions:
            if tr["event_id"] is not None and tr["event_id"] not in seen_ids:
                cited_log_ids.append(tr["event_id"])
                seen_ids.add(tr["event_id"])
                if len(cited_log_ids) >= self.max_log_ids:
                    break

        return total_score, mean_nll, n_low_prob, top_transitions, cited_log_ids

    def _label_token(self, tok: int) -> str:
        if tok == _START_TOKEN:
            return "<START>"
        if tok == _END_TOKEN:
            return "<END>"
        if tok == _UNK_TOKEN:
            return "<UNK>"
        return f"E{tok}"

    def _build_attributions(self, top_transitions: list[dict[str, Any]]) -> list[Attribution]:
        attrs: list[Attribution] = []
        for tr in top_transitions:
            p_tok = int(tr["prev_template"])
            n_tok = int(tr["next_template"])
            p_lbl = self._label_token(p_tok)
            n_lbl = self._label_token(n_tok)
            p_txt = self.template_texts.get(p_tok, p_lbl)
            n_txt = self.template_texts.get(n_tok, n_lbl)
            tid = n_tok if n_tok >= 0 else (p_tok if p_tok >= 0 else None)
            attrs.append(
                Attribution(
                    feature=f"transition:{p_lbl}->{n_lbl}",
                    value=round(float(tr["nll"]), 4),
                    baseline=round(float(tr["probability"]), 6),
                    template_id=tid,
                    description=f"P({n_lbl} | {p_lbl})={tr['probability']:.4g} ({p_txt} -> {n_txt})",
                )
            )
        return attrs

    def fit(
        self,
        train: pl.DataFrame | pd.DataFrame,
        *,
        templates: pl.DataFrame | pd.DataFrame | None = None,
        **kwargs: Any,
    ) -> MarkovSequence:
        if templates is not None:
            self.register_templates(templates)

        df = to_polars(train)
        self._vocab.clear()
        self._bigram_counts.clear()
        self._prev_counts.clear()

        if "template_seq" not in df.columns or df.is_empty():
            self._vocab_size = 2
            self.threshold_ = 0.0
            self._fitted = True
            return self

        filtered = df.filter(pl.col("template_seq").list.len() >= self.min_seq_len)
        seqs = filtered["template_seq"].to_list()
        bigram = self._bigram_counts
        prev_cnt = self._prev_counts
        vocab = self._vocab

        for seq in seqs:
            vocab.update(seq)
            prev_tok = _START_TOKEN
            for tok in seq:
                bigram[(prev_tok, tok)] += 1
                prev_cnt[prev_tok] += 1
                prev_tok = tok
            bigram[(prev_tok, _END_TOKEN)] += 1
            prev_cnt[prev_tok] += 1

        self._vocab_size = len(vocab) + 2  # + <END> + <UNK>

        if seqs:
            train_scores = [self._score_sequence_fast(seq)[0] for seq in seqs]
            self.threshold_ = float(np.percentile(train_scores, self.threshold_percentile))
        else:
            self.threshold_ = 0.0

        self._fitted = True
        return self

    def score(self, data: pl.DataFrame | pd.DataFrame, **kwargs: Any) -> list[ScoredItem]:
        if not self._fitted:
            raise RuntimeError("MarkovSequence must be fitted before calling score().")

        df = to_polars(data)
        if df.is_empty() or "template_seq" not in df.columns:
            return []

        filtered = df.filter(pl.col("template_seq").list.len() >= self.min_seq_len)
        if filtered.is_empty():
            return []

        n = filtered.height
        datasets = filtered["dataset"].to_list() if "dataset" in filtered.columns else ["unknown"] * n
        session_ids = filtered["session_id"].to_list() if "session_id" in filtered.columns else [""] * n
        kinds = filtered["kind"].to_list() if "kind" in filtered.columns else ["instance"] * n
        instance_ids = filtered["instance_id"].to_list() if "instance_id" in filtered.columns else [None] * n
        hosts = filtered["host"].to_list() if "host" in filtered.columns else [None] * n
        starts = filtered["start"].to_list()
        ends = filtered["end"].to_list()
        seqs = filtered["template_seq"].to_list()
        has_ev_ids = "event_ids" in filtered.columns
        event_ids_col = filtered["event_ids"].to_list() if has_ev_ids else [None] * n

        items: list[ScoredItem] = []
        thresh = self.threshold_

        for i in range(n):
            seq = seqs[i]
            total_score, mean_nll, n_low_prob = self._score_sequence_fast(seq)
            is_anom = total_score > thresh

            dataset = str(datasets[i] or "unknown")
            session_id = str(session_ids[i] or "")
            kind = str(kinds[i] or "instance")
            inst_id = instance_ids[i]
            host = hosts[i]

            if kind == "instance" or inst_id is not None:
                scope = Scope(type="instance", id=str(inst_id or session_id))
            else:
                scope = Scope(type="host", id=str(host or session_id))

            start_dt = ensure_utc_datetime(starts[i])
            end_dt = ensure_utc_datetime(ends[i])
            if end_dt < start_dt:
                end_dt = start_dt

            if is_anom:
                raw_ev_ids = event_ids_col[i]
                ev_ids = [int(e) for e in raw_ev_ids] if raw_ev_ids else None
                total_score, mean_nll, n_low_prob, top_tr, cited_log_ids = self._score_sequence(
                    seq, event_ids=ev_ids
                )
                attrs = self._build_attributions(top_tr)
                top_desc = ""
                if top_tr:
                    t0 = top_tr[0]
                    top_desc = (
                        f"; worst {self._label_token(int(t0['prev_template']))}->"
                        f"{self._label_token(int(t0['next_template']))} "
                        f"(P={t0['probability']:.4g})"
                    )
                summary = (
                    f"Anomalous template sequence for {scope.type}:{scope.id} "
                    f"(score={total_score:.3f}, mean_nll={mean_nll:.3f}, "
                    f"low_prob_transitions={n_low_prob}{top_desc})"
                )
                meta = {
                    "session_id": session_id,
                    "kind": kind,
                    "seq_len": len(seq),
                    "mean_nll": round(mean_nll, 6),
                    "n_low_prob": n_low_prob,
                    "offending_transitions": top_tr,
                }
            else:
                attrs = []
                cited_log_ids = []
                summary = ""
                meta = {
                    "session_id": session_id,
                    "kind": kind,
                    "seq_len": len(seq),
                    "mean_nll": round(mean_nll, 6),
                    "n_low_prob": n_low_prob,
                }

            items.append(
                ScoredItem(
                    dataset=dataset,
                    detector=self.name,
                    scope=scope,
                    window=TimeWindow(start=start_dt, end=end_dt),
                    score=float(total_score),
                    threshold=float(thresh),
                    is_anomaly=is_anom,
                    signal="sequence_transition",
                    summary=summary,
                    log_ids=cited_log_ids,
                    metric_refs=[f"{dataset}/session/{session_id}"],
                    attributions=attrs,
                    metadata=meta,
                )
            )

        items.sort(key=lambda it: it.score, reverse=True)
        return items

    def explain(self, item: ScoredItem, **kwargs: Any) -> list[Attribution]:
        return list(item.attributions)
