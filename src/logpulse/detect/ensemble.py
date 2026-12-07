"""Score normalisation, overlapping anomaly merging, and ensemble ranking (D1.4.7)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from logpulse.evidence.models import Anomaly, Attribution, TimeWindow


def normalise_detector_scores(anomalies: list[Anomaly]) -> list[Anomaly]:
    """Normalise anomaly scores per detector onto [0, 1] with threshold anchored at 0.5.

    Within each detector, computes the typical excess `(score - threshold)` across anomalies
    so every detector's severity scale is directly comparable while preserving strict rank order.
    Original raw scores remain in `raw_score` and `metadata["detector_raw_scores"]`.
    """
    by_detector: dict[str, list[Anomaly]] = defaultdict(list)
    for anom in anomalies:
        by_detector[anom.detector].append(anom)

    scales: dict[str, float] = {}
    for det, group in by_detector.items():
        excesses = [max(0.0, (a.raw_score if a.raw_score is not None else a.score) - a.threshold) for a in group]
        pos_excesses = [e for e in excesses if e > 0.0]
        if pos_excesses:
            scales[det] = max(float(np.median(pos_excesses)), 1e-6)
        else:
            scales[det] = max(abs(float(np.median([a.threshold for a in group]))), 1.0)

    normalised: list[Anomaly] = []
    for anom in anomalies:
        raw = anom.raw_score if anom.raw_score is not None else anom.score
        scale = scales.get(anom.detector, 1.0)
        excess = (raw - anom.threshold) / scale
        if excess >= 0.0:
            norm = 0.5 + 0.5 * (excess / (1.0 + excess))
        else:
            norm = 0.5 * (1.0 / (1.0 + abs(excess)))
        norm = round(float(min(max(norm, 0.0), 1.0)), 6)

        meta = dict(anom.metadata)
        meta["normalised_score"] = norm
        meta["raw_threshold"] = anom.threshold
        normalised.append(
            anom.model_copy(
                update={
                    "score": norm,
                    "raw_score": raw,
                    "threshold": 0.5,
                    "metadata": meta,
                }
            )
        )
    return normalised


def _merge_cluster(cluster: list[Anomaly], multi_detector_bonus: float = 0.08) -> Anomaly:
    """Merge a cluster of overlapping anomalies on the same (dataset, scope) into one Evidence object."""
    if len(cluster) == 1:
        single = cluster[0]
        meta = dict(single.metadata)
        meta.setdefault("detector_scores", {single.detector: single.score})
        meta.setdefault("detector_raw_scores", {single.detector: single.raw_score})
        return single.model_copy(update={"metadata": meta})

    # Sort members by normalised score descending so highest-confidence detector leads
    ordered = sorted(cluster, key=lambda a: a.score, reverse=True)
    lead = ordered[0]

    unique_detectors: list[str] = []
    detector_scores: dict[str, float] = {}
    detector_raw_scores: dict[str, float] = {}
    signals: list[str] = []

    for a in ordered:
        for d in a.detectors:
            if d not in unique_detectors:
                unique_detectors.append(d)
        prev = detector_scores.get(a.detector, -1.0)
        if a.score > prev:
            detector_scores[a.detector] = a.score
            detector_raw_scores[a.detector] = float(a.raw_score if a.raw_score is not None else a.score)
        if a.signal not in signals:
            signals.append(a.signal)

    merged_start = min(a.window.start for a in ordered)
    merged_end = max(a.window.end for a in ordered)

    # Combine normalised scores: max detector score + diminishing agreement bonus per extra detector
    n_det = len(unique_detectors)
    combined_score = min(1.0, lead.score + multi_detector_bonus * (n_det - 1))
    combined_score = round(float(combined_score), 6)

    # Deduplicate attributions preserving highest-importance entries
    seen_features: set[str] = set()
    merged_attrs: list[Attribution] = []
    for a in ordered:
        for attr in a.attributions:
            if attr.feature not in seen_features:
                seen_features.add(attr.feature)
                merged_attrs.append(attr)
            if len(merged_attrs) >= 8:
                break
        if len(merged_attrs) >= 8:
            break

    # Union log_ids and metric_refs deterministically
    merged_log_ids: list[int] = []
    seen_logs: set[int] = set()
    for a in ordered:
        for lid in a.log_ids:
            if lid not in seen_logs:
                seen_logs.add(lid)
                merged_log_ids.append(lid)
            if len(merged_log_ids) >= 30:
                break
        if len(merged_log_ids) >= 30:
            break

    merged_refs: list[str] = []
    seen_refs: set[str] = set()
    for a in ordered:
        for ref in a.metric_refs:
            if ref not in seen_refs:
                seen_refs.add(ref)
                merged_refs.append(ref)

    det_list_str = ", ".join(unique_detectors)
    summary = (
        f"[{n_det} detectors: {det_list_str}] {lead.summary}"
        if n_det > 1
        else lead.summary
    )

    merged_meta: dict[str, Any] = {
        "detector_scores": detector_scores,
        "detector_raw_scores": detector_raw_scores,
        "signals": signals,
        "n_merged": len(ordered),
    }
    # Preserve key provenance fields such as drift_start or window_size
    for key in ("window_size", "drift_start", "session_id"):
        for a in ordered:
            if key in a.metadata and key not in merged_meta:
                merged_meta[key] = a.metadata[key]

    return Anomaly(
        anomaly_id="",
        dataset=lead.dataset,
        detector="ensemble" if n_det > 1 else lead.detector,
        detectors=unique_detectors,
        detector_version=lead.detector_version,
        scope=lead.scope,
        window=TimeWindow(start=merged_start, end=merged_end),
        score=combined_score,
        raw_score=lead.raw_score,
        threshold=0.5,
        signal=lead.signal if len(signals) == 1 else "multi_signal",
        summary=summary,
        attributions=merged_attrs,
        log_ids=merged_log_ids,
        metric_refs=merged_refs,
        metadata=merged_meta,
    )


def merge_and_rank_anomalies(
    anomalies: list[Anomaly],
    *,
    overlap_slack_seconds: float = 0.0,
    multi_detector_bonus: float = 0.08,
    min_score: float | None = None,
) -> list[Anomaly]:
    """Normalise per-detector scores, merge overlapping same-scope anomalies, and rank descending (D1.4.7)."""
    if not anomalies:
        return []

    normalised = normalise_detector_scores(anomalies)

    grouped: dict[tuple[str, str, str], list[Anomaly]] = defaultdict(list)
    for anom in normalised:
        grouped[(anom.dataset, anom.scope.type, anom.scope.id)].append(anom)

    merged_all: list[Anomaly] = []
    for group in grouped.values():
        group.sort(key=lambda a: (a.window.start, a.window.end))
        current_cluster: list[Anomaly] = [group[0]]
        cluster_end = group[0].window.end

        for anom in group[1:]:
            if anom.window.start.timestamp() <= cluster_end.timestamp() + overlap_slack_seconds:
                current_cluster.append(anom)
                if anom.window.end > cluster_end:
                    cluster_end = anom.window.end
            else:
                merged_all.append(_merge_cluster(current_cluster, multi_detector_bonus))
                current_cluster = [anom]
                cluster_end = anom.window.end

        merged_all.append(_merge_cluster(current_cluster, multi_detector_bonus))

    if min_score is not None:
        merged_all = [a for a in merged_all if a.score >= min_score]

    merged_all.sort(
        key=lambda a: (a.score, len(a.detectors), a.window.start.timestamp()),
        reverse=True,
    )
    return merged_all


class EnsembleRanker:
    """Stateful wrapper over `merge_and_rank_anomalies` for multi-detector pipelines."""

    def __init__(
        self,
        *,
        overlap_slack_seconds: float = 0.0,
        multi_detector_bonus: float = 0.08,
        min_score: float | None = None,
    ) -> None:
        self.overlap_slack_seconds = overlap_slack_seconds
        self.multi_detector_bonus = multi_detector_bonus
        self.min_score = min_score

    def rank(self, anomalies: list[Anomaly]) -> list[Anomaly]:
        return merge_and_rank_anomalies(
            anomalies,
            overlap_slack_seconds=self.overlap_slack_seconds,
            multi_detector_bonus=self.multi_detector_bonus,
            min_score=self.min_score,
        )
