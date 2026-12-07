"""Anomaly detectors, SHAP explanations, and ensemble ranking (D1.4)."""

from logpulse.detect.base import Detector, ScoredItem
from logpulse.detect.ensemble import (
    EnsembleRanker,
    merge_and_rank_anomalies,
    normalise_detector_scores,
)
from logpulse.detect.iforest import IForestWindow
from logpulse.detect.markov import MarkovSequence
from logpulse.detect.pipeline import DetectionRunResult, run_detection_pipeline
from logpulse.detect.rare import RareTemplate
from logpulse.detect.stats import EWMA, RobustZScore

__all__ = [
    "DetectionRunResult",
    "Detector",
    "EWMA",
    "EnsembleRanker",
    "IForestWindow",
    "MarkovSequence",
    "RareTemplate",
    "RobustZScore",
    "ScoredItem",
    "merge_and_rank_anomalies",
    "normalise_detector_scores",
    "run_detection_pipeline",
]
