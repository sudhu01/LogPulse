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
from logpulse.detect.predictor import (
    FailurePredictor,
    PredictionRunResult,
    build_causal_features,
    run_prediction_pipeline,
)
from logpulse.detect.rare import RareTemplate
from logpulse.detect.stats import EWMA, RobustZScore

__all__ = [
    "DetectionRunResult",
    "Detector",
    "EWMA",
    "EnsembleRanker",
    "FailurePredictor",
    "IForestWindow",
    "MarkovSequence",
    "PredictionRunResult",
    "RareTemplate",
    "RobustZScore",
    "ScoredItem",
    "build_causal_features",
    "merge_and_rank_anomalies",
    "normalise_detector_scores",
    "run_detection_pipeline",
    "run_prediction_pipeline",
]
