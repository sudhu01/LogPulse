"""Evaluation module (the ONLY package allowed to read ground-truth labels, D1.6.3-6.4)."""

from logpulse.eval.metrics import (
    CategoryRecallRow,
    DetectorWindowMetrics,
    FatalBaselineStats,
    OpenStackRankingResult,
    compute_bgl_category_recall,
    compute_fatal_baseline,
    compute_window_metrics,
    evaluate_bgl_detectors,
    evaluate_openstack_ranking,
)
from logpulse.eval.report import Day1EvalReport, generate_eval_report, render_eval_markdown

__all__ = [
    "CategoryRecallRow",
    "Day1EvalReport",
    "DetectorWindowMetrics",
    "FatalBaselineStats",
    "OpenStackRankingResult",
    "compute_bgl_category_recall",
    "compute_fatal_baseline",
    "compute_window_metrics",
    "evaluate_bgl_detectors",
    "evaluate_openstack_ranking",
    "generate_eval_report",
    "render_eval_markdown",
]
