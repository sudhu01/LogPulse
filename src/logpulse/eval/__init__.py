"""Evaluation module (the ONLY package allowed to read ground-truth labels, D1.6.3-6.4)."""

from logpulse.eval.faithfulness import (
    FaithfulnessEvalReport,
    FindingFaithfulnessRow,
    SegmentFaithfulnessResult,
    TrajectoryFaithfulnessRow,
    evaluate_finding_faithfulness,
    evaluate_text_faithfulness,
    evaluate_trajectory_faithfulness,
    generate_faithfulness_eval_report,
    render_faithfulness_markdown,
)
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
from logpulse.eval.predictor import (
    PredictorEvalReport,
    PredictorEvalRow,
    evaluate_failure_predictor,
    generate_predictor_eval_report,
    render_predictor_eval_markdown,
)
from logpulse.eval.report import Day1EvalReport, generate_eval_report, render_eval_markdown

__all__ = [
    "CategoryRecallRow",
    "Day1EvalReport",
    "DetectorWindowMetrics",
    "FaithfulnessEvalReport",
    "FatalBaselineStats",
    "FindingFaithfulnessRow",
    "OpenStackRankingResult",
    "PredictorEvalReport",
    "PredictorEvalRow",
    "SegmentFaithfulnessResult",
    "TrajectoryFaithfulnessRow",
    "compute_bgl_category_recall",
    "compute_fatal_baseline",
    "compute_window_metrics",
    "evaluate_bgl_detectors",
    "evaluate_failure_predictor",
    "evaluate_finding_faithfulness",
    "evaluate_openstack_ranking",
    "evaluate_text_faithfulness",
    "evaluate_trajectory_faithfulness",
    "generate_eval_report",
    "generate_faithfulness_eval_report",
    "generate_predictor_eval_report",
    "render_eval_markdown",
    "render_faithfulness_markdown",
    "render_predictor_eval_markdown",
]
