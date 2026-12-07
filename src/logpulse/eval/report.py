"""Day 1 evaluation report generator (`artifacts/reports/eval_day1.md` + JSON) (D1.6.3-6.4)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from logpulse.config import LogPulseConfig, get_config
from logpulse.eval.labels import load_labeled_events
from logpulse.eval.metrics import (
    CategoryRecallRow,
    DetectorWindowMetrics,
    FatalBaselineStats,
    OpenStackRankingResult,
    compute_bgl_category_recall,
    evaluate_bgl_detectors,
    evaluate_openstack_ranking,
)
from logpulse.evidence.models import Anomaly
from logpulse.evidence.store import EvidenceStore


@dataclass
class Day1EvalReport:
    """Structured Day 1 evaluation results across BGL and OpenStack."""

    generated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    bgl_window_size: str = "5m"
    bgl_scope_type: str = "global"
    bgl_overall: list[DetectorWindowMetrics] = field(default_factory=list)
    bgl_by_month: list[DetectorWindowMetrics] = field(default_factory=list)
    bgl_fatal_baseline: FatalBaselineStats | None = None
    bgl_category_recall: list[CategoryRecallRow] = field(default_factory=list)
    openstack_rankings: list[OpenStackRankingResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "bgl_window_size": self.bgl_window_size,
            "bgl_scope_type": self.bgl_scope_type,
            "bgl_overall": [r.to_dict() for r in self.bgl_overall],
            "bgl_by_month": [r.to_dict() for r in self.bgl_by_month],
            "bgl_fatal_baseline": self.bgl_fatal_baseline.to_dict() if self.bgl_fatal_baseline else None,
            "bgl_category_recall": [r.to_dict() for r in self.bgl_category_recall],
            "openstack_rankings": [r.to_dict() for r in self.openstack_rankings],
        }


def _fmt_float(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val:.4f}"


def render_eval_markdown(report: Day1EvalReport) -> str:
    """Render `Day1EvalReport` as a clean Markdown report for `artifacts/reports/eval_day1.md`."""
    lines: list[str] = [
        "# LogPulse Day 1 Evaluation Report",
        "",
        f"Generated: `{report.generated_at}`",
        "",
    ]

    # 1. BGL FATAL baseline callout
    lines.append("## 1. BGL Window-Level Detection")
    lines.append("")
    if report.bgl_fatal_baseline is not None:
        fb = report.bgl_fatal_baseline
        lines.append(
            f"- **Window granularity:** `{report.bgl_window_size}` (`scope_type={report.bgl_scope_type}`)"
        )
        lines.append(
            f"- **Severity ≠ alert check:** `{fb.total_fatal_events:,}` `FATAL` lines total; "
            f"`{fb.non_alert_fatal_events:,}` are **non-alert** `FATAL` lines "
            f"(`{fb.alert_fatal_events:,}` are true alerts out of `{fb.total_alert_events:,}` alert lines)."
        )
        lines.append("")

    if report.bgl_overall:
        lines.append("### Overall detector comparison (including FATAL baseline)")
        lines.append("")
        lines.append(
            "| Detector | Period | Windows | Positive | Flagged | TP | FP | FN | Precision | Recall | F1 | PR-AUC |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for row in report.bgl_overall:
            lines.append(
                f"| `{row.detector}` | {row.period} | {row.n_windows} | {row.n_positive_windows} | "
                f"{row.n_flagged_windows} | {row.tp} | {row.fp} | {row.fn} | "
                f"{row.precision:.4f} | {row.recall:.4f} | {row.f1:.4f} | {_fmt_float(row.pr_auc)} |"
            )
        lines.append("")
    else:
        lines.append("_No BGL window evaluation rows available._")
        lines.append("")

    # 2. BGL Per-month breakdown
    if report.bgl_by_month:
        lines.append("### Per-month breakdown (June 2005 burst vs later months)")
        lines.append("")
        lines.append(
            "| Month | Detector | Windows | Positive | Flagged | Precision | Recall | F1 | PR-AUC |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for row in sorted(report.bgl_by_month, key=lambda r: (r.period, r.detector)):
            lines.append(
                f"| {row.period} | `{row.detector}` | {row.n_windows} | {row.n_positive_windows} | "
                f"{row.n_flagged_windows} | {row.precision:.4f} | {row.recall:.4f} | "
                f"{row.f1:.4f} | {_fmt_float(row.pr_auc)} |"
            )
        lines.append("")

    # 3. BGL Event-level recall by alert category
    lines.append("## 2. BGL Event-Level Recall by Alert Category")
    lines.append("")
    if report.bgl_category_recall:
        lines.append("| Detector | Alert Category | Alert Events | Recalled | Recall |")
        lines.append("|---|---|---:|---:|---:|")
        for row in sorted(
            report.bgl_category_recall,
            key=lambda r: (r.detector, -r.n_alert_events, r.category),
        ):
            lines.append(
                f"| `{row.detector}` | `{row.category}` | {row.n_alert_events:,} | "
                f"{row.n_recalled_events:,} | {row.recall:.4f} |"
            )
        lines.append("")
    else:
        lines.append("_No BGL alert-category recall rows available._")
        lines.append("")

    # 4. OpenStack instance ranking
    lines.append("## 3. OpenStack Instance Ranking Case Study")
    lines.append("")
    if report.openstack_rankings:
        lines.append(
            "| Detector | Instances | Positives | Recall@4 | Recall@5 | Recall@10 | Recall@20 | MRR | PR-AUC |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for r in report.openstack_rankings:
            lines.append(
                f"| `{r.detector}` | {r.n_instances} | {r.n_positives} | "
                f"{r.recall_at_4:.4f} | {r.recall_at_5:.4f} | {r.recall_at_10:.4f} | "
                f"{r.recall_at_20:.4f} | {r.mrr:.4f} | {_fmt_float(r.pr_auc)} |"
            )
        lines.append("")

        for r in report.openstack_rankings:
            if not r.positive_ranks:
                continue
            lines.append(f"### Positive instance ranks (`{r.detector}`)")
            lines.append("")
            lines.append("| Instance ID | Rank | Out of | Score |")
            lines.append("|---|---:|---:|---:|")
            for pr in r.positive_ranks:
                lines.append(
                    f"| `{pr['instance_id']}` | {pr['rank']} | {pr['total_instances']} | {pr['score']:.4f} |"
                )
            lines.append("")
    else:
        lines.append("_No OpenStack instance ranking results available._")
        lines.append("")

    return "\n".join(lines)


def generate_eval_report(
    *,
    config: LogPulseConfig | None = None,
    store: EvidenceStore | None = None,
    bgl_labeled_events: pl.DataFrame | None = None,
    bgl_scores_df: pl.DataFrame | None = None,
    bgl_anomalies: list[Anomaly] | None = None,
    openstack_labeled_events: pl.DataFrame | None = None,
    openstack_scores_df: pl.DataFrame | None = None,
    openstack_anomalies: list[Anomaly] | None = None,
    window_size: str = "5m",
    scope_type: str = "global",
    test_only: bool = False,
    write_files: bool = True,
) -> tuple[Day1EvalReport, Path | None]:
    """Run Day 1 evaluation over BGL and OpenStack and write `artifacts/reports/eval_day1.md`."""
    cfg = config or get_config()
    cfg.ensure_dirs()
    evidence_store = store or EvidenceStore(cfg.evidence_dir)

    report = Day1EvalReport(bgl_window_size=window_size, bgl_scope_type=scope_type)

    # --- BGL ---
    if bgl_labeled_events is None:
        bgl_labeled_events = load_labeled_events(
            "bgl",
            config=cfg,
            columns=["event_id", "dataset", "split", "ts", "level", "service", "rack", "host"],
        )
    if bgl_scores_df is None:
        p = cfg.evidence_dir / "detector_scores_bgl.parquet"
        if p.exists():
            bgl_scores_df = pl.read_parquet(p)
    if bgl_anomalies is None:
        bgl_anomalies = evidence_store.list_anomalies(dataset="bgl")

    if bgl_labeled_events is not None and not bgl_labeled_events.is_empty():
        overall, monthly, fatal_stats = evaluate_bgl_detectors(
            bgl_labeled_events,
            scores_df=bgl_scores_df,
            anomalies=bgl_anomalies,
            window_size=window_size,
            scope_type=scope_type,
            test_only=test_only,
        )
        report.bgl_overall = overall
        report.bgl_by_month = monthly
        report.bgl_fatal_baseline = fatal_stats
        report.bgl_category_recall = compute_bgl_category_recall(
            bgl_labeled_events,
            anomalies=bgl_anomalies or [],
            scores_df=bgl_scores_df,
            window_size=window_size,
        )

    # --- OpenStack ---
    if openstack_labeled_events is None:
        openstack_labeled_events = load_labeled_events(
            "openstack",
            config=cfg,
            columns=["event_id", "dataset", "split", "ts", "service", "instance_id"],
        )
    if openstack_scores_df is None:
        p = cfg.evidence_dir / "detector_scores_openstack.parquet"
        if p.exists():
            openstack_scores_df = pl.read_parquet(p)
    if openstack_anomalies is None:
        openstack_anomalies = evidence_store.list_anomalies(dataset="openstack")

    if openstack_labeled_events is not None and not openstack_labeled_events.is_empty():
        os_detectors: list[str] = ["markov_sequence"]
        if openstack_scores_df is not None and not openstack_scores_df.is_empty():
            for d in sorted(str(x) for x in openstack_scores_df["detector"].unique().to_list()):
                if d not in os_detectors:
                    os_detectors.append(d)
        if openstack_anomalies:
            os_detectors.append("ensemble")
        for det in os_detectors:
            ranking = evaluate_openstack_ranking(
                openstack_labeled_events,
                scores_df=openstack_scores_df,
                anomalies=openstack_anomalies,
                detector=det,
            )
            if ranking.n_instances > 0:
                report.openstack_rankings.append(ranking)

    md_path: Path | None = None
    if write_files:
        md_path = cfg.reports_dir / "eval_day1.md"
        md_path.write_text(render_eval_markdown(report), encoding="utf-8")
        json_path = cfg.reports_dir / "eval_day1.json"
        json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    return report, md_path
