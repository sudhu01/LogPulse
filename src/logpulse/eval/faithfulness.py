"""Offline deterministic faithfulness evaluator over findings and agent trajectories.

Evaluates both structured `Finding` records (citations + prose) and `AgentEvent` text/done
responses in `runs/<run_id>/trajectory.jsonl` against `EvidenceStore`, DuckDB (`events`,
`templates`, `window_metrics`, `predictions`), and optionally the knowledge graph (`graph.pkl`).

Never reads ground-truth labels (`labels.parquet`).
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import networkx as nx

from logpulse.agents.events import AgentEvent
from logpulse.agents.trajectory import load_trajectory
from logpulse.config import LogPulseConfig, get_config
from logpulse.evidence.grounding import (
    ProseGroundingResult,
    audit_prose_grounding,
    extract_prose_entities,
)
from logpulse.evidence.models import Finding, TimeWindow
from logpulse.evidence.store import EvidenceStore, verify_finding
from logpulse.store.duck import connect


@dataclass
class SegmentFaithfulnessResult:
    """Faithfulness audit for one text segment (finding prose, trajectory text, or done result)."""

    source_id: str
    source_type: str  # "finding" | "trajectory_text" | "trajectory_done"
    agent: str
    dataset: str | None
    valid: bool
    grounding_score: float
    n_checks: int
    n_passed: int
    n_failed: int
    extracted_counts: dict[str, int] = field(default_factory=dict)
    checks: list[dict[str, Any]] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "source_type": self.source_type,
            "agent": self.agent,
            "dataset": self.dataset,
            "valid": self.valid,
            "grounding_score": round(self.grounding_score, 4),
            "n_checks": self.n_checks,
            "n_passed": self.n_passed,
            "n_failed": self.n_failed,
            "extracted_counts": self.extracted_counts,
            "checks": self.checks,
            "issues": self.issues,
        }


@dataclass
class FindingFaithfulnessRow:
    """Full deterministic faithfulness evaluation of one `Finding`."""

    finding_id: str
    agent: str
    title: str
    dataset: str | None
    stored_status: str
    valid: bool
    grounding_score: float
    n_checks: int
    n_passed: int
    n_failed: int
    checks: list[dict[str, Any]] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "agent": self.agent,
            "title": self.title,
            "dataset": self.dataset,
            "stored_status": self.stored_status,
            "valid": self.valid,
            "grounding_score": round(self.grounding_score, 4),
            "n_checks": self.n_checks,
            "n_passed": self.n_passed,
            "n_failed": self.n_failed,
            "checks": self.checks,
            "issues": self.issues,
        }


@dataclass
class TrajectoryFaithfulnessRow:
    """Deterministic faithfulness evaluation of one agent trajectory (`trajectory.jsonl`)."""

    run_id: str
    prompt: str
    dataset: str | None
    is_stub: bool
    n_segments: int
    valid: bool
    grounding_score: float
    n_checks: int
    n_passed: int
    n_failed: int
    segments: list[SegmentFaithfulnessResult] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "prompt": self.prompt,
            "dataset": self.dataset,
            "is_stub": self.is_stub,
            "n_segments": self.n_segments,
            "valid": self.valid,
            "grounding_score": round(self.grounding_score, 4),
            "n_checks": self.n_checks,
            "n_passed": self.n_passed,
            "n_failed": self.n_failed,
            "segments": [s.to_dict() for s in self.segments],
            "issues": self.issues,
        }


@dataclass
class FaithfulnessEvalReport:
    """Aggregate deterministic faithfulness report across findings and trajectories."""

    generated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    n_findings: int = 0
    n_findings_valid: int = 0
    finding_pass_rate: float | None = None
    mean_finding_grounding_score: float | None = None
    n_trajectories: int = 0
    n_trajectories_valid: int = 0
    n_stub_trajectories: int = 0
    trajectory_pass_rate: float | None = None
    mean_trajectory_grounding_score: float | None = None
    overall_checks: int = 0
    overall_passed: int = 0
    overall_faithfulness_score: float | None = None
    by_category: dict[str, dict[str, Any]] = field(default_factory=dict)
    finding_rows: list[FindingFaithfulnessRow] = field(default_factory=list)
    trajectory_rows: list[TrajectoryFaithfulnessRow] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "n_findings": self.n_findings,
            "n_findings_valid": self.n_findings_valid,
            "finding_pass_rate": round(self.finding_pass_rate, 4) if self.finding_pass_rate is not None else None,
            "mean_finding_grounding_score": (
                round(self.mean_finding_grounding_score, 4)
                if self.mean_finding_grounding_score is not None
                else None
            ),
            "n_trajectories": self.n_trajectories,
            "n_trajectories_valid": self.n_trajectories_valid,
            "n_stub_trajectories": self.n_stub_trajectories,
            "trajectory_pass_rate": (
                round(self.trajectory_pass_rate, 4) if self.trajectory_pass_rate is not None else None
            ),
            "mean_trajectory_grounding_score": (
                round(self.mean_trajectory_grounding_score, 4)
                if self.mean_trajectory_grounding_score is not None
                else None
            ),
            "overall_checks": self.overall_checks,
            "overall_passed": self.overall_passed,
            "overall_faithfulness_score": (
                round(self.overall_faithfulness_score, 4)
                if self.overall_faithfulness_score is not None
                else None
            ),
            "by_category": self.by_category,
            "finding_rows": [r.to_dict() for r in self.finding_rows],
            "trajectory_rows": [r.to_dict() for r in self.trajectory_rows],
        }


def _extracted_counts(res: ProseGroundingResult) -> dict[str, int]:
    e = res.extracted
    return {
        "anomaly_ids": len(e.anomaly_ids),
        "finding_ids": len(e.finding_ids),
        "template_ids": len(e.template_ids),
        "event_ids": len(e.event_ids),
        "racks": len(e.racks),
        "hosts": len(e.hosts),
        "instances": len(e.instances),
        "services": len(e.services),
        "timestamps": len(e.timestamps),
    }


def _classify_check_name(name: str) -> str:
    if name in ("has_citations", "anomalies_exist", "logs_exist", "cited_values_match", "time_ranges_overlap", "finding_exists"):
        return "structured_citation"
    if name == "prediction_citations_match":
        return "prediction_citation"
    if name == "metric_citations_match":
        return "metric_citation"
    if name.startswith("prose_timestamps"):
        return "timestamp_range"
    if name in ("prose_anomaly_scope_matches", "prose_entity_template_relations"):
        return "relational"
    if name.startswith("prose_"):
        return "entity_existence"
    if name.startswith("sql_negative"):
        return "sql_negative_claim"
    if name.startswith("sql_"):
        return "sql_quantitative_claim"
    return "other"


def _make_duckdb_events_lookup(
    con: duckdb.DuckDBPyConnection | None,
) -> Any:
    if con is None:
        return None
    has_ev = bool(
        con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_name = 'events'"
        ).fetchall()
    )
    if not has_ev:
        return None

    def _lookup(event_ids: list[int], dataset: str | None = None) -> dict[int, dict[str, Any]]:
        if not event_ids:
            return {}
        marks = ", ".join("?" * len(event_ids))
        where = f"event_id IN ({marks})"
        params: list[Any] = [int(i) for i in event_ids]
        if dataset is not None:
            where += " AND dataset = ?"
            params.append(dataset)
        rows = con.execute(
            f"SELECT event_id, dataset, ts, service, host, level, template_id FROM events WHERE {where}",
            params,
        ).fetchall()
        return {
            int(r[0]): {
                "event_id": int(r[0]),
                "dataset": r[1],
                "ts": r[2],
                "service": r[3],
                "host": r[4],
                "level": r[5],
                "template_id": r[6],
            }
            for r in rows
        }

    return _lookup


def evaluate_text_faithfulness(
    text: str,
    *,
    store: EvidenceStore | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
    graph: nx.MultiDiGraph | None = None,
    dataset: str | None = None,
    reference_window: TimeWindow | None = None,
    source_id: str = "",
    source_type: str = "trajectory_text",
    agent: str = "orchestrator",
) -> SegmentFaithfulnessResult:
    """Evaluate one free-text LLM output against stored evidence, DuckDB, and graph."""
    res = audit_prose_grounding(
        text,
        store=store,
        con=con,
        graph=graph,
        events_lookup=_make_duckdb_events_lookup(con),
        dataset=dataset,
        reference_window=reference_window,
    )
    n_checks = len(res.checks)
    n_passed = sum(1 for c in res.checks if c.passed)
    n_failed = n_checks - n_passed
    return SegmentFaithfulnessResult(
        source_id=source_id,
        source_type=source_type,
        agent=agent,
        dataset=res.dataset,
        valid=res.valid,
        grounding_score=res.grounding_score,
        n_checks=n_checks,
        n_passed=n_passed,
        n_failed=n_failed,
        extracted_counts=_extracted_counts(res),
        checks=[c.model_dump(mode="json") for c in res.checks],
        issues=list(res.issues),
    )


def evaluate_finding_faithfulness(
    finding: Finding | str,
    *,
    store: EvidenceStore,
    con: duckdb.DuckDBPyConnection | None = None,
    graph: nx.MultiDiGraph | None = None,
    time_slack_seconds: float = 0.0,
) -> FindingFaithfulnessRow:
    """Evaluate one `Finding` (structured citations + prediction/metric citations + prose grounding)."""
    f_obj = store.get_finding(finding) if isinstance(finding, str) else finding
    if f_obj is None:
        return FindingFaithfulnessRow(
            finding_id=str(finding),
            agent="unknown",
            title="",
            dataset=None,
            stored_status="missing",
            valid=False,
            grounding_score=0.0,
            n_checks=1,
            n_passed=0,
            n_failed=1,
            checks=[
                {
                    "name": "finding_exists",
                    "category": "structured_citation",
                    "passed": False,
                    "detail": f"Finding {finding} does not exist in store.",
                }
            ],
            issues=[f"Finding {finding} does not exist in store."],
        )

    vres = verify_finding(
        f_obj,
        store,
        events_lookup=_make_duckdb_events_lookup(con),
        con=con,
        graph=graph,
        check_prose=True,
        time_slack_seconds=time_slack_seconds,
    )
    n_checks = len(vres.checks)
    n_passed = sum(1 for c in vres.checks if c.passed)
    n_failed = n_checks - n_passed
    score = (n_passed / n_checks) if n_checks > 0 else 1.0
    check_dicts = [
        {
            "name": c.name,
            "category": _classify_check_name(c.name),
            "passed": c.passed,
            "detail": c.detail,
        }
        for c in vres.checks
    ]
    return FindingFaithfulnessRow(
        finding_id=f_obj.finding_id,
        agent=f_obj.agent,
        title=f_obj.title,
        dataset=f_obj.dataset,
        stored_status=f_obj.status,
        valid=vres.valid,
        grounding_score=score,
        n_checks=n_checks,
        n_passed=n_passed,
        n_failed=n_failed,
        checks=check_dicts,
        issues=list(vres.issues),
    )


def _infer_window_from_prompt_and_text(
    prompt: str,
    text: str,
    store: EvidenceStore | None,
) -> TimeWindow | None:
    """Derive a UTC TimeWindow context from the user prompt or primary anomaly cited."""
    prompt_ext = extract_prose_entities(prompt)
    if prompt_ext.inferred_windows:
        return TimeWindow(
            start=min(w.start for w in prompt_ext.inferred_windows),
            end=max(w.end for w in prompt_ext.inferred_windows),
        )
    if store is not None:
        # Prefer anomalies explicitly named in the prompt, else first anomaly in text
        for aid in (*prompt_ext.anomaly_ids, *extract_prose_entities(text).anomaly_ids):
            anom = store.get_anomaly(aid)
            if anom is not None:
                return anom.window
    return None


def evaluate_trajectory_faithfulness(
    trajectory: Path | str | list[AgentEvent],
    *,
    store: EvidenceStore | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
    graph: nx.MultiDiGraph | None = None,
    dataset: str | None = None,
    include_intermediate_text: bool = False,
) -> TrajectoryFaithfulnessRow:
    """Evaluate `AgentEvent(type='text' | 'done')` outputs from a trajectory file or event list."""
    events = load_trajectory(trajectory) if isinstance(trajectory, (Path, str)) else list(trajectory)

    run_id = events[0].run_id if events else (Path(trajectory).parent.name if isinstance(trajectory, (Path, str)) else "unknown")
    prompt = ""
    is_stub = False
    text_events: list[AgentEvent] = []
    done_event: AgentEvent | None = None

    for ev in events:
        if ev.type == "run_started" and ev.prompt:
            prompt = ev.prompt
        elif ev.type == "tool_call" and ev.tool_name and "stub_" in ev.tool_name:
            is_stub = True
        elif ev.type == "text" and ev.text and ev.text.strip():
            text_events.append(ev)
        elif ev.type == "done":
            done_event = ev

    # Build list of (source_id, source_type, agent, text) segments to evaluate
    targets: list[tuple[str, str, str, str]] = []
    done_text = (done_event.result or "").strip() if done_event is not None else ""

    if include_intermediate_text:
        for idx, ev in enumerate(text_events):
            txt = (ev.text or "").strip()
            if not txt:
                continue
            if done_text and txt == done_text:
                continue
            targets.append((f"{run_id}:text:{idx}", "trajectory_text", ev.agent, txt))

    if done_text:
        targets.append((f"{run_id}:done", "trajectory_done", "orchestrator", done_text))
    elif text_events:
        # Fallback to final orchestrator text block (or last text block)
        orch_texts = [ev for ev in text_events if ev.agent == "orchestrator"]
        last_ev = orch_texts[-1] if orch_texts else text_events[-1]
        if not include_intermediate_text:
            targets.append((f"{run_id}:text:final", "trajectory_text", last_ev.agent, (last_ev.text or "").strip()))

    # Infer dataset from prompt if not provided
    inferred_ds = dataset
    if inferred_ds is None and prompt:
        prompt_ext = extract_prose_entities(prompt)
        if prompt_ext.anomaly_ids and store is not None:
            anom = store.get_anomaly(prompt_ext.anomaly_ids[0])
            if anom is not None:
                inferred_ds = anom.dataset
        if inferred_ds is None:
            plower = prompt.lower()
            if "bgl" in plower and "openstack" not in plower:
                inferred_ds = "bgl"
            elif "openstack" in plower and "bgl" not in plower:
                inferred_ds = "openstack"

    segments: list[SegmentFaithfulnessResult] = []
    all_issues: list[str] = []
    for sid, stype, agent, txt in targets:
        ref_win = _infer_window_from_prompt_and_text(prompt, txt, store)
        seg = evaluate_text_faithfulness(
            txt,
            store=store,
            con=con,
            graph=graph,
            dataset=inferred_ds,
            reference_window=ref_win,
            source_id=sid,
            source_type=stype,
            agent=agent,
        )
        if inferred_ds is None and seg.dataset is not None:
            inferred_ds = seg.dataset
        segments.append(seg)
        all_issues.extend(seg.issues)

    n_checks = sum(s.n_checks for s in segments)
    n_passed = sum(s.n_passed for s in segments)
    n_failed = n_checks - n_passed
    score = (n_passed / n_checks) if n_checks > 0 else 1.0

    return TrajectoryFaithfulnessRow(
        run_id=run_id,
        prompt=prompt,
        dataset=inferred_ds,
        is_stub=is_stub,
        n_segments=len(segments),
        valid=len(all_issues) == 0,
        grounding_score=score,
        n_checks=n_checks,
        n_passed=n_passed,
        n_failed=n_failed,
        segments=segments,
        issues=all_issues,
    )


def render_faithfulness_markdown(report: FaithfulnessEvalReport) -> str:
    """Render `FaithfulnessEvalReport` as Markdown for `artifacts/reports/eval_faithfulness.md`."""
    def _pct(val: float | None) -> str:
        return f"{val:.1%}" if val is not None else "n/a"

    lines: list[str] = [
        "# LogPulse Deterministic Faithfulness Evaluation Report",
        "",
        f"Generated: `{report.generated_at}`",
        "",
        "## Summary",
        "",
        f"- **Overall faithfulness check pass rate:** {_pct(report.overall_faithfulness_score)} "
        f"({report.overall_passed}/{report.overall_checks} checks passed)",
        f"- **Findings evaluated:** {report.n_findings} "
        f"(valid: {report.n_findings_valid}, pass rate: {_pct(report.finding_pass_rate)}, "
        f"mean grounding score: {_pct(report.mean_finding_grounding_score)})",
        f"- **Trajectories evaluated (non-stub):** {report.n_trajectories} "
        f"(valid: {report.n_trajectories_valid}, pass rate: {_pct(report.trajectory_pass_rate)}, "
        f"mean grounding score: {_pct(report.mean_trajectory_grounding_score)}; "
        f"stub runs excluded from aggregates: {report.n_stub_trajectories})",
        "",
    ]

    if report.by_category:
        lines.extend(
            [
                "## Check Pass Rate by Category",
                "",
                "| Category | Passed | Total | Pass Rate |",
                "|---|---:|---:|---:|",
            ]
        )
        for cat, stats in sorted(report.by_category.items()):
            lines.append(
                f"| `{cat}` | {stats['passed']} | {stats['total']} | {stats['pass_rate']:.1%} |"
            )
        lines.append("")

    if report.finding_rows:
        lines.extend(
            [
                "## Findings Grounding Audit",
                "",
                "| Finding | Agent | Dataset | Stored Status | Grounded | Checks | Score | Issues |",
                "|---|---|---|---|---|---:|---:|---|",
            ]
        )
        for r in report.finding_rows:
            issue_str = "; ".join(r.issues[:2]) if r.issues else "none"
            lines.append(
                f"| `{r.finding_id}` | {r.agent} | `{r.dataset or 'n/a'}` | `{r.stored_status}` | "
                f"{'PASS' if r.valid else 'FAIL'} | {r.n_passed}/{r.n_checks} | "
                f"{r.grounding_score:.1%} | {issue_str} |"
            )
        lines.append("")

    if report.trajectory_rows:
        lines.extend(
            [
                "## Trajectory Grounding Audit",
                "",
                "| Run ID | Dataset | Stub | Grounded | Checks | Score | Prompt | Issues |",
                "|---|---|---|---|---:|---:|---|---|",
            ]
        )
        for r in report.trajectory_rows:
            prompt_short = r.prompt.replace("\n", " ")[:60] + ("..." if len(r.prompt) > 60 else "")
            issue_str = "; ".join(r.issues[:2]) if r.issues else "none"
            lines.append(
                f"| `{r.run_id}` | `{r.dataset or 'n/a'}` | {'yes' if r.is_stub else 'no'} | "
                f"{'PASS' if r.valid else 'FAIL'} | {r.n_passed}/{r.n_checks} | "
                f"{r.grounding_score:.1%} | {prompt_short} | {issue_str} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def generate_faithfulness_eval_report(
    *,
    config: LogPulseConfig | None = None,
    store: EvidenceStore | None = None,
    con: duckdb.DuckDBPyConnection | None = None,
    graph: nx.MultiDiGraph | None = None,
    runs_dir: Path | None = None,
    include_intermediate_text: bool = False,
    write_files: bool = True,
) -> tuple[FaithfulnessEvalReport, Path | None]:
    """Run deterministic faithfulness evaluation across all stored findings and trajectories."""
    cfg = config or get_config()
    cfg.ensure_dirs()
    evidence_store = store or EvidenceStore(cfg.evidence_dir)

    owns_con = con is None
    db_con = con if con is not None else connect(cfg)

    try:
        finding_rows = [
            evaluate_finding_faithfulness(f, store=evidence_store, con=db_con, graph=graph)
            for f in evidence_store.list_findings()
        ]

        rdir = runs_dir or cfg.runs_dir
        traj_paths = sorted(rdir.glob("*/trajectory.jsonl")) if rdir.exists() else []
        trajectory_rows = [
            evaluate_trajectory_faithfulness(
                p,
                store=evidence_store,
                con=db_con,
                graph=graph,
                include_intermediate_text=include_intermediate_text,
            )
            for p in traj_paths
        ]
    finally:
        if owns_con:
            db_con.close()

    # Aggregate statistics (exclude stub test runs from non-stub aggregate metrics)
    real_trajs = [r for r in trajectory_rows if not r.is_stub]
    stub_trajs = [r for r in trajectory_rows if r.is_stub]

    cat_totals: dict[str, dict[str, int]] = defaultdict(lambda: {"passed": 0, "total": 0})
    overall_checks = 0
    overall_passed = 0

    for fr in finding_rows:
        for ch in fr.checks:
            cat = str(ch.get("category") or _classify_check_name(str(ch.get("name", ""))))
            cat_totals[cat]["total"] += 1
            overall_checks += 1
            if ch.get("passed"):
                cat_totals[cat]["passed"] += 1
                overall_passed += 1

    for tr in real_trajs:
        for seg in tr.segments:
            for ch in seg.checks:
                cat = str(ch.get("category") or _classify_check_name(str(ch.get("name", ""))))
                cat_totals[cat]["total"] += 1
                overall_checks += 1
                if ch.get("passed"):
                    cat_totals[cat]["passed"] += 1
                    overall_passed += 1

    by_category = {
        cat: {
            "passed": stats["passed"],
            "total": stats["total"],
            "pass_rate": round(stats["passed"] / stats["total"], 4) if stats["total"] > 0 else 1.0,
        }
        for cat, stats in sorted(cat_totals.items())
    }

    n_findings = len(finding_rows)
    n_findings_valid = sum(1 for r in finding_rows if r.valid)
    n_trajs = len(real_trajs)
    n_trajs_valid = sum(1 for r in real_trajs if r.valid)

    report = FaithfulnessEvalReport(
        n_findings=n_findings,
        n_findings_valid=n_findings_valid,
        finding_pass_rate=(n_findings_valid / n_findings) if n_findings > 0 else None,
        mean_finding_grounding_score=(
            sum(r.grounding_score for r in finding_rows) / n_findings if n_findings > 0 else None
        ),
        n_trajectories=n_trajs,
        n_trajectories_valid=n_trajs_valid,
        n_stub_trajectories=len(stub_trajs),
        trajectory_pass_rate=(n_trajs_valid / n_trajs) if n_trajs > 0 else None,
        mean_trajectory_grounding_score=(
            sum(r.grounding_score for r in real_trajs) / n_trajs if n_trajs > 0 else None
        ),
        overall_checks=overall_checks,
        overall_passed=overall_passed,
        overall_faithfulness_score=(overall_passed / overall_checks) if overall_checks > 0 else None,
        by_category=by_category,
        finding_rows=finding_rows,
        trajectory_rows=trajectory_rows,
    )

    md_path: Path | None = None
    if write_files:
        md_path = cfg.reports_dir / "eval_faithfulness.md"
        md_path.write_text(render_faithfulness_markdown(report), encoding="utf-8")
        json_path = cfg.reports_dir / "eval_faithfulness.json"
        json_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")

    return report, md_path
