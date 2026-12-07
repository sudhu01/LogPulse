"""Findings tools: record_finding and verify_finding (D1.7.1)."""

from __future__ import annotations

from typing import Any, Literal

from logpulse.evidence.models import (
    CitedValue,
    Finding,
    MetricCitation,
    PredictionCitation,
    TimeWindow,
)
from logpulse.evidence.store import verify_finding as _store_verify_finding
from logpulse.tools.context import ToolContext, get_default_context
from logpulse.tools.guardrails import parse_time_range, sanitize_value

Severity = Literal["low", "medium", "high", "critical"]


def record_finding(
    agent: str,
    title: str,
    claim: str,
    severity: Severity = "medium",
    anomaly_ids: list[str] | None = None,
    log_ids: list[int] | None = None,
    dataset: str | None = None,
    cited_values: list[dict[str, Any]] | None = None,
    prediction_citations: list[dict[str, Any]] | None = None,
    metric_citations: list[dict[str, Any]] | None = None,
    time_window: Any = None,
    *,
    ctx: ToolContext | None = None,
) -> dict[str, Any]:
    """Persist a new proposed finding backed by anomaly_ids, log_ids, predictions, or metrics."""
    context = ctx or get_default_context()

    parsed_cited = [CitedValue.model_validate(cv) for cv in (cited_values or [])]
    parsed_preds = [
        PredictionCitation.model_validate(pc) for pc in (prediction_citations or [])
    ]
    parsed_metrics = [MetricCitation.model_validate(mc) for mc in (metric_citations or [])]
    tw: TimeWindow | None = None
    if time_window is not None:
        start_dt, end_dt = parse_time_range(time_window)
        if start_dt is not None and end_dt is not None:
            tw = TimeWindow(start=start_dt, end=end_dt)

    finding = Finding(
        agent=agent.strip() or "explorer",
        title=title.strip(),
        claim=claim.strip(),
        severity=severity,
        dataset=dataset.lower().strip() if dataset else None,
        anomaly_ids=[str(a).strip() for a in (anomaly_ids or []) if str(a).strip()],
        log_ids=[int(i) for i in (log_ids or [])],
        cited_values=parsed_cited,
        prediction_citations=parsed_preds,
        metric_citations=parsed_metrics,
        time_window=tw,
        status="proposed",
    )
    saved = context.evidence_store.add_finding(finding)
    return sanitize_value(
        {
            "finding_id": saved.finding_id,
            "status": saved.status,
            "agent": saved.agent,
            "title": saved.title,
            "severity": saved.severity,
            "dataset": saved.dataset,
            "anomaly_ids": saved.anomaly_ids,
            "log_ids": saved.log_ids,
            "prediction_citations": [c.model_dump(mode="json") for c in saved.prediction_citations],
            "metric_citations": [c.model_dump(mode="json") for c in saved.metric_citations],
        }
    )


def verify_finding(
    finding_id: str,
    decision: Literal["verified", "rejected"] | None = None,
    notes: str = "",
    time_slack_seconds: float = 0.0,
    *,
    ctx: ToolContext | None = None,
) -> dict[str, Any]:
    """Verify every citation and prose claim in `finding_id` against stored evidence (never touches labels).

    If `decision` is provided ('verified' or 'rejected'), persists the finding status.
    Attempting to mark an invalid finding as 'verified' is automatically downgraded to 'rejected'.
    """
    context = ctx or get_default_context()
    fid = finding_id.strip()
    store = context.evidence_store
    finding = store.get_finding(fid)

    with context.connection() as cur:
        events_lookup = context.lookup_events if context.has_view("events") else None
        result = _store_verify_finding(
            fid,
            store,
            events_lookup=events_lookup,
            con=cur,
            graph=context._graph,
            time_slack_seconds=time_slack_seconds,
        )

    final_status: str | None = finding.status if finding is not None else None
    final_notes = notes.strip()

    if finding is not None and decision is not None:
        if decision == "verified" and not result.valid:
            final_status = "rejected"
            auto_reason = "Automated citation check failed: " + "; ".join(result.issues)
            final_notes = f"{final_notes} ({auto_reason})" if final_notes else auto_reason
            store.update_finding_status(fid, "rejected", verifier_notes=final_notes)
        else:
            final_status = decision
            effective_notes = final_notes or result.summary
            store.update_finding_status(fid, decision, verifier_notes=effective_notes)
            final_notes = effective_notes

    payload: dict[str, Any] = {
        "finding_id": result.finding_id,
        "valid": result.valid,
        "status": final_status,
        "summary": result.summary,
        "issues": result.issues,
        "checks": [c.model_dump() for c in result.checks],
    }
    if finding is not None:
        payload["finding"] = {
            "title": finding.title,
            "claim": finding.claim,
            "severity": finding.severity,
            "dataset": finding.dataset,
            "anomaly_ids": finding.anomaly_ids,
            "log_ids": finding.log_ids,
            "verifier_notes": final_notes or finding.verifier_notes,
        }
    return sanitize_value(payload)
