"""Day 1 findings report generator (D1.8.7 -> docs/findings/day1.md)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from logpulse.config import LogPulseConfig, get_config
from logpulse.tools import (
    ToolContext,
    dataset_overview,
    explain_anomaly,
    get_evidence,
    list_anomalies,
)


def build_investigation_prompt(dataset: str) -> str:
    """Fixed orchestrator prompt for `logpulse investigate --dataset <dataset>` (D1.8.7)."""
    ds = dataset.lower().strip()
    return (
        f"Investigate the '{ds}' dataset thoroughly for early warning signals and anomalies.\n"
        "1. Delegate to `explorer` to: call `dataset_overview`, inspect top ranked anomalies with "
        "`list_anomalies`, inspect evidence (`get_evidence`) and plain-language drivers "
        "(`explain_anomaly`), inspect entity context (`get_subgraph`) and key metrics/templates, "
        "and call `record_finding` for the 2-4 most significant, evidence-backed findings "
        "(each citing exact `anomaly_ids`, `log_ids`, `cited_values`, and `time_window`).\n"
        "2. Delegate to `verifier` to verify every newly recorded finding using `verify_finding` "
        "and `get_evidence`, persisting final `verified` or `rejected` verdicts.\n"
        "3. If any finding is rejected, either ask `explorer` to revise and re-verify or omit it.\n"
        "4. Return a clear executive summary citing every verified `finding_id`, affected scopes, "
        "time windows, key metrics/SHAP drivers, and sample `log_id`s."
    )


def render_day1_findings_report(
    *,
    datasets: tuple[str, ...] = ("bgl", "openstack"),
    orchestrator_summaries: dict[str, str] | None = None,
    config: LogPulseConfig | None = None,
    ctx: ToolContext | None = None,
    output_path: Path | None = None,
    top_anomalies_per_dataset: int = 5,
) -> Path:
    """Render `docs/findings/day1.md` combining verified findings, top anomalies, and evidence snippets."""
    cfg = config or get_config()
    context = ctx or ToolContext(config=cfg)
    out = output_path or (cfg.project_root / "docs" / "findings" / "day1.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    summaries = orchestrator_summaries or {}

    lines: list[str] = [
        "# LogPulse Day 1 Findings Report",
        "",
        f"_Generated UTC: {datetime.now(UTC).isoformat()}_",
        "",
    ]

    all_findings = context.evidence_store.list_findings()
    verified = [f for f in all_findings if f.status == "verified"]
    proposed = [f for f in all_findings if f.status == "proposed"]
    rejected = [f for f in all_findings if f.status == "rejected"]

    lines.extend(
        [
            "## Summary",
            "",
            f"- **Verified findings:** {len(verified)}",
            f"- **Proposed (pending) findings:** {len(proposed)}",
            f"- **Rejected findings:** {len(rejected)}",
            "",
        ]
    )

    for ds in datasets:
        ov = dataset_overview(ds, ctx=context)
        lines.append(f"## Dataset: `{ds}`")
        lines.append("")
        if ov.get("found"):
            tr = ov["time_range"]
            lines.extend(
                [
                    f"- **Lines:** {ov['line_count']:,}",
                    f"- **Time range:** `{tr['start']}` to `{tr['end']}`",
                    f"- **Templates:** {ov['template_count']:,} · **Anomalies:** {ov['anomaly_count']:,}",
                    f"- **Top services:** {', '.join(f'{s['service']} ({s['count']:,})' for s in ov['services'][:6])}",
                    "",
                ]
            )

        if ds in summaries and summaries[ds].strip():
            lines.extend(
                [
                    "### Agent Investigation Summary",
                    "",
                    summaries[ds].strip(),
                    "",
                ]
            )

        ds_findings = [f for f in verified if (f.dataset or "").lower() == ds]
        if ds_findings:
            lines.append("### Verified Findings")
            lines.append("")
            for f in ds_findings:
                lines.append(f"#### {f.finding_id}: {f.title} (`{f.severity}`)")
                lines.append("")
                lines.append(f.claim)
                lines.append("")
                lines.append(f"- **Anomalies:** {', '.join(f'`{a}`' for a in f.anomaly_ids) or 'none'}")
                lines.append(f"- **Log IDs:** {', '.join(str(lid) for lid in f.log_ids[:10]) or 'none'}")
                if f.time_window:
                    lines.append(
                        f"- **Window:** `{f.time_window.start.isoformat()}` to `{f.time_window.end.isoformat()}`"
                    )
                if f.verifier_notes:
                    lines.append(f"- **Verifier notes:** {f.verifier_notes}")
                lines.append("")

        top_resp = list_anomalies(ds, limit=top_anomalies_per_dataset, ctx=context)
        top_anoms: list[dict[str, Any]] = top_resp.get("anomalies", [])
        if top_anoms:
            lines.append("### Top Early-Warning Anomalies & Evidence")
            lines.append("")
            lines.append("| Anomaly ID | Scope | Window (UTC) | Detectors | Score | Signal |")
            lines.append("|---|---|---|---|---|---|")
            for a in top_anoms:
                scope_str = f"{a['scope']['type']}:{a['scope']['id']}"
                win_str = f"{a['window']['start']} -> {a['window']['end']}"
                dets = ", ".join(a["detectors"])
                lines.append(
                    f"| `{a['anomaly_id']}` | `{scope_str}` | `{win_str}` | {dets} | {a['score']:.3f} | `{a['signal']}` |"
                )
            lines.append("")

            for a in top_anoms[:3]:
                exp = explain_anomaly(a["anomaly_id"], ctx=context)
                ev = get_evidence(a["anomaly_id"], n_lines=3, ctx=context)
                lines.append(f"**{a['anomaly_id']}** — {exp.get('explanation', a['summary'])}")
                sample_logs = ev.get("sample_logs", [])
                if sample_logs:
                    lines.append("")
                    for lg in sample_logs[:3]:
                        lines.append(
                            f"- `event_id={lg['event_id']}` `{lg['ts']}` [{lg['service']}/{lg['level']}] `{lg['message']}`"
                        )
                lines.append("")

    out.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return out
