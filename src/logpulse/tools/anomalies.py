"""Anomaly evidence & SHAP explanation tools: list_anomalies, get_evidence, explain_anomaly (D1.7.1)."""

from __future__ import annotations

from typing import Any

from logpulse.evidence.models import Anomaly, TimeWindow
from logpulse.explain.shap_explain import parse_template_id_from_feature
from logpulse.store.duck import events_by_id, fetch_dicts
from logpulse.tools.context import ToolContext, get_default_context
from logpulse.tools.guardrails import (
    DEFAULT_LIMIT,
    MAX_MESSAGE_CHARS,
    clamp_limit,
    parse_time_range,
    sanitize_value,
    to_iso,
    truncate_text,
)

_KNOWN_SCOPE_TYPES = frozenset(
    {"global", "service", "rack", "midplane", "nodecard", "host", "node", "instance"}
)


def _parse_scope_filter(scope: Any) -> tuple[str | None, str | None]:
    """Accept scope as None, {'type': ..., 'id': ...}, 'rack:R23', 'rack', or 'R23'."""
    if scope is None:
        return None, None
    if isinstance(scope, dict):
        st = scope.get("type")
        sid = scope.get("id")
        return (str(st).lower().strip() if st else None, str(sid).strip() if sid else None)
    s = str(scope).strip()
    if not s:
        return None, None
    if ":" in s:
        left, right = s.split(":", 1)
        if left.lower() in _KNOWN_SCOPE_TYPES:
            return left.lower(), right.strip() or None
    if s.lower() in _KNOWN_SCOPE_TYPES:
        return s.lower(), None
    return None, s


def _summarize_anomaly(anom: Anomaly) -> dict[str, Any]:
    return {
        "anomaly_id": anom.anomaly_id,
        "dataset": anom.dataset,
        "detector": anom.detector,
        "detectors": list(anom.detectors),
        "scope": {"type": anom.scope.type, "id": anom.scope.id},
        "window": {"start": to_iso(anom.window.start), "end": to_iso(anom.window.end)},
        "score": round(float(anom.score), 6),
        "threshold": round(float(anom.threshold), 6),
        "signal": anom.signal,
        "summary": truncate_text(anom.summary, MAX_MESSAGE_CHARS),
        "n_attributions": len(anom.attributions),
        "n_log_ids": len(anom.log_ids),
    }


def list_anomalies(
    dataset: str,
    detector: str | None = None,
    min_score: float | None = None,
    scope: str | dict[str, str] | None = None,
    time_range: Any = None,
    limit: int = DEFAULT_LIMIT,
    *,
    ctx: ToolContext | None = None,
) -> dict[str, Any]:
    """Return ranked anomaly summaries filtered by dataset, detector, min_score, scope, and time_range."""
    context = ctx or get_default_context()
    ds = dataset.lower().strip()
    eff_limit = clamp_limit(limit)
    scope_type, scope_id = _parse_scope_filter(scope)

    start_dt, end_dt = parse_time_range(time_range)
    tw: TimeWindow | None = None
    if start_dt is not None and end_dt is not None:
        tw = TimeWindow(start=start_dt, end=end_dt)

    anoms = context.evidence_store.list_anomalies(
        dataset=ds,
        detector=detector,
        min_score=min_score,
        scope_type=scope_type,
        scope_id=scope_id,
        time_window=tw,
        limit=None,
    )
    # Handle one-sided time_range bounds if only start or end was supplied
    if tw is None and (start_dt is not None or end_dt is not None):
        filtered: list[Anomaly] = []
        for a in anoms:
            if start_dt is not None and a.window.end < start_dt:
                continue
            if end_dt is not None and a.window.start > end_dt:
                continue
            filtered.append(a)
        anoms = filtered

    total_matching = len(anoms)
    selected = anoms[:eff_limit]
    return sanitize_value(
        {
            "dataset": ds,
            "total_matching": total_matching,
            "count": len(selected),
            "limit": eff_limit,
            "anomalies": [_summarize_anomaly(a) for a in selected],
        }
    )


def get_evidence(
    anomaly_id: str,
    n_lines: int = 10,
    *,
    ctx: ToolContext | None = None,
) -> dict[str, Any]:
    """Return the full evidence object for `anomaly_id` plus up to `n_lines` sample log lines."""
    context = ctx or get_default_context()
    anom = context.evidence_store.get_anomaly(anomaly_id.strip())
    if anom is None:
        return {"found": False, "anomaly_id": anomaly_id, "error": f"Anomaly {anomaly_id!r} not found"}

    eff_n = clamp_limit(n_lines, default=10, cap=100, minimum=0)
    sample_logs: list[dict[str, Any]] = []
    if eff_n > 0 and anom.log_ids and context.has_view("events"):
        with context.connection() as cur:
            rows = events_by_id(cur, anom.dataset, anom.log_ids[:eff_n])
        sample_logs = [
            {
                "event_id": int(r["event_id"]),
                "ts": to_iso(r["ts"]),
                "service": r["service"],
                "host": r["host"],
                "level": r["level"],
                "template_id": int(r["template_id"]) if r["template_id"] is not None else None,
                "message": truncate_text(r["message"], MAX_MESSAGE_CHARS),
            }
            for r in rows
        ]

    anom_dict = anom.model_dump(mode="json")
    anom_dict["summary"] = truncate_text(anom_dict.get("summary"), 400)
    return sanitize_value(
        {
            "found": True,
            "anomaly": anom_dict,
            "sample_logs": sample_logs,
        }
    )


def _lookup_template_info(
    context: ToolContext, dataset: str, template_ids: set[int]
) -> dict[int, dict[str, Any]]:
    if not template_ids or not context.has_view("templates"):
        return {}
    with context.connection() as cur:
        ids = sorted(template_ids)
        marks = ", ".join("?" * len(ids))
        rows = fetch_dicts(
            cur,
            f"SELECT template_id, template, event_class, count FROM templates "
            f"WHERE dataset = ? AND template_id IN ({marks})",
            [dataset, *ids],
        )
        return {int(r["template_id"]): r for r in rows}


def explain_anomaly(
    anomaly_id: str,
    *,
    ctx: ToolContext | None = None,
) -> dict[str, Any]:
    """Explain an anomaly's top SHAP / statistical / sequence attributions in plain words."""
    context = ctx or get_default_context()
    anom = context.evidence_store.get_anomaly(anomaly_id.strip())
    if anom is None:
        return {"found": False, "anomaly_id": anomaly_id, "error": f"Anomaly {anomaly_id!r} not found"}

    tids: set[int] = set()
    for attr in anom.attributions:
        tid = attr.template_id if attr.template_id is not None else parse_template_id_from_feature(attr.feature)
        if tid is not None and tid >= 0:
            tids.add(int(tid))
    tpl_map = _lookup_template_info(context, anom.dataset, tids)

    drivers: list[dict[str, Any]] = []
    plain_lines: list[str] = []

    # Sort attributions: SHAP-bearing features first by |shap| descending, then preserve order
    sorted_attrs = sorted(
        anom.attributions,
        key=lambda a: (0 if a.shap is not None else 1, -abs(a.shap) if a.shap is not None else 0.0),
    )

    for attr in sorted_attrs[:10]:
        tid = attr.template_id if attr.template_id is not None else parse_template_id_from_feature(attr.feature)
        tpl_info = tpl_map.get(int(tid)) if tid is not None else None
        tpl_text = truncate_text(tpl_info["template"], MAX_MESSAGE_CHARS) if tpl_info else None
        ev_class = tpl_info.get("event_class") if tpl_info else None

        parts: list[str] = []
        if tid is not None and tpl_text:
            parts.append(f"Template E{tid} ({ev_class or 'unknown'}: '{tpl_text}')")
        else:
            parts.append(f"Feature '{attr.feature}'")

        if attr.baseline is not None:
            if attr.baseline > 0:
                ratio = attr.value / attr.baseline
                parts.append(f"observed {attr.value:.4g} vs baseline {attr.baseline:.4g} ({ratio:.2f}x)")
            else:
                parts.append(f"observed {attr.value:.4g} vs baseline {attr.baseline:.4g}")
        else:
            parts.append(f"observed {attr.value:.4g}")

        if attr.shap is not None:
            direction = "pushed score higher (more anomalous)" if attr.shap >= 0 else "pushed score lower"
            parts.append(f"SHAP {attr.shap:+.4f} ({direction})")
        elif attr.description:
            parts.append(truncate_text(attr.description, 160))

        sentence = "; ".join(parts) + "."
        plain_lines.append(sentence)

        driver: dict[str, Any] = {
            "feature": attr.feature,
            "value": round(float(attr.value), 6),
            "baseline": round(float(attr.baseline), 6) if attr.baseline is not None else None,
            "shap": round(float(attr.shap), 6) if attr.shap is not None else None,
            "template_id": tid,
            "template": tpl_text,
            "event_class": ev_class,
            "plain_text": sentence,
        }
        drivers.append(driver)

    header = (
        f"Anomaly {anom.anomaly_id} ({anom.dataset}, scope {anom.scope.type}:{anom.scope.id}, "
        f"window {to_iso(anom.window.start)} to {to_iso(anom.window.end)}) scored {anom.score:.3f} "
        f"(threshold {anom.threshold:.3f}) via {', '.join(anom.detectors)} on signal '{anom.signal}'."
    )
    explanation = header + (" Key drivers: " + " ".join(plain_lines) if plain_lines else f" Summary: {anom.summary}")

    return sanitize_value(
        {
            "found": True,
            "anomaly_id": anom.anomaly_id,
            "dataset": anom.dataset,
            "detector": anom.detector,
            "detectors": list(anom.detectors),
            "scope": {"type": anom.scope.type, "id": anom.scope.id},
            "window": {"start": to_iso(anom.window.start), "end": to_iso(anom.window.end)},
            "score": round(float(anom.score), 6),
            "threshold": round(float(anom.threshold), 6),
            "signal": anom.signal,
            "summary": truncate_text(anom.summary, 300),
            "explanation": explanation,
            "drivers": drivers,
        }
    )
