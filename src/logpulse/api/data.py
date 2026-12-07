"""Read-only data endpoints for the dashboard (D1.9).

These call the plain tool functions in `logpulse.tools` directly, so slash commands in the
dashboard (`/overview bgl`, `/anomalies bgl`, `/evidence A-bgl-000004`, ...) cost no model
call. Same guardrails as the agent's tools: capped limits, truncated messages, no labels.
The one exception is `/eval`, which serves the aggregate evaluation report written by
`logpulse eval` (metrics only, never per-event labels).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query

from logpulse.config import LogPulseConfig
from logpulse.tools import (
    dataset_overview,
    explain_anomaly,
    get_default_context,
    get_evidence,
    get_metrics,
    get_templates,
    list_anomalies,
    predict_failure,
)
from logpulse.tools.guardrails import clamp_limit, sanitize_value

Dataset = Literal["bgl", "openstack"]

# Metric the evidence view charts around an anomaly, keyed by the attribution feature it names.
_METRIC_FOR_FEATURE = {
    "n_events": "n_events",
    "n_error": "n_error",
    "error_rate": "error_rate",
    "n_unique_templates": "n_unique_templates",
    "n_new_templates": "n_new_templates",
    "latency_p95": "latency_p95",
    "latency_p50": "latency_p50",
    "latency_max": "latency_max",
    "http_5xx": "http_5xx",
}


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _metric_for(anomaly: dict[str, Any]) -> str:
    for attr in anomaly.get("attributions") or []:
        feature = str(attr.get("feature", "")).split(":")[-1]
        if feature in _METRIC_FOR_FEATURE:
            return _METRIC_FOR_FEATURE[feature]
    return "n_events"


def create_data_router(config: LogPulseConfig) -> APIRouter:
    router = APIRouter(prefix="/data", tags=["data"])

    @router.get("/overview/{dataset}")
    def overview(dataset: Dataset) -> dict[str, Any]:
        result = dataset_overview(dataset)
        timeline = get_metrics(dataset, scope_type="global", metric="n_events", window="1h")
        errors = get_metrics(dataset, scope_type="global", metric="error_rate", window="1h")
        top = list_anomalies(dataset, limit=12)
        result["timeline"] = {
            "n_events": timeline.get("points", []),
            "error_rate": errors.get("points", []),
            "anomalies": [
                {"anomaly_id": a["anomaly_id"], "window": a["window"], "score": a["score"]}
                for a in top.get("anomalies", [])
            ],
        }
        return result

    @router.get("/templates/{dataset}")
    def templates(
        dataset: Dataset,
        sort: Literal["count", "rarity", "first_seen"] = "count",
        event_class: str | None = None,
        service: str | None = None,
        limit: int = Query(12, ge=1, le=100),
    ) -> dict[str, Any]:
        return get_templates(dataset, sort=sort, event_class=event_class, service=service, limit=limit)

    @router.get("/anomalies/{dataset}")
    def anomalies(
        dataset: Dataset,
        detector: str | None = None,
        min_score: float | None = Query(None, ge=0.0, le=1.0),
        scope: str | None = None,
        limit: int = Query(10, ge=1, le=100),
    ) -> dict[str, Any]:
        return list_anomalies(dataset, detector=detector, min_score=min_score, scope=scope, limit=limit)

    @router.get("/evidence/{anomaly_id}")
    def evidence(anomaly_id: str, n_lines: int = Query(6, ge=0, le=50)) -> dict[str, Any]:
        ev = get_evidence(anomaly_id, n_lines=n_lines)
        if not ev.get("found"):
            raise HTTPException(status_code=404, detail=ev.get("error", "not found"))
        anomaly = ev["anomaly"]
        ev["explanation"] = explain_anomaly(anomaly_id)

        # The metric the detectors fired on, from two hours before the window to one after.
        window = anomaly.get("window") or {}
        start, end = _parse_iso(window.get("start")), _parse_iso(window.get("end"))
        scope = anomaly.get("scope") or {}
        metric = _metric_for(anomaly)
        if start and end:
            span = {
                "start": (start - timedelta(hours=2)).isoformat(),
                "end": (end + timedelta(hours=1)).isoformat(),
            }
            size = (anomaly.get("metadata") or {}).get("window_size", "5m")
            scope_type = scope.get("type", "global")
            series = get_metrics(
                anomaly["dataset"],
                scope_type=scope_type if scope_type in ("global", "service", "rack") else "global",
                scope_id=scope.get("id") if scope_type in ("service", "rack") else None,
                metric=metric,
                window=size if size in ("1m", "5m", "1h") else "5m",
                time_range=span,
            )
            ev["metric"] = {"name": metric, "range": span, **series}
        return ev

    @router.get("/metrics/{dataset}")
    def metrics(
        dataset: Dataset,
        metric: str = "error_rate",
        scope_type: str = "global",
        scope_id: str | None = None,
        window: Literal["1m", "5m", "1h"] = "1h",
        start: str | None = None,
        end: str | None = None,
    ) -> dict[str, Any]:
        time_range = {"start": start, "end": end} if (start or end) else None
        return get_metrics(dataset, scope_type=scope_type, scope_id=scope_id, metric=metric, window=window, time_range=time_range)

    @router.get("/findings")
    def findings(
        dataset: Dataset | None = None,
        status: Literal["proposed", "verified", "rejected"] | None = None,
        limit: int = Query(20, ge=1, le=100),
    ) -> dict[str, Any]:
        store = get_default_context().evidence_store
        eff = clamp_limit(limit, default=20, cap=100)
        items = store.list_findings(dataset=dataset, status=status, limit=eff)
        return {
            "count": len(items),
            "findings": [sanitize_value(f.model_dump(mode="json")) for f in items],
        }

    @router.get("/findings/{finding_id}")
    def finding(finding_id: str) -> dict[str, Any]:
        rec = get_default_context().evidence_store.get_finding(finding_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Finding {finding_id!r} not found")
        return sanitize_value(rec.model_dump(mode="json"))

    @router.get("/predict/{dataset}")
    def predict(
        dataset: Dataset,
        scope: str | None = None,
        horizon: int = Query(30, ge=15, le=60),
        min_probability: float | None = Query(None, ge=0.0, le=1.0),
        sort: Literal["probability", "latest"] = "probability",
        start: str | None = None,
        end: str | None = None,
        limit: int = Query(20, ge=1, le=100),
    ) -> dict[str, Any]:
        if horizon not in (15, 30, 60):
            raise HTTPException(status_code=422, detail="horizon must be one of 15, 30, or 60")
        time_range = {"start": start, "end": end} if (start or end) else None
        return predict_failure(
            dataset,
            scope=scope,
            horizon=horizon,
            time_range=time_range,
            min_probability=min_probability,
            sort=sort,
            limit=limit,
        )

    @router.get("/eval")
    def evaluation() -> dict[str, Any]:
        path = config.reports_dir / "eval_day1.json"
        if not path.exists():
            raise HTTPException(status_code=404, detail="No evaluation report. Run `logpulse eval`.")
        report = json.loads(path.read_text(encoding="utf-8"))
        predictor_eval: dict[str, Any] = {}
        for ds in ("bgl", "openstack"):
            p_path = config.reports_dir / f"eval_predictor_{ds}.json"
            if p_path.exists():
                predictor_eval[ds] = json.loads(p_path.read_text(encoding="utf-8")).get("rows", [])
        return {
            "generated_at": report.get("generated_at"),
            "window_size": report.get("bgl_window_size"),
            "bgl_overall": report.get("bgl_overall", []),
            "bgl_fatal_baseline": {
                k: v
                for k, v in (report.get("bgl_fatal_baseline") or {}).items()
                if not k.startswith("window_metrics")
            },
            "openstack_rankings": report.get("openstack_rankings", []),
            "predictor_eval": predictor_eval,
        }

    return router
