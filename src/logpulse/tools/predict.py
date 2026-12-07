"""Failure prediction tool: predict_failure (D2.4, ARCHITECTURE §7)."""

from __future__ import annotations

import json
from typing import Any

from logpulse.store.duck import fetch_dicts
from logpulse.tools.anomalies import _parse_scope_filter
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

SUPPORTED_HORIZONS: tuple[int, ...] = (15, 30, 60)


def _ensure_predictions_view(context: ToolContext, dataset: str) -> bool:
    """Return True if a `predictions` table/view is available in DuckDB (attaching lazily if needed)."""
    if context.has_view("predictions"):
        return True
    pred_dir = context.config.processed_dir / "predictions"
    if any(pred_dir.glob("dataset=*/predictions.parquet")):
        pattern = (pred_dir / "dataset=*" / "predictions.parquet").as_posix().replace("'", "''")
        with context.connection() as cur:
            cur.execute(
                f"CREATE OR REPLACE VIEW predictions AS SELECT * FROM "
                f"read_parquet('{pattern}', hive_partitioning = true, union_by_name = true)"
            )
        return True
    return False


def _parse_drivers(raw_json: Any) -> list[dict[str, Any]]:
    if not raw_json:
        return []
    if isinstance(raw_json, list):
        items = raw_json
    else:
        try:
            items = json.loads(str(raw_json))
        except Exception:
            return []
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    for d in items[:5]:
        if not isinstance(d, dict):
            continue
        out.append(
            {
                "feature": str(d.get("feature", "")),
                "value": round(float(d["value"]), 6) if d.get("value") is not None else None,
                "baseline": round(float(d["baseline"]), 6) if d.get("baseline") is not None else None,
                "shap": round(float(d["shap"]), 6) if d.get("shap") is not None else None,
                "template_id": int(d["template_id"]) if d.get("template_id") is not None else None,
                "description": truncate_text(d.get("description"), MAX_MESSAGE_CHARS) if d.get("description") else None,
            }
        )
    return out


def predict_failure(
    dataset: str,
    scope: str | dict[str, str] | None = None,
    horizon: int = 30,
    time_range: Any = None,
    min_probability: float | None = None,
    sort: str = "probability",
    limit: int = DEFAULT_LIMIT,
    *,
    ctx: ToolContext | None = None,
) -> dict[str, Any]:
    """Return failure-burst risk forecasts with SHAP drivers and estimated lead time (D2.4).

    Args:
        dataset: 'bgl' or 'openstack'.
        scope: Optional scope filter ('global', 'global:all', 'rack', 'rack:R23', 'service:KERNEL',
            'R23', or {'type': ..., 'id': ...}).
        horizon: Forecast horizon in minutes (15, 30, or 60; default 30).
        time_range: Optional [start_iso, end_iso] or {'start': ..., 'end': ...} UTC filter.
        min_probability: Optional minimum predicted failure probability (0.0..1.0).
        sort: 'probability' (highest risk first, default) or 'latest' (most recent window first).
        limit: Max forecast rows returned (default 20, hard cap 100).
    """
    context = ctx or get_default_context()
    ds = dataset.lower().strip()
    h = int(horizon)
    if h not in SUPPORTED_HORIZONS:
        # Snap to nearest supported horizon only if explicitly close? Better to raise ValueError clearly.
        raise ValueError(f"horizon must be one of {SUPPORTED_HORIZONS}, got {horizon!r}")
    if sort not in ("probability", "latest"):
        raise ValueError(f"sort must be 'probability' or 'latest', got {sort!r}")

    eff_limit = clamp_limit(limit)
    if not _ensure_predictions_view(context, ds):
        return sanitize_value(
            {
                "dataset": ds,
                "horizon_minutes": h,
                "found": False,
                "error": "Predictions table not available. Run 'logpulse predict' first.",
                "count": 0,
                "predictions": [],
            }
        )

    scope_type, scope_id = _parse_scope_filter(scope)
    start_dt, end_dt = parse_time_range(time_range)

    where = ["dataset = ?", "horizon_minutes = ?"]
    params: list[Any] = [ds, h]
    if scope_type is not None:
        where.append("scope_type = ?")
        params.append(scope_type)
    if scope_id is not None:
        where.append("scope_id = ?")
        params.append(scope_id)
    if start_dt is not None:
        where.append("window_start >= ?")
        params.append(start_dt)
    if end_dt is not None:
        where.append("window_start <= ?")
        params.append(end_dt)
    if min_probability is not None:
        where.append("probability >= ?")
        params.append(float(min_probability))

    where_sql = " AND ".join(where)
    order_sql = "probability DESC, window_start DESC" if sort == "probability" else "window_start DESC, probability DESC"

    with context.connection() as cur:
        agg_row = cur.execute(
            f"""
            SELECT
                COUNT(*) AS total_matching,
                SUM(CASE WHEN is_alarm THEN 1 ELSE 0 END) AS alarm_count,
                MAX(probability) AS max_probability,
                AVG(probability) AS mean_probability,
                MIN(window_start) AS min_ts,
                MAX(window_start) AS max_ts
            FROM predictions
            WHERE {where_sql}
            """,
            params,
        ).fetchone()

        avail_horizons = [
            int(r[0])
            for r in cur.execute(
                "SELECT DISTINCT horizon_minutes FROM predictions WHERE dataset = ? ORDER BY horizon_minutes",
                [ds],
            ).fetchall()
        ]

        rows = fetch_dicts(
            cur,
            f"""
            SELECT
                dataset,
                scope_type,
                scope_id,
                window_start,
                window_size,
                horizon_minutes,
                probability,
                threshold,
                is_alarm,
                risk_level,
                estimated_lead_time_min,
                model_backend,
                top_drivers_json,
                summary,
                current_error_rate,
                error_rate_ewma,
                error_rate_slope_1w,
                det_n_flagged,
                n_affected_racks
            FROM predictions
            WHERE {where_sql}
            ORDER BY {order_sql}
            LIMIT ?
            """,
            [*params, eff_limit],
        )

    total_matching = int(agg_row[0]) if agg_row and agg_row[0] is not None else 0
    alarm_count = int(agg_row[1]) if agg_row and agg_row[1] is not None else 0
    max_prob = round(float(agg_row[2]), 6) if agg_row and agg_row[2] is not None else 0.0
    mean_prob = round(float(agg_row[3]), 6) if agg_row and agg_row[3] is not None else 0.0

    predictions: list[dict[str, Any]] = []
    for r in rows:
        predictions.append(
            {
                "scope": {"type": r["scope_type"], "id": r["scope_id"]},
                "window_start": to_iso(r["window_start"]),
                "window_size": r["window_size"],
                "horizon_minutes": int(r["horizon_minutes"]),
                "probability": round(float(r["probability"]), 6),
                "threshold": round(float(r["threshold"]), 6),
                "is_alarm": bool(r["is_alarm"]),
                "risk_level": str(r["risk_level"]),
                "estimated_lead_time_min": round(float(r["estimated_lead_time_min"]), 1),
                "model_backend": str(r["model_backend"]),
                "drivers": _parse_drivers(r.get("top_drivers_json")),
                "precursor_signals": {
                    "error_rate": round(float(r.get("current_error_rate") or 0.0), 6),
                    "error_rate_ewma": round(float(r.get("error_rate_ewma") or 0.0), 6),
                    "error_rate_slope_1w": round(float(r.get("error_rate_slope_1w") or 0.0), 6),
                    "det_n_flagged": int(r.get("det_n_flagged") or 0),
                    "n_affected_racks": int(r.get("n_affected_racks") or 0),
                },
                "summary": truncate_text(r.get("summary"), MAX_MESSAGE_CHARS),
            }
        )

    return sanitize_value(
        {
            "dataset": ds,
            "horizon_minutes": h,
            "available_horizons": avail_horizons,
            "found": total_matching > 0,
            "total_matching": total_matching,
            "alarm_count": alarm_count,
            "max_probability": max_prob,
            "mean_probability": mean_prob,
            "time_range": {
                "start": to_iso(agg_row[4]) if agg_row else None,
                "end": to_iso(agg_row[5]) if agg_row else None,
            },
            "count": len(predictions),
            "limit": eff_limit,
            "predictions": predictions,
        }
    )
