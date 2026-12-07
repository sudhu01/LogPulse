"""In-process Claude Agent SDK MCP server over `logpulse.tools` (D1.7.3, D1.7.5)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from claude_agent_sdk import (
    McpSdkServerConfig,
    SdkMcpTool,
    ToolAnnotations,
    create_sdk_mcp_server,
    tool,
)

from logpulse.agents.definitions import ALL_TOOL_NAMES
from logpulse.agents.runner import AgentRunner, RunnerConfig
from logpulse.config import LogPulseConfig, get_config
from logpulse.tools import (
    ToolContext,
    dataset_overview,
    explain_anomaly,
    get_default_context,
    get_evidence,
    get_metrics,
    get_subgraph,
    get_templates,
    list_anomalies,
    predict_failure,
    query_logs,
    record_finding,
    verify_finding,
)

# Concise, model-facing descriptions covering what each tool returns, when to use it, and caps (D1.7.5).
TOOL_DESCRIPTIONS: dict[str, str] = {
    "dataset_overview": (
        "Return high-level statistics for a dataset ('bgl' or 'openstack'): total line count, "
        "UTC time range, host/rack/instance counts, template count, anomaly count, top services, "
        "log levels, and event-class breakdown. Call this first when starting an investigation on "
        "a dataset. Never returns ground-truth labels."
    ),
    "query_logs": (
        "Search structured log events for a dataset using optional filters (service, host, rack, "
        "level, template_id, instance_id, request_id, time_range [start, end] ISO UTC, text substring). "
        "Returns matching events with event_id, ts, service, host, level, template_id, and message. "
        "Limits: default 20, hard cap 100 events; messages truncated to 200 chars. Use selectively to "
        "inspect specific error lines or confirm timestamps."
    ),
    "get_templates": (
        "List mined Drain3 log templates for a dataset, sorted by 'count' (most frequent), "
        "'rarity' (rarest first), or 'first_seen' (newest first), optionally filtered by service or "
        "event_class (error|warning|restart|timeout|slow_request|resource|info). "
        "Returns template_id, template text (<=200 chars), count, first_seen, last_seen, services, "
        "level, and event_class. Limits: default 20, hard cap 100."
    ),
    "get_metrics": (
        "Fetch a time series for one window metric (n_events, n_error, error_rate, "
        "n_unique_templates, n_new_templates, latency_p50, latency_p95, latency_max, http_5xx) "
        "and its rolling/train baseline columns over a window ('1m', '5m', or '1h') and scope "
        "(scope_type: 'global'|'service'|'rack', optional scope_id, optional time_range). "
        "Automatically downsampled to <=200 points while preserving peak values per bucket."
    ),
    "list_anomalies": (
        "List ranked anomalies from the evidence store for a dataset, sorted by normalized score "
        "descending. Optional filters: detector ('ensemble'|'robust_zscore'|'ewma'|'rare_template'|"
        "'iforest_window'|'markov_sequence'), min_score (0..1), scope (e.g. 'rack:R23', 'service:KERNEL', "
        "'instance:<uuid>', or 'rack'), and time_range. Returns compact summaries with anomaly_id, "
        "scope, window, score, threshold, signal, and summary. Limits: default 20, hard cap 100."
    ),
    "get_evidence": (
        "Return the full stored evidence object for one anomaly_id (score, threshold, detectors, "
        "scope, window, attributions, metric_refs, log_ids) plus up to n_lines matching log lines "
        "(default 10, cap 100; messages <=200 chars). Use after list_anomalies to gather exact "
        "anomaly_ids, event_ids, and numbers to cite in a finding."
    ),
    "explain_anomaly": (
        "Return a plain-language explanation of why an anomaly_id fired, translating top SHAP "
        "attributions, robust z-scores, EWMA drift, rare templates, or Markov transitions into "
        "readable driver sentences enriched with Drain3 template text and event_class."
    ),
    "get_subgraph": (
        "Query the deterministic entity knowledge graph around an entity (canonical ID like "
        "'bgl:rack:R23', 'anomaly:A-bgl-000003', or shorthand like 'R23', 'KERNEL', 'nova-compute', "
        "'A-bgl-000003'). Supports hops (0..3, default 1), optional time_window, edge_types "
        "('contains'|'emits'|'manages'|'observed_on'|'involves'), and dataset filter. "
        "Returns weight-ranked nodes and edges capped at <=50 nodes."
    ),
    "record_finding": (
        "Persist a new proposed finding to the evidence store and mint a finding_id (F-xxxx). "
        "Provide agent ('explorer'|'predictor'), title, claim, severity ('low'|'medium'|'high'|'critical'), "
        "dataset, exact anomaly_ids and integer log_ids observed in tools, optional cited_values "
        "({anomaly_id, field, expected, tolerance}), optional prediction_citations "
        "({dataset, scope_type, scope_id, window_start, horizon_minutes, field, expected, tolerance}), "
        "optional metric_citations ({dataset, scope_type, scope_id, window_start, window_size, metric, expected, tolerance}), "
        "and optional time_window ({start, end}). "
        "Every quantitative claim should be backed by cited anomaly_ids, log_ids, cited_values, prediction_citations, or metric_citations."
    ),
    "verify_finding": (
        "Audit a recorded finding_id against the evidence store, event log, predictions, and window_metrics. "
        "Checks that cited anomaly_ids and log_ids exist, cited_values/prediction_citations/metric_citations "
        "match stored values within tolerance, time windows overlap, and prose entities/SQL claims are grounded. "
        "Call first without 'decision' to inspect check results, then call again with decision='verified' or "
        "'rejected' and concise 'notes' to persist the verdict. Any attempt to verify a finding with failed "
        "citation or grounding checks is automatically rejected."
    ),
    "predict_failure": (
        "Forecast imminent failure-burst probability for a dataset ('bgl' or 'openstack') over a "
        "horizon of 15, 30, or 60 minutes. Optional filters: scope (e.g. 'global', 'rack:R23', "
        "'service:KERNEL', 'rack'), time_range ([start_iso, end_iso] or {start, end}), "
        "min_probability (0..1), sort ('probability' highest risk first, or 'latest' most recent). "
        "Returns probability, alarm threshold, risk_level, estimated_lead_time_min, top SHAP "
        "precursor drivers (including Drain3 templates), and precursor metrics. Limits: default 20, "
        "hard cap 100. Never returns ground-truth labels."
    ),
}


def _ok(payload: dict[str, Any]) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": json.dumps(payload, default=str)}]}


def _err(message: str) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": json.dumps({"error": message})}], "is_error": True}


def build_sdk_tools(ctx: ToolContext | None = None) -> list[SdkMcpTool[Any]]:
    """Wrap all 10 Day 1 `logpulse.tools` functions as Claude Agent SDK `@tool` definitions."""
    context = ctx or get_default_context()
    read_only = ToolAnnotations(readOnlyHint=True)

    @tool(
        "dataset_overview",
        TOOL_DESCRIPTIONS["dataset_overview"],
        {
            "type": "object",
            "properties": {
                "dataset": {"type": "string", "description": "Dataset name: 'bgl' or 'openstack'."}
            },
            "required": ["dataset"],
        },
        annotations=read_only,
    )
    async def _dataset_overview(args: dict[str, Any]) -> dict[str, Any]:
        return _ok(await asyncio.to_thread(dataset_overview, args["dataset"], ctx=context))

    @tool(
        "query_logs",
        TOOL_DESCRIPTIONS["query_logs"],
        {
            "type": "object",
            "properties": {
                "dataset": {"type": "string", "description": "Dataset name: 'bgl' or 'openstack'."},
                "filters": {
                    "type": "object",
                    "description": (
                        "Optional filter map: service, host, rack, level, template_id, instance_id, "
                        "request_id, time_range ([start_iso, end_iso] or {start, end}), text."
                    ),
                },
                "limit": {
                    "type": "integer",
                    "description": "Max events to return (default 20, hard cap 100).",
                },
            },
            "required": ["dataset"],
        },
        annotations=read_only,
    )
    async def _query_logs(args: dict[str, Any]) -> dict[str, Any]:
        return _ok(
            await asyncio.to_thread(
                query_logs,
                args["dataset"],
                filters=args.get("filters"),
                limit=args.get("limit", 20),
                ctx=context,
            )
        )

    @tool(
        "get_templates",
        TOOL_DESCRIPTIONS["get_templates"],
        {
            "type": "object",
            "properties": {
                "dataset": {"type": "string", "description": "Dataset name: 'bgl' or 'openstack'."},
                "sort": {
                    "type": "string",
                    "enum": ["count", "rarity", "first_seen"],
                    "description": "Sort order (default 'count').",
                },
                "service": {"type": "string", "description": "Optional service/component filter."},
                "event_class": {
                    "type": "string",
                    "description": "Optional event class filter (error, warning, restart, timeout, slow_request, resource, info).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max templates to return (default 20, hard cap 100).",
                },
            },
            "required": ["dataset"],
        },
        annotations=read_only,
    )
    async def _get_templates(args: dict[str, Any]) -> dict[str, Any]:
        return _ok(
            await asyncio.to_thread(
                get_templates,
                args["dataset"],
                sort=args.get("sort", "count"),
                service=args.get("service"),
                event_class=args.get("event_class"),
                limit=args.get("limit", 20),
                ctx=context,
            )
        )

    @tool(
        "get_metrics",
        TOOL_DESCRIPTIONS["get_metrics"],
        {
            "type": "object",
            "properties": {
                "dataset": {"type": "string", "description": "Dataset name: 'bgl' or 'openstack'."},
                "scope_type": {
                    "type": "string",
                    "description": "Scope type: 'global', 'service', or 'rack' (default 'global').",
                },
                "scope_id": {
                    "type": "string",
                    "description": "Scope identifier (e.g. 'all', 'KERNEL', 'R23', 'nova-api').",
                },
                "metric": {
                    "type": "string",
                    "description": "Metric column: error_rate, n_events, n_error, n_unique_templates, n_new_templates, latency_p50, latency_p95, latency_max, http_5xx.",
                },
                "window": {
                    "type": "string",
                    "enum": ["1m", "5m", "1h"],
                    "description": "Window size (default '5m').",
                },
                "time_range": {
                    "description": "Optional [start_iso, end_iso] or {start, end} UTC interval."
                },
            },
            "required": ["dataset", "metric"],
        },
        annotations=read_only,
    )
    async def _get_metrics(args: dict[str, Any]) -> dict[str, Any]:
        return _ok(
            await asyncio.to_thread(
                get_metrics,
                args["dataset"],
                scope_type=args.get("scope_type", "global"),
                scope_id=args.get("scope_id"),
                metric=args["metric"],
                window=args.get("window", "5m"),
                time_range=args.get("time_range"),
                ctx=context,
            )
        )

    @tool(
        "list_anomalies",
        TOOL_DESCRIPTIONS["list_anomalies"],
        {
            "type": "object",
            "properties": {
                "dataset": {"type": "string", "description": "Dataset name: 'bgl' or 'openstack'."},
                "detector": {
                    "type": "string",
                    "description": "Optional detector filter (ensemble, robust_zscore, ewma, rare_template, iforest_window, markov_sequence).",
                },
                "min_score": {
                    "type": "number",
                    "description": "Optional minimum normalized score (0..1).",
                },
                "scope": {
                    "description": "Optional scope filter: 'rack:R23', 'service:KERNEL', 'instance:<uuid>', 'rack', or {type, id}."
                },
                "time_range": {
                    "description": "Optional [start_iso, end_iso] or {start, end} UTC interval."
                },
                "limit": {
                    "type": "integer",
                    "description": "Max anomalies to return (default 20, hard cap 100).",
                },
            },
            "required": ["dataset"],
        },
        annotations=read_only,
    )
    async def _list_anomalies(args: dict[str, Any]) -> dict[str, Any]:
        return _ok(
            await asyncio.to_thread(
                list_anomalies,
                args["dataset"],
                detector=args.get("detector"),
                min_score=args.get("min_score"),
                scope=args.get("scope"),
                time_range=args.get("time_range"),
                limit=args.get("limit", 20),
                ctx=context,
            )
        )

    @tool(
        "get_evidence",
        TOOL_DESCRIPTIONS["get_evidence"],
        {
            "type": "object",
            "properties": {
                "anomaly_id": {"type": "string", "description": "Anomaly ID such as 'A-bgl-000003'."},
                "n_lines": {
                    "type": "integer",
                    "description": "Max sample log lines to include (default 10, hard cap 100).",
                },
            },
            "required": ["anomaly_id"],
        },
        annotations=read_only,
    )
    async def _get_evidence(args: dict[str, Any]) -> dict[str, Any]:
        return _ok(
            await asyncio.to_thread(
                get_evidence,
                args["anomaly_id"],
                n_lines=args.get("n_lines", 10),
                ctx=context,
            )
        )

    @tool(
        "explain_anomaly",
        TOOL_DESCRIPTIONS["explain_anomaly"],
        {
            "type": "object",
            "properties": {
                "anomaly_id": {"type": "string", "description": "Anomaly ID such as 'A-bgl-000003'."}
            },
            "required": ["anomaly_id"],
        },
        annotations=read_only,
    )
    async def _explain_anomaly(args: dict[str, Any]) -> dict[str, Any]:
        return _ok(await asyncio.to_thread(explain_anomaly, args["anomaly_id"], ctx=context))

    @tool(
        "get_subgraph",
        TOOL_DESCRIPTIONS["get_subgraph"],
        {
            "type": "object",
            "properties": {
                "entity": {
                    "type": "string",
                    "description": "Entity ID or shorthand (e.g. 'R23', 'bgl:rack:R23', 'KERNEL', 'nova-compute', 'A-bgl-000003').",
                },
                "hops": {
                    "type": "integer",
                    "description": "BFS hop radius (0..3, default 1).",
                },
                "time_window": {
                    "description": "Optional [start_iso, end_iso] or {start, end} UTC filter."
                },
                "edge_types": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional edge types: contains, emits, manages, observed_on, involves.",
                },
                "max_nodes": {
                    "type": "integer",
                    "description": "Node cap (default 50, hard cap 50).",
                },
                "dataset": {
                    "type": "string",
                    "description": "Optional dataset disambiguator ('bgl' or 'openstack').",
                },
            },
            "required": ["entity"],
        },
        annotations=read_only,
    )
    async def _get_subgraph(args: dict[str, Any]) -> dict[str, Any]:
        return _ok(
            await asyncio.to_thread(
                get_subgraph,
                args["entity"],
                hops=args.get("hops", 1),
                time_window=args.get("time_window"),
                edge_types=args.get("edge_types"),
                max_nodes=args.get("max_nodes", 50),
                dataset=args.get("dataset"),
                ctx=context,
            )
        )

    @tool(
        "record_finding",
        TOOL_DESCRIPTIONS["record_finding"],
        {
            "type": "object",
            "properties": {
                "agent": {"type": "string", "description": "Writing agent name (e.g. 'explorer')."},
                "title": {"type": "string", "description": "Short finding headline."},
                "claim": {"type": "string", "description": "Detailed evidence-backed claim."},
                "severity": {
                    "type": "string",
                    "enum": ["low", "medium", "high", "critical"],
                    "description": "Severity level (default 'medium').",
                },
                "dataset": {"type": "string", "description": "Dataset name ('bgl' or 'openstack')."},
                "anomaly_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Exact anomaly IDs supporting this finding.",
                },
                "log_ids": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Exact integer event_ids supporting this finding.",
                },
                "cited_values": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Optional list of {anomaly_id, field, expected, tolerance} quantitative citations.",
                },
                "prediction_citations": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": (
                        "Optional list of {dataset, scope_type, scope_id, window_start, horizon_minutes, "
                        "field, expected, tolerance} citations verified against predictions.parquet."
                    ),
                },
                "metric_citations": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": (
                        "Optional list of {dataset, scope_type, scope_id, window_start, window_size, "
                        "metric, expected, tolerance} citations verified against window_metrics.parquet."
                    ),
                },
                "time_window": {
                    "description": "Optional {start, end} or [start, end] UTC window overlapping the cited evidence."
                },
            },
            "required": ["title", "claim"],
        },
    )
    async def _record_finding(args: dict[str, Any]) -> dict[str, Any]:
        return _ok(
            await asyncio.to_thread(
                record_finding,
                agent=args.get("agent", "explorer"),
                title=args["title"],
                claim=args["claim"],
                severity=args.get("severity", "medium"),
                anomaly_ids=args.get("anomaly_ids"),
                log_ids=args.get("log_ids"),
                dataset=args.get("dataset"),
                cited_values=args.get("cited_values"),
                prediction_citations=args.get("prediction_citations"),
                metric_citations=args.get("metric_citations"),
                time_window=args.get("time_window"),
                ctx=context,
            )
        )

    @tool(
        "verify_finding",
        TOOL_DESCRIPTIONS["verify_finding"],
        {
            "type": "object",
            "properties": {
                "finding_id": {"type": "string", "description": "Finding ID such as 'F-0001'."},
                "decision": {
                    "type": "string",
                    "enum": ["verified", "rejected"],
                    "description": "Optional final verdict to persist on the finding.",
                },
                "notes": {
                    "type": "string",
                    "description": "Verification notes or specific rejection reason.",
                },
                "time_slack_seconds": {
                    "type": "number",
                    "description": "Optional slack in seconds for time-window overlap checks (default 0).",
                },
            },
            "required": ["finding_id"],
        },
    )
    async def _verify_finding(args: dict[str, Any]) -> dict[str, Any]:
        return _ok(
            await asyncio.to_thread(
                verify_finding,
                args["finding_id"],
                decision=args.get("decision"),
                notes=args.get("notes", ""),
                time_slack_seconds=args.get("time_slack_seconds", 0.0),
                ctx=context,
            )
        )

    @tool(
        "predict_failure",
        TOOL_DESCRIPTIONS["predict_failure"],
        {
            "type": "object",
            "properties": {
                "dataset": {"type": "string", "description": "Dataset name: 'bgl' or 'openstack'."},
                "scope": {
                    "description": "Optional scope filter: 'global', 'rack:R23', 'service:KERNEL', 'rack', or {type, id}."
                },
                "horizon": {
                    "type": "integer",
                    "enum": [15, 30, 60],
                    "description": "Forecast horizon in minutes: 15, 30, or 60 (default 30).",
                },
                "time_range": {
                    "description": "Optional [start_iso, end_iso] or {start, end} UTC interval."
                },
                "min_probability": {
                    "type": "number",
                    "description": "Optional minimum failure probability (0.0..1.0).",
                },
                "sort": {
                    "type": "string",
                    "enum": ["probability", "latest"],
                    "description": "Sort by 'probability' (highest risk first, default) or 'latest'.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max predictions to return (default 20, hard cap 100).",
                },
            },
            "required": ["dataset"],
        },
        annotations=read_only,
    )
    async def _predict_failure(args: dict[str, Any]) -> dict[str, Any]:
        return _ok(
            await asyncio.to_thread(
                predict_failure,
                args["dataset"],
                scope=args.get("scope"),
                horizon=args.get("horizon", 30),
                time_range=args.get("time_range"),
                min_probability=args.get("min_probability"),
                sort=args.get("sort", "probability"),
                limit=args.get("limit", 20),
                ctx=context,
            )
        )

    return [
        _dataset_overview,
        _query_logs,
        _get_templates,
        _get_metrics,
        _list_anomalies,
        _get_evidence,
        _explain_anomaly,
        _get_subgraph,
        _record_finding,
        _verify_finding,
        _predict_failure,
    ]


def create_logpulse_mcp_server(
    *,
    name: str = "logpulse",
    ctx: ToolContext | None = None,
    config: LogPulseConfig | None = None,
) -> McpSdkServerConfig:
    """Create the in-process SDK MCP server exposing all Day 1 LogPulse tools (D1.7.3)."""
    context = ctx or (ToolContext(config=config) if config is not None else get_default_context())
    tools = build_sdk_tools(context)
    return create_sdk_mcp_server(name=name, version="0.1.0", tools=tools)


def create_logpulse_runner(
    *,
    config: LogPulseConfig | None = None,
    ctx: ToolContext | None = None,
    runs_dir: Path | None = None,
    model: str | None = None,
    max_turns: int = 24,
    max_budget_usd: float = 2.0,
    explorer_model: str | None = "sonnet",
    predictor_model: str | None = "sonnet",
    verifier_model: str | None = "sonnet",
) -> AgentRunner:
    """Create an `AgentRunner` backed by the real in-process LogPulse MCP server and data stores."""
    cfg = config or get_config()
    context = ctx or ToolContext(config=cfg)
    mcp_server = create_logpulse_mcp_server(name="logpulse", ctx=context)
    return AgentRunner(
        mcp_server=mcp_server,
        tool_names=ALL_TOOL_NAMES,
        runner_config=RunnerConfig(
            server_name="logpulse",
            model=model,
            max_turns=max_turns,
            max_budget_usd=max_budget_usd,
            runs_dir=runs_dir or cfg.runs_dir,
            use_subagents=True,
            explorer_model=explorer_model,
            predictor_model=predictor_model,
            verifier_model=verifier_model,
        ),
        app_config=cfg,
    )
