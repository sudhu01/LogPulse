"""Stdio MCP server adapter over `logpulse.tools` for Claude Code development (D1.7.4).

Uses `mcp.server.mcpserver.MCPServer` (MCP Python SDK v2 equivalent of FastMCP).
Run with: `uv run python -m logpulse.mcp_server.stdio_server`
"""

from __future__ import annotations

from typing import Any, Literal

from mcp.server.mcpserver import MCPServer

from logpulse.config import LogPulseConfig
from logpulse.mcp_server.sdk_server import TOOL_DESCRIPTIONS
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


def create_stdio_mcp_server(
    *,
    name: str = "logpulse",
    ctx: ToolContext | None = None,
    config: LogPulseConfig | None = None,
) -> MCPServer:
    """Build an MCP stdio server wrapping the 10 Day 1 `logpulse.tools` functions."""
    context = ctx or (ToolContext(config=config) if config is not None else get_default_context())
    server = MCPServer(name=name)

    @server.tool(name="dataset_overview", description=TOOL_DESCRIPTIONS["dataset_overview"])
    def _dataset_overview(dataset: str) -> dict[str, Any]:
        return dataset_overview(dataset, ctx=context)

    @server.tool(name="query_logs", description=TOOL_DESCRIPTIONS["query_logs"])
    def _query_logs(
        dataset: str,
        filters: dict[str, Any] | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        return query_logs(dataset, filters=filters, limit=limit, ctx=context)

    @server.tool(name="get_templates", description=TOOL_DESCRIPTIONS["get_templates"])
    def _get_templates(
        dataset: str,
        sort: str = "count",
        service: str | None = None,
        event_class: str | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        return get_templates(
            dataset, sort=sort, service=service, event_class=event_class, limit=limit, ctx=context
        )

    @server.tool(name="get_metrics", description=TOOL_DESCRIPTIONS["get_metrics"])
    def _get_metrics(
        dataset: str,
        metric: str = "error_rate",
        scope_type: str = "global",
        scope_id: str | None = None,
        window: str = "5m",
        time_range: Any = None,
    ) -> dict[str, Any]:
        return get_metrics(
            dataset,
            scope_type=scope_type,
            scope_id=scope_id,
            metric=metric,
            window=window,
            time_range=time_range,
            ctx=context,
        )

    @server.tool(name="list_anomalies", description=TOOL_DESCRIPTIONS["list_anomalies"])
    def _list_anomalies(
        dataset: str,
        detector: str | None = None,
        min_score: float | None = None,
        scope: str | dict[str, str] | None = None,
        time_range: Any = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        return list_anomalies(
            dataset,
            detector=detector,
            min_score=min_score,
            scope=scope,
            time_range=time_range,
            limit=limit,
            ctx=context,
        )

    @server.tool(name="get_evidence", description=TOOL_DESCRIPTIONS["get_evidence"])
    def _get_evidence(anomaly_id: str, n_lines: int = 10) -> dict[str, Any]:
        return get_evidence(anomaly_id, n_lines=n_lines, ctx=context)

    @server.tool(name="explain_anomaly", description=TOOL_DESCRIPTIONS["explain_anomaly"])
    def _explain_anomaly(anomaly_id: str) -> dict[str, Any]:
        return explain_anomaly(anomaly_id, ctx=context)

    @server.tool(name="get_subgraph", description=TOOL_DESCRIPTIONS["get_subgraph"])
    def _get_subgraph(
        entity: str,
        hops: int = 1,
        time_window: Any = None,
        edge_types: list[str] | None = None,
        max_nodes: int = 50,
        dataset: str | None = None,
    ) -> dict[str, Any]:
        return get_subgraph(
            entity,
            hops=hops,
            time_window=time_window,
            edge_types=edge_types,
            max_nodes=max_nodes,
            dataset=dataset,
            ctx=context,
        )

    @server.tool(name="record_finding", description=TOOL_DESCRIPTIONS["record_finding"])
    def _record_finding(
        title: str,
        claim: str,
        agent: str = "explorer",
        severity: Literal["low", "medium", "high", "critical"] = "medium",
        dataset: str | None = None,
        anomaly_ids: list[str] | None = None,
        log_ids: list[int] | None = None,
        cited_values: list[dict[str, Any]] | None = None,
        prediction_citations: list[dict[str, Any]] | None = None,
        metric_citations: list[dict[str, Any]] | None = None,
        time_window: Any = None,
    ) -> dict[str, Any]:
        return record_finding(
            agent=agent,
            title=title,
            claim=claim,
            severity=severity,
            anomaly_ids=anomaly_ids,
            log_ids=log_ids,
            dataset=dataset,
            cited_values=cited_values,
            prediction_citations=prediction_citations,
            metric_citations=metric_citations,
            time_window=time_window,
            ctx=context,
        )

    @server.tool(name="verify_finding", description=TOOL_DESCRIPTIONS["verify_finding"])
    def _verify_finding(
        finding_id: str,
        decision: Literal["verified", "rejected"] | None = None,
        notes: str = "",
        time_slack_seconds: float = 0.0,
    ) -> dict[str, Any]:
        return verify_finding(
            finding_id,
            decision=decision,
            notes=notes,
            time_slack_seconds=time_slack_seconds,
            ctx=context,
        )

    @server.tool(name="predict_failure", description=TOOL_DESCRIPTIONS["predict_failure"])
    def _predict_failure(
        dataset: str,
        scope: str | dict[str, str] | None = None,
        horizon: int = 30,
        time_range: Any = None,
        min_probability: float | None = None,
        sort: Literal["probability", "latest"] = "probability",
        limit: int = 20,
    ) -> dict[str, Any]:
        return predict_failure(
            dataset,
            scope=scope,
            horizon=horizon,
            time_range=time_range,
            min_probability=min_probability,
            sort=sort,
            limit=limit,
            ctx=context,
        )

    return server


def main() -> None:
    server = create_stdio_mcp_server()
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
