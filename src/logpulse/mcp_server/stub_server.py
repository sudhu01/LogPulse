"""Two-tool stub in-process MCP server for testing D1.8 runner & FastAPI service before D1.7."""

from __future__ import annotations

import json
from typing import Any

from claude_agent_sdk import McpSdkServerConfig, create_sdk_mcp_server, tool

STUB_TOOL_NAMES: tuple[str, str] = ("stub_overview", "stub_anomalies")

_STUB_OVERVIEWS: dict[str, dict[str, Any]] = {
    "bgl": {
        "dataset": "bgl",
        "lines": 4_747_963,
        "time_range": {"start": "2005-06-03T15:42:50Z", "end": "2006-01-04T08:00:05Z"},
        "services": ["KERNEL", "APP", "MMCS", "DISCOVERY", "HARDWARE"],
        "template_count": 376,
        "stub": True,
    },
    "openstack": {
        "dataset": "openstack",
        "lines": 207_820,
        "time_range": {"start": "2017-05-14T19:39:01Z", "end": "2017-05-17T12:02:35Z"},
        "services": ["nova-api", "nova-compute", "nova-scheduler"],
        "template_count": 48,
        "stub": True,
    },
}

_STUB_ANOMALIES: dict[str, list[dict[str, Any]]] = {
    "bgl": [
        {
            "anomaly_id": "A-bgl-000001",
            "dataset": "bgl",
            "detector": "iforest_window",
            "scope": {"type": "rack", "id": "R23"},
            "window": {"start": "2005-06-04T00:20:00Z", "end": "2005-06-04T00:25:00Z"},
            "score": 0.92,
            "signal": "template_mix",
            "summary": "Stub: burst of ciod message prefix read failures on rack R23",
            "log_ids": [88213, 88214],
        },
        {
            "anomaly_id": "A-bgl-000002",
            "dataset": "bgl",
            "detector": "robust_zscore",
            "scope": {"type": "service", "id": "KERNEL"},
            "window": {"start": "2005-06-11T18:00:00Z", "end": "2005-06-11T18:05:00Z"},
            "score": 0.87,
            "signal": "error_rate",
            "summary": "Stub: KERNEL error_rate jumped 14x above rolling median",
            "log_ids": [120401, 120402],
        },
    ],
    "openstack": [
        {
            "anomaly_id": "A-os-000001",
            "dataset": "openstack",
            "detector": "markov_sequence",
            "scope": {"type": "instance", "id": "544fd51c-4db6-4780-b044-29d7f040c8c3"},
            "window": {"start": "2017-05-14T19:39:01Z", "end": "2017-05-14T19:41:12Z"},
            "score": 0.95,
            "signal": "sequence_transition",
            "summary": "Stub: unexpected VM lifecycle transition during spawn",
            "log_ids": [4101, 4118],
        }
    ],
}


def create_stub_mcp_server(name: str = "logpulse") -> tuple[McpSdkServerConfig, tuple[str, ...]]:
    """Build an in-process SDK MCP server exposing two deterministic stub tools."""

    @tool(
        "stub_overview",
        "Return a compact stub overview (line counts, time range, services) for dataset 'bgl' or 'openstack'.",
        {
            "type": "object",
            "properties": {
                "dataset": {
                    "type": "string",
                    "description": "Dataset name: 'bgl' or 'openstack'.",
                }
            },
            "required": ["dataset"],
        },
    )
    async def stub_overview(args: dict[str, Any]) -> dict[str, Any]:
        ds = str(args.get("dataset", "")).lower().strip()
        payload = _STUB_OVERVIEWS.get(ds)
        if payload is None:
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps({"error": f"Unknown dataset {ds!r}. Use 'bgl' or 'openstack'."}),
                    }
                ],
                "is_error": True,
            }
        return {"content": [{"type": "text", "text": json.dumps(payload)}]}

    @tool(
        "stub_anomalies",
        "Return a ranked list of stub anomalies for dataset 'bgl' or 'openstack'.",
        {
            "type": "object",
            "properties": {
                "dataset": {
                    "type": "string",
                    "description": "Dataset name: 'bgl' or 'openstack'.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of anomalies to return (default 5).",
                },
            },
            "required": ["dataset"],
        },
    )
    async def stub_anomalies(args: dict[str, Any]) -> dict[str, Any]:
        ds = str(args.get("dataset", "")).lower().strip()
        limit = max(1, min(int(args.get("limit", 5)), 20))
        items = _STUB_ANOMALIES.get(ds)
        if items is None:
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps({"error": f"Unknown dataset {ds!r}. Use 'bgl' or 'openstack'."}),
                    }
                ],
                "is_error": True,
            }
        return {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({"dataset": ds, "count": len(items[:limit]), "anomalies": items[:limit]}),
                }
            ]
        }

    server = create_sdk_mcp_server(name=name, version="0.1.0-stub", tools=[stub_overview, stub_anomalies])
    return server, STUB_TOOL_NAMES
