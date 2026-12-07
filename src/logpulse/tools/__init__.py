"""Plain, typed Python tool functions for LogPulse (D1.7.1, ARCHITECTURE §7).

No MCP or Agent SDK imports live in this package; MCP servers in
`logpulse.mcp_server` wrap these functions thinly.
"""

from logpulse.tools.anomalies import explain_anomaly, get_evidence, list_anomalies
from logpulse.tools.context import ToolContext, get_default_context, set_default_context
from logpulse.tools.findings import record_finding, verify_finding
from logpulse.tools.graph import get_subgraph
from logpulse.tools.predict import predict_failure
from logpulse.tools.query import dataset_overview, get_metrics, get_templates, query_logs

__all__ = [
    "ToolContext",
    "dataset_overview",
    "explain_anomaly",
    "get_default_context",
    "get_evidence",
    "get_metrics",
    "get_subgraph",
    "get_templates",
    "list_anomalies",
    "predict_failure",
    "query_logs",
    "record_finding",
    "set_default_context",
    "verify_finding",
]
