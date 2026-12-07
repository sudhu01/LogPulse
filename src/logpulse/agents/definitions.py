"""Agent definitions and prompt loading for LogPulse (D1.8.1-8.2, ARCHITECTURE §8)."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from claude_agent_sdk import AgentDefinition

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"

# Built-in Claude Code tools that must never be reachable by LogPulse agents.
BUILTIN_DISALLOWED_TOOLS: tuple[str, ...] = (
    "Bash",
    "PowerShell",
    "Read",
    "Write",
    "Edit",
    "MultiEdit",
    "NotebookEdit",
    "Glob",
    "Grep",
    "WebFetch",
    "WebSearch",
    "Skill",
    "Monitor",
    "CronCreate",
    "CronDelete",
    "CronList",
    "EnterWorktree",
    "ExitWorktree",
    "ScheduleWakeup",
    "RemoteTrigger",
    "PushNotification",
    "DesignSync",
    "ToolSearch",
)

# Logical tool names per role (ARCHITECTURE §8).
EXPLORER_TOOL_NAMES: tuple[str, ...] = (
    "dataset_overview",
    "query_logs",
    "get_templates",
    "get_metrics",
    "list_anomalies",
    "get_evidence",
    "explain_anomaly",
    "get_subgraph",
    "record_finding",
)

PREDICTOR_TOOL_NAMES: tuple[str, ...] = (
    "predict_failure",
    "dataset_overview",
    "get_metrics",
    "list_anomalies",
    "get_evidence",
    "explain_anomaly",
    "get_subgraph",
    "query_logs",
    "record_finding",
)

VERIFIER_TOOL_NAMES: tuple[str, ...] = (
    "get_evidence",
    "query_logs",
    "get_metrics",
    "verify_finding",
)

ALL_DAY1_TOOL_NAMES: tuple[str, ...] = (
    "dataset_overview",
    "query_logs",
    "get_templates",
    "get_metrics",
    "list_anomalies",
    "get_evidence",
    "explain_anomaly",
    "get_subgraph",
    "record_finding",
    "verify_finding",
)

ALL_TOOL_NAMES: tuple[str, ...] = (
    *ALL_DAY1_TOOL_NAMES,
    "predict_failure",
)


def mcp_tool_name(tool_name: str, server_name: str = "logpulse") -> str:
    """Format a logical tool name as Claude Agent SDK's `mcp__<server>__<tool>`."""
    if tool_name.startswith("mcp__"):
        return tool_name
    return f"mcp__{server_name}__{tool_name}"


def load_prompt(name: str) -> str:
    """Read a prompt Markdown file from `src/logpulse/agents/prompts/<name>.md`."""
    path = PROMPTS_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def build_agent_definitions(
    *,
    server_name: str = "logpulse",
    explorer_tools: Iterable[str] | None = None,
    predictor_tools: Iterable[str] | None = None,
    verifier_tools: Iterable[str] | None = None,
    explorer_model: str | None = "sonnet",
    predictor_model: str | None = "sonnet",
    verifier_model: str | None = "sonnet",
    explorer_max_turns: int = 16,
    predictor_max_turns: int = 14,
    verifier_max_turns: int = 10,
) -> dict[str, AgentDefinition]:
    """Construct `AgentDefinition` entries for `explorer`, `predictor`, and `verifier`."""
    exp_tool_list = [
        mcp_tool_name(t, server_name)
        for t in (explorer_tools if explorer_tools is not None else EXPLORER_TOOL_NAMES)
    ]
    pred_tool_list = [
        mcp_tool_name(t, server_name)
        for t in (predictor_tools if predictor_tools is not None else PREDICTOR_TOOL_NAMES)
    ]
    ver_tool_list = [
        mcp_tool_name(t, server_name)
        for t in (verifier_tools if verifier_tools is not None else VERIFIER_TOOL_NAMES)
    ]

    disallowed = list(BUILTIN_DISALLOWED_TOOLS)

    return {
        "explorer": AgentDefinition(
            description=(
                "Investigative analyst over LogPulse structured log stores, anomalies, SHAP "
                "attributions, metrics, templates, and knowledge graph. Use to inspect datasets, "
                "investigate anomalies, and record evidence-backed findings."
            ),
            prompt=load_prompt("explorer"),
            tools=exp_tool_list,
            disallowedTools=disallowed,
            mcpServers=[server_name],
            model=explorer_model,
            maxTurns=explorer_max_turns,
        ),
        "predictor": AgentDefinition(
            description=(
                "Failure forecasting and early-warning specialist (D2). Use to assess failure-burst "
                "risk across 15m/30m/60m horizons via predict_failure, explain SHAP precursor drivers "
                "and lead times, corroborate with anomalies/metrics, and record risk findings."
            ),
            prompt=load_prompt("predictor"),
            tools=pred_tool_list,
            disallowedTools=disallowed,
            mcpServers=[server_name],
            model=predictor_model,
            maxTurns=predictor_max_turns,
        ),
        "verifier": AgentDefinition(
            description=(
                "Independent evidence auditor. Use after findings are recorded to run "
                "verify_finding, inspect cited anomalies/logs/metrics, and mark each finding "
                "verified or rejected with a specific reason."
            ),
            prompt=load_prompt("verifier"),
            tools=ver_tool_list,
            disallowedTools=disallowed,
            mcpServers=[server_name],
            model=verifier_model,
            maxTurns=verifier_max_turns,
        ),
    }
