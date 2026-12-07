"""Normalized event types and SDK message mapping for LogPulse agent runs (D1.8.4)."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _hash_payload(value: Any) -> str:
    if isinstance(value, str):
        raw = value.encode("utf-8", errors="replace")
    else:
        raw = json.dumps(value, sort_keys=True, default=str).encode("utf-8", errors="replace")
    return hashlib.sha256(raw).hexdigest()[:16]


def _extract_result_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
            elif isinstance(item, str):
                parts.append(item)
            else:
                parts.append(json.dumps(item, default=str))
        return "\n".join(parts)
    return json.dumps(content, default=str)


def _strip_mcp_prefix(tool_name: str) -> str:
    # mcp__logpulse__list_anomalies -> list_anomalies
    if tool_name.startswith("mcp__"):
        parts = tool_name.split("__", 2)
        if len(parts) == 3:
            return parts[2]
    return tool_name


class AgentEvent(BaseModel):
    """Single normalized event emitted by AgentRunner, SSE API, CLI, and TrajectoryLogger."""

    type: Literal[
        "run_started",
        "text",
        "tool_call",
        "tool_result_summary",
        "finding_recorded",
        "error",
        "done",
    ]
    run_id: str
    ts: datetime = Field(default_factory=_utc_now)
    agent: str = "orchestrator"
    parent_tool_use_id: str | None = None

    # run_started
    thread_id: str | None = None
    prompt: str | None = None

    # text
    text: str | None = None

    # tool_call / tool_result_summary
    tool_use_id: str | None = None
    tool_name: str | None = None
    arguments: dict[str, Any] | None = None
    is_error: bool | None = None
    result_hash: str | None = None
    preview: str | None = None

    # finding_recorded
    finding_id: str | None = None
    title: str | None = None
    status: str | None = None

    # error
    message: str | None = None

    # done
    session_id: str | None = None
    num_turns: int | None = None
    total_cost_usd: float | None = None
    duration_ms: int | None = None
    result: str | None = None
    model_usage: dict[str, Any] | None = None
    interrupted: bool | None = None

    def to_sse(self) -> str:
        """Serialize as a Server-Sent Event frame."""
        payload = self.model_dump_json(exclude_none=True)
        return f"event: {self.type}\ndata: {payload}\n\n"


class MessageMapper:
    """Stateful translator from Claude Agent SDK messages to `AgentEvent` lists.

    Tracks `tool_use_id` -> tool name and subagent delegation calls (`Task` / `Agent`)
    so child events carry the originating subagent name (e.g. `explorer`, `verifier`).
    """

    def __init__(self, run_id: str, *, preview_chars: int = 240) -> None:
        self.run_id = run_id
        self.preview_chars = preview_chars
        self._tool_names: dict[str, str] = {}
        self._subagent_by_tool_use: dict[str, str] = {}

    def _resolve_agent(self, parent_tool_use_id: str | None) -> str:
        if parent_tool_use_id is None:
            return "orchestrator"
        return self._subagent_by_tool_use.get(parent_tool_use_id, "subagent")

    def map_message(self, msg: Any) -> list[AgentEvent]:
        """Map one SDK message (`AssistantMessage`, `UserMessage`, `ResultMessage`, ...) to events."""
        cls_name = type(msg).__name__
        events: list[AgentEvent] = []

        if cls_name == "AssistantMessage":
            parent_id = getattr(msg, "parent_tool_use_id", None)
            agent = self._resolve_agent(parent_id)
            err = getattr(msg, "error", None)
            if err:
                events.append(
                    AgentEvent(
                        type="error",
                        run_id=self.run_id,
                        agent=agent,
                        parent_tool_use_id=parent_id,
                        message=f"Assistant error: {err}",
                    )
                )
            for block in getattr(msg, "content", []) or []:
                bname = type(block).__name__
                if bname == "TextBlock":
                    txt = getattr(block, "text", "")
                    if txt:
                        events.append(
                            AgentEvent(
                                type="text",
                                run_id=self.run_id,
                                agent=agent,
                                parent_tool_use_id=parent_id,
                                text=txt,
                            )
                        )
                elif bname in ("ToolUseBlock", "ServerToolUseBlock"):
                    tu_id = str(getattr(block, "id", ""))
                    raw_name = str(getattr(block, "name", ""))
                    tool_input = dict(getattr(block, "input", {}) or {})
                    self._tool_names[tu_id] = raw_name
                    if raw_name in ("Task", "Agent"):
                        sub = (
                            tool_input.get("subagent_type")
                            or tool_input.get("agent")
                            or tool_input.get("name")
                            or "subagent"
                        )
                        self._subagent_by_tool_use[tu_id] = str(sub)
                    events.append(
                        AgentEvent(
                            type="tool_call",
                            run_id=self.run_id,
                            agent=agent,
                            parent_tool_use_id=parent_id,
                            tool_use_id=tu_id,
                            tool_name=raw_name,
                            arguments=tool_input,
                        )
                    )
                elif bname in ("ToolResultBlock", "ServerToolResultBlock"):
                    events.extend(self._map_tool_result_block(block, agent, parent_id))

        elif cls_name == "UserMessage":
            parent_id = getattr(msg, "parent_tool_use_id", None)
            agent = self._resolve_agent(parent_id)
            content = getattr(msg, "content", None)
            if isinstance(content, list):
                for block in content:
                    if type(block).__name__ in ("ToolResultBlock", "ServerToolResultBlock"):
                        events.extend(self._map_tool_result_block(block, agent, parent_id))

        elif cls_name == "ResultMessage":
            model_usage_raw = getattr(msg, "model_usage", None)
            model_usage: dict[str, Any] | None = None
            if isinstance(model_usage_raw, dict):
                model_usage = {
                    k: (v if isinstance(v, dict) else dict(v))
                    for k, v in model_usage_raw.items()
                }
            events.append(
                AgentEvent(
                    type="done",
                    run_id=self.run_id,
                    agent="orchestrator",
                    session_id=getattr(msg, "session_id", None),
                    num_turns=getattr(msg, "num_turns", None),
                    total_cost_usd=getattr(msg, "total_cost_usd", None),
                    duration_ms=getattr(msg, "duration_ms", None),
                    is_error=bool(getattr(msg, "is_error", False)),
                    result=getattr(msg, "result", None),
                    model_usage=model_usage,
                    interrupted=False,
                )
            )

        return events

    def _map_tool_result_block(
        self,
        block: Any,
        agent: str,
        parent_id: str | None,
    ) -> list[AgentEvent]:
        tu_id = str(getattr(block, "tool_use_id", ""))
        raw_name = self._tool_names.get(tu_id, "unknown")
        short_name = _strip_mcp_prefix(raw_name)
        text = _extract_result_text(getattr(block, "content", None))
        is_error = bool(getattr(block, "is_error", False))
        preview = text[: self.preview_chars] + ("..." if len(text) > self.preview_chars else "")

        out = [
            AgentEvent(
                type="tool_result_summary",
                run_id=self.run_id,
                agent=agent,
                parent_tool_use_id=parent_id,
                tool_use_id=tu_id,
                tool_name=raw_name,
                is_error=is_error,
                result_hash=_hash_payload(text),
                preview=preview,
            )
        ]

        # Emit a dedicated finding_recorded event when record_finding or verify_finding succeeds
        if not is_error and short_name in ("record_finding", "verify_finding"):
            try:
                parsed = json.loads(text)
            except Exception:
                parsed = None
            if isinstance(parsed, dict) and parsed.get("finding_id"):
                out.append(
                    AgentEvent(
                        type="finding_recorded",
                        run_id=self.run_id,
                        agent=agent,
                        parent_tool_use_id=parent_id,
                        tool_use_id=tu_id,
                        tool_name=raw_name,
                        finding_id=str(parsed["finding_id"]),
                        title=str(parsed.get("title", "")) or None,
                        status=str(
                            parsed.get("status")
                            or ("verified" if parsed.get("valid") is True else "rejected" if parsed.get("valid") is False else "proposed")
                        ),
                    )
                )

        return out
