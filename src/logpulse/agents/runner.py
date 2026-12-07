"""Claude Agent SDK runner for LogPulse (D1.8.3, ARCHITECTURE §8.1).

This is the execution boundary around `claude_agent_sdk`: CLI, FastAPI service,
and tests all stream normalized `AgentEvent` objects through `AgentRunner`.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from claude_agent_sdk import (
    AgentDefinition,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    McpSdkServerConfig,
)
from dotenv import load_dotenv

from logpulse.agents.definitions import (
    ALL_TOOL_NAMES,
    BUILTIN_DISALLOWED_TOOLS,
    build_agent_definitions,
    load_prompt,
    mcp_tool_name,
)
from logpulse.agents.events import AgentEvent, MessageMapper
from logpulse.agents.trajectory import TrajectoryLogger
from logpulse.config import LogPulseConfig, get_config


@dataclass
class RunnerConfig:
    """Runtime settings for `AgentRunner`."""

    server_name: str = "logpulse"
    model: str | None = None
    max_turns: int = 20
    max_budget_usd: float = 1.50
    runs_dir: Path | None = None
    cwd: Path | None = None
    use_subagents: bool = True
    system_prompt: str | None = None
    explorer_model: str | None = "sonnet"
    predictor_model: str | None = "sonnet"
    verifier_model: str | None = "sonnet"
    explorer_max_turns: int = 16
    predictor_max_turns: int = 14
    verifier_max_turns: int = 10
    disallowed_tools: tuple[str, ...] = field(default_factory=lambda: BUILTIN_DISALLOWED_TOOLS)


class AgentRunner:
    """Runs LogPulse orchestrator + specialist subagents via `ClaudeSDKClient`."""

    def __init__(
        self,
        *,
        mcp_server: McpSdkServerConfig,
        tool_names: Iterable[str] | None = None,
        agents: dict[str, AgentDefinition] | None = None,
        runner_config: RunnerConfig | None = None,
        app_config: LogPulseConfig | None = None,
    ) -> None:
        self.app_config = app_config or get_config()
        self.runner_config = runner_config or RunnerConfig()
        self.mcp_server = mcp_server
        self.tool_names: tuple[str, ...] = tuple(
            tool_names if tool_names is not None else ALL_TOOL_NAMES
        )

        if agents is not None:
            self.agents: dict[str, AgentDefinition] | None = dict(agents)
        elif self.runner_config.use_subagents:
            self.agents = build_agent_definitions(
                server_name=self.runner_config.server_name,
                explorer_model=self.runner_config.explorer_model,
                predictor_model=self.runner_config.predictor_model,
                verifier_model=self.runner_config.verifier_model,
                explorer_max_turns=self.runner_config.explorer_max_turns,
                predictor_max_turns=self.runner_config.predictor_max_turns,
                verifier_max_turns=self.runner_config.verifier_max_turns,
            )
        else:
            self.agents = None

        self.runs_dir: Path = self.runner_config.runs_dir or self.app_config.runs_dir
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._active_clients: dict[str, ClaudeSDKClient] = {}

    @property
    def system_prompt(self) -> str:
        if self.runner_config.system_prompt is not None:
            return self.runner_config.system_prompt
        return load_prompt("orchestrator")

    def build_options(
        self,
        *,
        session_id: str | None = None,
        max_turns: int | None = None,
        max_budget_usd: float | None = None,
        model: str | None = None,
    ) -> ClaudeAgentOptions:
        """Build locked-down `ClaudeAgentOptions` for one run."""
        server_name = self.runner_config.server_name
        mcp_allowed = [mcp_tool_name(name, server_name) for name in self.tool_names]
        has_subagents = bool(self.agents)

        # Claude Code CLI exposes subagent delegation as `Agent` (older versions used `Task`).
        subagent_tools: list[str] = ["Agent", "Task"] if has_subagents else []
        allowed_tools = subagent_tools + mcp_allowed
        # Restrict built-in tools strictly to subagent delegation (when enabled) or none at all.
        builtin_tools: list[str] = list(subagent_tools)

        return ClaudeAgentOptions(
            system_prompt=self.system_prompt,
            agents=self.agents if has_subagents else None,
            mcp_servers={server_name: self.mcp_server},
            strict_mcp_config=True,
            tools=builtin_tools,
            allowed_tools=allowed_tools,
            disallowed_tools=list(self.runner_config.disallowed_tools),
            setting_sources=[],
            permission_mode="dontAsk",
            model=model if model is not None else self.runner_config.model,
            max_turns=max_turns if max_turns is not None else self.runner_config.max_turns,
            max_budget_usd=(
                max_budget_usd
                if max_budget_usd is not None
                else self.runner_config.max_budget_usd
            ),
            resume=session_id,
            cwd=self.runner_config.cwd or self.app_config.project_root,
        )

    async def interrupt(self, run_id: str) -> bool:
        """Interrupt an active run by sending an interrupt signal to its `ClaudeSDKClient`."""
        client = self._active_clients.get(run_id)
        if client is None:
            return False
        await client.interrupt()
        return True

    async def run(
        self,
        prompt: str,
        *,
        session_id: str | None = None,
        run_id: str | None = None,
        thread_id: str | None = None,
        max_turns: int | None = None,
        max_budget_usd: float | None = None,
        model: str | None = None,
        client_factory: Callable[[ClaudeAgentOptions], Any] | None = None,
    ) -> AsyncIterator[AgentEvent]:
        """Run one prompt through `ClaudeSDKClient`, streaming and logging `AgentEvent`s."""
        load_dotenv()
        actual_run_id = run_id or f"run-{uuid.uuid4().hex[:12]}"
        trajectory = TrajectoryLogger(self.runs_dir, actual_run_id)
        mapper = MessageMapper(actual_run_id)

        start_event = AgentEvent(
            type="run_started",
            run_id=actual_run_id,
            thread_id=thread_id,
            prompt=prompt,
        )
        trajectory.log(start_event)
        yield start_event

        options = self.build_options(
            session_id=session_id,
            max_turns=max_turns,
            max_budget_usd=max_budget_usd,
            model=model,
        )
        factory = client_factory or ClaudeSDKClient
        saw_done = False

        try:
            async with factory(options) as client:
                self._active_clients[actual_run_id] = client
                try:
                    await client.query(prompt)
                    async for message in client.receive_response():
                        for event in mapper.map_message(message):
                            if event.type == "done":
                                saw_done = True
                            trajectory.log(event)
                            yield event
                finally:
                    self._active_clients.pop(actual_run_id, None)
        except asyncio.CancelledError:
            if not saw_done:
                done_ev = AgentEvent(
                    type="done",
                    run_id=actual_run_id,
                    session_id=session_id,
                    is_error=False,
                    interrupted=True,
                )
                trajectory.log(done_ev)
                yield done_ev
            raise
        except Exception as exc:
            err_ev = AgentEvent(
                type="error",
                run_id=actual_run_id,
                message=str(exc),
            )
            trajectory.log(err_ev)
            yield err_ev
            if not saw_done:
                done_ev = AgentEvent(
                    type="done",
                    run_id=actual_run_id,
                    session_id=session_id,
                    is_error=True,
                    interrupted=False,
                )
                trajectory.log(done_ev)
                yield done_ev
            return

        if not saw_done:
            done_ev = AgentEvent(
                type="done",
                run_id=actual_run_id,
                session_id=session_id,
                is_error=False,
                interrupted=False,
            )
            trajectory.log(done_ev)
            yield done_ev


def create_stub_runner(
    *,
    runs_dir: Path | None = None,
    max_turns: int = 8,
    max_budget_usd: float = 0.50,
    model: str | None = None,
) -> AgentRunner:
    """Create an `AgentRunner` wired to the two-tool stub MCP server (D1.8 stub verification)."""
    from logpulse.mcp_server.stub_server import create_stub_mcp_server

    server, tool_names = create_stub_mcp_server(name="logpulse")
    stub_prompt = (
        "You are LogPulse running in stub-verification mode. "
        "You have access only to the two stub MCP tools: stub_overview and stub_anomalies. "
        "Call these tools to answer the user's question concisely and accurately, citing anomaly IDs and log IDs from tool outputs. "
        "Do not attempt to use filesystem, shell, or web tools."
    )
    return AgentRunner(
        mcp_server=server,
        tool_names=tool_names,
        agents={},
        runner_config=RunnerConfig(
            server_name="logpulse",
            model=model,
            max_turns=max_turns,
            max_budget_usd=max_budget_usd,
            runs_dir=runs_dir,
            use_subagents=False,
            system_prompt=stub_prompt,
        ),
    )
