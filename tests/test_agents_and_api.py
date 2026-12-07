"""Tests for D1.8: Agent definitions, runner lockdown, trajectory logging, and FastAPI SSE service."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from claude_agent_sdk import (
    AssistantMessage,
    ResultMessage,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)

from logpulse.agents.definitions import (
    ALL_DAY1_TOOL_NAMES,
    ALL_TOOL_NAMES,
    EXPLORER_TOOL_NAMES,
    PREDICTOR_TOOL_NAMES,
    VERIFIER_TOOL_NAMES,
    build_agent_definitions,
    load_prompt,
    mcp_tool_name,
)
from logpulse.agents.events import AgentEvent, MessageMapper
from logpulse.agents.runner import AgentRunner, RunnerConfig, create_stub_runner
from logpulse.agents.trajectory import TrajectoryLogger, load_trajectory
from logpulse.api.app import ThreadStore, create_app
from logpulse.mcp_server.stub_server import STUB_TOOL_NAMES, create_stub_mcp_server


def test_prompts_and_agent_definitions() -> None:
    for name in ("orchestrator", "explorer", "predictor", "verifier"):
        text = load_prompt(name)
        assert len(text) > 100

    defs = build_agent_definitions(server_name="logpulse")
    assert set(defs.keys()) == {"explorer", "predictor", "verifier"}

    exp = defs["explorer"]
    pred = defs["predictor"]
    ver = defs["verifier"]
    assert exp.tools == [mcp_tool_name(t, "logpulse") for t in EXPLORER_TOOL_NAMES]
    assert pred.tools == [mcp_tool_name(t, "logpulse") for t in PREDICTOR_TOOL_NAMES]
    assert ver.tools == [mcp_tool_name(t, "logpulse") for t in VERIFIER_TOOL_NAMES]
    assert exp.maxTurns and exp.maxTurns > 0
    assert pred.maxTurns and pred.maxTurns > 0
    assert ver.maxTurns and ver.maxTurns > 0
    for forbidden in ("Bash", "Read", "Write", "Edit", "WebSearch"):
        assert forbidden in (exp.disallowedTools or [])
        assert forbidden in (pred.disallowedTools or [])
        assert forbidden in (ver.disallowedTools or [])
    # Predictor has predict_failure + record_finding, NOT verify_finding
    assert mcp_tool_name("predict_failure") in (pred.tools or [])
    assert mcp_tool_name("record_finding") in (pred.tools or [])
    assert mcp_tool_name("verify_finding") not in (pred.tools or [])
    # Verifier must NOT have record_finding
    assert mcp_tool_name("record_finding") not in (ver.tools or [])
    assert mcp_tool_name("verify_finding") in (ver.tools or [])
    assert "predict_failure" in ALL_TOOL_NAMES


def test_runner_options_lockdown(tmp_path: Path) -> None:
    server, stub_names = create_stub_mcp_server("logpulse")
    runner = AgentRunner(
        mcp_server=server,
        tool_names=ALL_DAY1_TOOL_NAMES,
        runner_config=RunnerConfig(
            runs_dir=tmp_path / "runs",
            max_turns=12,
            max_budget_usd=0.75,
            model="sonnet",
        ),
    )
    opts = runner.build_options(session_id="sess-123")
    assert opts.setting_sources == []
    assert opts.strict_mcp_config is True
    assert opts.tools == ["Agent", "Task"]
    assert opts.max_turns == 12
    assert opts.max_budget_usd == 0.75
    assert opts.resume == "sess-123"
    assert "Agent" in opts.allowed_tools
    assert "Task" in opts.allowed_tools
    for t in ALL_DAY1_TOOL_NAMES:
        assert mcp_tool_name(t) in opts.allowed_tools
    for forbidden in ("Bash", "PowerShell", "Read", "Write", "Edit", "Glob", "Grep", "WebSearch"):
        assert forbidden in opts.disallowed_tools
        assert forbidden not in opts.allowed_tools

    # Stub runner disables subagents and restricts tools strictly to the two stub tools
    stub_runner = create_stub_runner(runs_dir=tmp_path / "stub_runs")
    stub_opts = stub_runner.build_options()
    assert stub_opts.tools == []
    assert stub_opts.agents is None
    assert stub_opts.allowed_tools == [mcp_tool_name(t) for t in STUB_TOOL_NAMES]


def test_message_mapper_and_trajectory_roundtrip(tmp_path: Path) -> None:
    mapper = MessageMapper("run-test-1")
    traj = TrajectoryLogger(tmp_path, "run-test-1")

    messages = [
        AssistantMessage(
            content=[
                ToolUseBlock(
                    id="tu-task-1",
                    name="Task",
                    input={"subagent_type": "explorer", "prompt": "Check BGL"},
                )
            ],
            model="claude-opus-5-5",
        ),
        AssistantMessage(
            content=[
                ToolUseBlock(
                    id="tu-rec-1",
                    name="mcp__logpulse__record_finding",
                    input={"title": "R23 burst"},
                )
            ],
            model="claude-sonnet-4-6",
            parent_tool_use_id="tu-task-1",
        ),
        UserMessage(
            content=[
                ToolResultBlock(
                    tool_use_id="tu-rec-1",
                    content=json.dumps({"finding_id": "F-0001", "title": "R23 burst", "status": "proposed"}),
                    is_error=False,
                )
            ],
            parent_tool_use_id="tu-task-1",
        ),
        AssistantMessage(
            content=[TextBlock(text="Found R23 burst (F-0001).")],
            model="claude-opus-5-5",
        ),
        ResultMessage(
            subtype="success",
            duration_ms=420,
            duration_api_ms=300,
            is_error=False,
            num_turns=2,
            session_id="sess-abc",
            total_cost_usd=0.0123,
            result="Found R23 burst (F-0001).",
        ),
    ]

    emitted: list[AgentEvent] = []
    for m in messages:
        for ev in mapper.map_message(m):
            traj.log(ev)
            emitted.append(ev)

    types = [e.type for e in emitted]
    assert types == [
        "tool_call",
        "tool_call",
        "tool_result_summary",
        "finding_recorded",
        "text",
        "done",
    ]
    # Subagent attribution via parent_tool_use_id
    assert emitted[1].agent == "explorer"
    assert emitted[2].agent == "explorer"
    assert emitted[2].result_hash and len(emitted[2].result_hash) == 16
    assert emitted[3].finding_id == "F-0001"
    assert emitted[3].status == "proposed"
    assert emitted[-1].session_id == "sess-abc"
    assert emitted[-1].total_cost_usd == pytest.approx(0.0123)

    loaded = load_trajectory(traj.path)
    assert len(loaded) == len(emitted)
    assert loaded[-1].session_id == "sess-abc"


@dataclass
class _FakeSDKClient:
    options: Any
    delay: float = 0.0
    interrupted: bool = False
    prompts: list[str] = field(default_factory=list)

    async def __aenter__(self) -> _FakeSDKClient:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False

    async def query(self, prompt: str, session_id: str = "default") -> None:
        self.prompts.append(prompt)

    async def interrupt(self) -> None:
        self.interrupted = True

    async def receive_response(self):
        yield AssistantMessage(
            content=[
                ToolUseBlock(
                    id="tu-1",
                    name="mcp__logpulse__stub_overview",
                    input={"dataset": "bgl"},
                )
            ],
            model="claude-sonnet-4-6",
        )
        if self.delay:
            await asyncio.sleep(self.delay)
        yield UserMessage(
            content=[
                ToolResultBlock(
                    tool_use_id="tu-1",
                    content=json.dumps({"dataset": "bgl", "lines": 4747963}),
                    is_error=False,
                )
            ]
        )
        yield AssistantMessage(
            content=[TextBlock(text=f"Answer for: {self.prompts[-1]} (resume={self.options.resume})")],
            model="claude-sonnet-4-6",
        )
        yield ResultMessage(
            subtype="success",
            duration_ms=50,
            duration_api_ms=40,
            is_error=False,
            num_turns=2,
            session_id=self.options.resume or "sess-stub-001",
            total_cost_usd=0.0025,
            result="ok",
        )


@pytest.mark.asyncio
async def test_fastapi_service_sse_session_resume_and_interrupt(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    stub_runner = create_stub_runner(runs_dir=runs_dir)

    # Patch runner.run to use _FakeSDKClient so tests are fast and deterministic
    orig_run = stub_runner.run
    seen_resumes: list[str | None] = []

    async def fake_run(prompt: str, **kwargs: Any):
        seen_resumes.append(kwargs.get("session_id"))
        delay = 0.3 if "slow" in prompt else 0.0
        async for ev in orig_run(
            prompt,
            client_factory=lambda opts: _FakeSDKClient(opts, delay=delay),
            **kwargs,
        ):
            yield ev

    stub_runner.run = fake_run  # type: ignore[method-assign]

    app = create_app(runner=stub_runner, runs_dir=runs_dir, max_concurrency=1)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # First turn creates thread and streams SSE events
        ask1 = await client.post("/ask", json={"prompt": "Overview BGL"})
        assert ask1.status_code == 200
        body1 = ask1.json()
        run_id_1 = body1["run_id"]
        thread_id = body1["thread_id"]

        events1: list[dict[str, Any]] = []
        async with client.stream("GET", f"/runs/{run_id_1}/events") as resp:
            assert resp.status_code == 200
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    events1.append(json.loads(line[6:]))

        event_types = [e["type"] for e in events1]
        assert event_types[0] == "run_started"
        assert "tool_call" in event_types
        assert "text" in event_types
        assert event_types[-1] == "done"
        assert events1[-1]["session_id"] == "sess-stub-001"

        # Trajectory file written to disk
        traj_path = runs_dir / run_id_1 / "trajectory.jsonl"
        assert traj_path.exists()
        assert len(load_trajectory(traj_path)) == len(events1)

        # Follow-up on same thread_id must pass resume="sess-stub-001"
        ask2 = await client.post("/ask", json={"thread_id": thread_id, "prompt": "Top anomalies?"})
        run_id_2 = ask2.json()["run_id"]
        async with client.stream("GET", f"/runs/{run_id_2}/events") as resp:
            async for _ in resp.aiter_lines():
                pass
        assert seen_resumes == [None, "sess-stub-001"]

        # Thread store persisted session_id across reload
        reloaded = ThreadStore(runs_dir / "threads.json")
        rec = reloaded.get(thread_id)
        assert rec is not None
        assert rec.session_id == "sess-stub-001"
        assert rec.run_ids == [run_id_1, run_id_2]

        # Interrupt endpoint works on an in-flight run
        ask3 = await client.post("/ask", json={"prompt": "slow request"})
        run_id_3 = ask3.json()["run_id"]
        await asyncio.sleep(0.05)
        intr = await client.post(f"/runs/{run_id_3}/interrupt")
        assert intr.status_code == 200
        assert intr.json()["run_id"] == run_id_3
        async with client.stream("GET", f"/runs/{run_id_3}/events") as resp:
            async for _ in resp.aiter_lines():
                pass


def test_safety_lockdown_budget_and_verifier_rejects_fabricated_finding(tmp_path: Path) -> None:
    """D1.8.6: runner locks out Bash/Read/Write, wires cost cap, and Verifier rejects fabricated findings."""
    from datetime import UTC, datetime, timedelta

    import duckdb
    import polars as pl

    from logpulse.agents.report import render_day1_findings_report
    from logpulse.evidence.models import Anomaly, Scope, TimeWindow
    from logpulse.evidence.store import EvidenceStore
    from logpulse.graph import build_graph_from_frames
    from logpulse.mcp_server.sdk_server import create_logpulse_runner
    from logpulse.tools import ToolContext, record_finding, verify_finding

    t0 = datetime(2005, 6, 4, 0, 20, 0, tzinfo=UTC)
    events_df = pl.DataFrame(
        {
            "event_id": [10, 11],
            "dataset": ["bgl", "bgl"],
            "split": ["test", "test"],
            "ts": [t0, t0 + timedelta(seconds=5)],
            "service": ["APP", "APP"],
            "host": ["R23-M1-N8-I:J18-U11"] * 2,
            "rack": ["R23", "R23"],
            "midplane": ["R23-M1", "R23-M1"],
            "nodecard": ["R23-M1-N8", "R23-M1-N8"],
            "level": ["ERROR", "ERROR"],
            "logger": ["RAS", "RAS"],
            "message": ["ciod failed", "ciod failed again"],
            "template_id": [142, 142],
            "instance_id": [None, None],
            "request_id": [None, None],
        }
    )
    con = duckdb.connect(":memory:")
    con.execute("SET TimeZone = 'UTC'")
    con.register("events", events_df.to_arrow())
    store = EvidenceStore(tmp_path / "evidence")
    anom = store.add_anomaly(
        Anomaly(
            dataset="bgl",
            detector="robust_zscore",
            scope=Scope(type="rack", id="R23"),
            window=TimeWindow(start=t0, end=t0 + timedelta(minutes=5)),
            score=0.91,
            threshold=0.5,
            signal="error_rate",
            summary="Spike on R23",
            log_ids=[10, 11],
        )
    )
    g = build_graph_from_frames({"bgl": events_df}, anomalies=[anom])
    ctx = ToolContext(con=con, evidence_store=store, graph=g)
    try:
        runner = create_logpulse_runner(
            ctx=ctx,
            runs_dir=tmp_path / "runs",
            max_turns=6,
            max_budget_usd=0.05,
        )
        opts = runner.build_options()
        assert opts.max_budget_usd == pytest.approx(0.05)
        assert opts.max_turns == 6
        assert opts.setting_sources == []
        for forbidden in ("Bash", "PowerShell", "Read", "Write", "Edit"):
            assert forbidden in opts.disallowed_tools
            assert forbidden not in opts.allowed_tools
            for agent_def in (opts.agents or {}).values():
                assert forbidden in (agent_def.disallowedTools or [])
                assert forbidden not in (agent_def.tools or [])

        # Fabricated finding must be rejected even if decision="verified" is attempted
        fake = record_finding(
            agent="explorer",
            title="Fabricated claim",
            claim="Claiming non-existent A-bgl-999999 and log 777777.",
            severity="high",
            dataset="bgl",
            anomaly_ids=["A-bgl-999999"],
            log_ids=[777777],
            ctx=ctx,
        )
        verdict = verify_finding(fake["finding_id"], decision="verified", ctx=ctx)
        assert verdict["valid"] is False
        assert verdict["status"] == "rejected"

        # Valid finding verifies and appears in rendered report
        good = record_finding(
            agent="explorer",
            title="Verified R23 spike",
            claim="Rack R23 spiked with score 0.91.",
            severity="high",
            dataset="bgl",
            anomaly_ids=[anom.anomaly_id],
            log_ids=[10, 11],
            cited_values=[{"anomaly_id": anom.anomaly_id, "field": "score", "expected": 0.91}],
            ctx=ctx,
        )
        v_good = verify_finding(good["finding_id"], decision="verified", notes="All checks passed.", ctx=ctx)
        assert v_good["valid"] is True
        assert v_good["status"] == "verified"

        report_path = render_day1_findings_report(
            datasets=("bgl",),
            orchestrator_summaries={"bgl": "Executive summary for BGL."},
            ctx=ctx,
            output_path=tmp_path / "day1.md",
        )
        md = report_path.read_text(encoding="utf-8")
        assert "Verified R23 spike" in md
        assert anom.anomaly_id in md
        assert "Fabricated claim" not in md
    finally:
        ctx.close()

