"""FastAPI agent service for LogPulse (D1.8.5, ARCHITECTURE §8.2).

Endpoints:
  - GET  /health
  - POST /ask                  {thread_id?, prompt, max_turns?, max_budget_usd?} -> {run_id, thread_id}
  - GET  /runs/{run_id}        -> run status metadata
  - GET  /runs/{run_id}/events -> Server-Sent Events stream (replays buffered events + live stream)
  - POST /runs/{run_id}/interrupt -> interrupts an active or queued run
  - GET  /threads              -> list persisted thread -> session mappings
  - GET  /threads/{thread_id}  -> single thread record
"""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from logpulse.agents.events import AgentEvent
from logpulse.agents.runner import AgentRunner, create_stub_runner
from logpulse.api.data import create_data_router
from logpulse.config import LogPulseConfig, get_config


def _utc_iso() -> str:
    return datetime.now(UTC).isoformat()


class AskRequest(BaseModel):
    prompt: str = Field(..., min_length=1)
    thread_id: str | None = None
    max_turns: int | None = Field(default=None, ge=1, le=100)
    max_budget_usd: float | None = Field(default=None, gt=0.0, le=50.0)


class AskResponse(BaseModel):
    run_id: str
    thread_id: str
    status: str = "queued"


class InterruptResponse(BaseModel):
    run_id: str
    interrupted: bool
    status: str


class ThreadRecord(BaseModel):
    thread_id: str
    session_id: str | None = None
    created_at: str
    updated_at: str
    last_run_id: str | None = None
    run_ids: list[str] = Field(default_factory=list)


class RunSummary(BaseModel):
    run_id: str
    thread_id: str
    prompt: str
    status: Literal["queued", "running", "completed", "interrupted", "failed"]
    created_at: str
    finished_at: str | None = None
    session_id: str | None = None
    total_cost_usd: float | None = None
    num_turns: int | None = None
    event_count: int = 0
    trajectory_path: str


class ThreadStore:
    """Small JSON-backed store mapping chat `thread_id` -> SDK `session_id`."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._threads: dict[str, ThreadRecord] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        if isinstance(raw, dict):
            for tid, rec in raw.items():
                try:
                    self._threads[tid] = ThreadRecord.model_validate(rec)
                except Exception:
                    continue

    def _save(self) -> None:
        tmp = self.path.with_suffix(".json.tmp")
        payload = {tid: rec.model_dump() for tid, rec in self._threads.items()}
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def ensure_thread(self, thread_id: str | None = None) -> ThreadRecord:
        tid = thread_id or f"thr-{uuid.uuid4().hex[:10]}"
        rec = self._threads.get(tid)
        if rec is None:
            now = _utc_iso()
            rec = ThreadRecord(thread_id=tid, created_at=now, updated_at=now)
            self._threads[tid] = rec
            self._save()
        return rec

    def get(self, thread_id: str) -> ThreadRecord | None:
        return self._threads.get(thread_id)

    def list_all(self) -> list[ThreadRecord]:
        return sorted(self._threads.values(), key=lambda r: r.updated_at, reverse=True)

    def record_run(self, thread_id: str, run_id: str, session_id: str | None = None) -> ThreadRecord:
        rec = self.ensure_thread(thread_id)
        if run_id not in rec.run_ids:
            rec.run_ids.append(run_id)
        rec.last_run_id = run_id
        if session_id:
            rec.session_id = session_id
        rec.updated_at = _utc_iso()
        self._save()
        return rec


@dataclass
class RunState:
    run_id: str
    thread_id: str
    prompt: str
    trajectory_path: Path
    status: Literal["queued", "running", "completed", "interrupted", "failed"] = "queued"
    created_at: str = field(default_factory=_utc_iso)
    finished_at: str | None = None
    session_id: str | None = None
    total_cost_usd: float | None = None
    num_turns: int | None = None
    events: list[AgentEvent] = field(default_factory=list)
    subscribers: list[asyncio.Queue[AgentEvent | None]] = field(default_factory=list)
    task: asyncio.Task[None] | None = None
    done_event: asyncio.Event = field(default_factory=asyncio.Event)

    def publish(self, event: AgentEvent) -> None:
        self.events.append(event)
        for q in list(self.subscribers):
            q.put_nowait(event)

    def close_subscribers(self) -> None:
        self.done_event.set()
        for q in list(self.subscribers):
            q.put_nowait(None)

    def to_summary(self) -> RunSummary:
        return RunSummary(
            run_id=self.run_id,
            thread_id=self.thread_id,
            prompt=self.prompt,
            status=self.status,
            created_at=self.created_at,
            finished_at=self.finished_at,
            session_id=self.session_id,
            total_cost_usd=self.total_cost_usd,
            num_turns=self.num_turns,
            event_count=len(self.events),
            trajectory_path=str(self.trajectory_path),
        )


class RunManager:
    """Executes agent runs as bounded background asyncio tasks and fans out SSE streams."""

    def __init__(
        self,
        runner: AgentRunner,
        thread_store: ThreadStore,
        *,
        max_concurrency: int = 2,
    ) -> None:
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be >= 1")
        self.runner = runner
        self.thread_store = thread_store
        self.max_concurrency = max_concurrency
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self._runs: dict[str, RunState] = {}

    def start_run(
        self,
        prompt: str,
        *,
        thread_id: str | None = None,
        max_turns: int | None = None,
        max_budget_usd: float | None = None,
    ) -> RunState:
        thread = self.thread_store.ensure_thread(thread_id)
        run_id = f"run-{uuid.uuid4().hex[:12]}"
        self.thread_store.record_run(thread.thread_id, run_id)

        state = RunState(
            run_id=run_id,
            thread_id=thread.thread_id,
            prompt=prompt,
            trajectory_path=self.runner.runs_dir / run_id / "trajectory.jsonl",
        )
        self._runs[run_id] = state
        state.task = asyncio.create_task(
            self._execute(
                state,
                resume_session_id=thread.session_id,
                max_turns=max_turns,
                max_budget_usd=max_budget_usd,
            ),
            name=f"logpulse-{run_id}",
        )
        return state

    async def _execute(
        self,
        state: RunState,
        *,
        resume_session_id: str | None,
        max_turns: int | None,
        max_budget_usd: float | None,
    ) -> None:
        try:
            async with self._semaphore:
                state.status = "running"
                async for event in self.runner.run(
                    state.prompt,
                    session_id=resume_session_id,
                    run_id=state.run_id,
                    thread_id=state.thread_id,
                    max_turns=max_turns,
                    max_budget_usd=max_budget_usd,
                ):
                    if event.type == "done":
                        state.session_id = event.session_id or state.session_id
                        state.total_cost_usd = event.total_cost_usd
                        state.num_turns = event.num_turns
                        if event.session_id:
                            self.thread_store.record_run(
                                state.thread_id, state.run_id, session_id=event.session_id
                            )
                        if event.interrupted:
                            state.status = "interrupted"
                        elif event.is_error:
                            state.status = "failed"
                        else:
                            state.status = "completed"
                    state.publish(event)
        except asyncio.CancelledError:
            state.status = "interrupted"
            if not any(ev.type == "done" for ev in state.events):
                state.publish(
                    AgentEvent(
                        type="done",
                        run_id=state.run_id,
                        session_id=state.session_id,
                        is_error=False,
                        interrupted=True,
                    )
                )
        except Exception as exc:
            state.status = "failed"
            state.publish(AgentEvent(type="error", run_id=state.run_id, message=str(exc)))
            if not any(ev.type == "done" for ev in state.events):
                state.publish(
                    AgentEvent(
                        type="done",
                        run_id=state.run_id,
                        session_id=state.session_id,
                        is_error=True,
                        interrupted=False,
                    )
                )
        finally:
            if state.status in ("queued", "running"):
                state.status = "completed"
            state.finished_at = _utc_iso()
            state.close_subscribers()

    def get_run(self, run_id: str) -> RunState | None:
        return self._runs.get(run_id)

    async def interrupt(self, run_id: str) -> tuple[bool, str]:
        state = self._runs.get(run_id)
        if state is None:
            raise KeyError(run_id)
        if state.done_event.is_set():
            return False, state.status

        interrupted = await self.runner.interrupt(run_id)
        if not interrupted and state.task is not None and not state.task.done():
            state.task.cancel()
            interrupted = True
        return interrupted, state.status

    async def stream_events(self, run_id: str) -> AsyncIterator[str]:
        state = self._runs.get(run_id)
        if state is None:
            raise KeyError(run_id)

        queue: asyncio.Queue[AgentEvent | None] = asyncio.Queue()
        # Subscribe before snapshotting buffered events so no events are missed
        state.subscribers.append(queue)
        snapshot = list(state.events)
        already_done = state.done_event.is_set()

        try:
            sent = 0
            for ev in snapshot:
                yield ev.to_sse()
                sent += 1
            if already_done:
                return

            # Drain live events, skipping any duplicate that was already in snapshot
            seen_count = sent
            while True:
                item = await queue.get()
                if item is None:
                    break
                # Avoid duplicates if publish happened between snapshot and queue registration
                if seen_count < len(state.events) and state.events[seen_count] is item:
                    seen_count += 1
                    yield item.to_sse()
                elif item not in snapshot:
                    yield item.to_sse()
        finally:
            if queue in state.subscribers:
                state.subscribers.remove(queue)

    async def shutdown(self) -> None:
        tasks = [s.task for s in self._runs.values() if s.task is not None and not s.task.done()]
        for t in tasks:
            t.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


def create_app(
    *,
    runner: AgentRunner | None = None,
    config: LogPulseConfig | None = None,
    runs_dir: Path | None = None,
    max_concurrency: int = 2,
    use_stub: bool = False,
) -> FastAPI:
    """Create the LogPulse FastAPI agent service application."""
    cfg = config or get_config()
    effective_runs_dir = runs_dir or cfg.runs_dir
    effective_runs_dir.mkdir(parents=True, exist_ok=True)

    if runner is None:
        if use_stub:
            runner = create_stub_runner(runs_dir=effective_runs_dir)
            mode = "stub"
        else:
            # Lazily import real SDK runner factory once D1.7 is installed; fall back to stub if absent
            try:
                from logpulse.mcp_server.sdk_server import create_logpulse_runner

                runner = create_logpulse_runner(config=cfg, runs_dir=effective_runs_dir)
                mode = "live"
            except ImportError:
                runner = create_stub_runner(runs_dir=effective_runs_dir)
                mode = "stub"
    else:
        mode = "custom"

    thread_store = ThreadStore(effective_runs_dir / "threads.json")
    manager = RunManager(runner=runner, thread_store=thread_store, max_concurrency=max_concurrency)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        await manager.shutdown()

    app = FastAPI(
        title="LogPulse Agent Service",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.run_manager = manager
    app.state.thread_store = thread_store
    app.state.mode = mode

    # Dashboard (web/, D1.9): Vite dev server origin, plus the zero-cost data endpoints.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
    app.include_router(create_data_router(cfg))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "mode": app.state.mode,
            "max_concurrency": manager.max_concurrency,
        }

    @app.post("/ask", response_model=AskResponse)
    async def ask(req: AskRequest) -> AskResponse:
        state = manager.start_run(
            req.prompt,
            thread_id=req.thread_id,
            max_turns=req.max_turns,
            max_budget_usd=req.max_budget_usd,
        )
        return AskResponse(run_id=state.run_id, thread_id=state.thread_id, status=state.status)

    @app.get("/runs/{run_id}", response_model=RunSummary)
    async def get_run(run_id: str) -> RunSummary:
        state = manager.get_run(run_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
        return state.to_summary()

    @app.get("/runs/{run_id}/events")
    async def run_events(run_id: str) -> StreamingResponse:
        if manager.get_run(run_id) is None:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
        return StreamingResponse(
            manager.stream_events(run_id),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/runs/{run_id}/interrupt", response_model=InterruptResponse)
    async def interrupt_run(run_id: str) -> InterruptResponse:
        try:
            interrupted, status = await manager.interrupt(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found") from exc
        return InterruptResponse(run_id=run_id, interrupted=interrupted, status=status)

    @app.get("/threads", response_model=list[ThreadRecord])
    async def list_threads() -> list[ThreadRecord]:
        return thread_store.list_all()

    @app.get("/threads/{thread_id}", response_model=ThreadRecord)
    async def get_thread(thread_id: str) -> ThreadRecord:
        rec = thread_store.get(thread_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Thread {thread_id!r} not found")
        return rec

    return app
