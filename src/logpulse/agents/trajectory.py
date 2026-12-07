"""JSONL trajectory logger for agent runs (D1.8.4, ARCHITECTURE §9)."""

from __future__ import annotations

from pathlib import Path

from logpulse.agents.events import AgentEvent


class TrajectoryLogger:
    """Appends every `AgentEvent` for a run to `runs/<run_id>/trajectory.jsonl`."""

    def __init__(self, runs_dir: Path | str, run_id: str) -> None:
        self.runs_dir = Path(runs_dir)
        self.run_id = run_id
        self.run_dir = self.runs_dir / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.run_dir / "trajectory.jsonl"

    def log(self, event: AgentEvent) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(event.model_dump_json(exclude_none=True) + "\n")

    def read_all(self) -> list[AgentEvent]:
        return load_trajectory(self.path)


def load_trajectory(path: Path | str) -> list[AgentEvent]:
    """Read back all `AgentEvent` records from a `trajectory.jsonl` file."""
    file_path = Path(path)
    if not file_path.exists():
        return []
    events: list[AgentEvent] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            events.append(AgentEvent.model_validate_json(line))
    return events
