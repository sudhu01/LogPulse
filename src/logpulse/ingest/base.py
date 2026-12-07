"""Adapter protocol and the record every adapter produces (ARCHITECTURE §4.1)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol, runtime_checkable


@dataclass(slots=True)
class RawRecord:
    """One log line, before template mining.

    ``label`` is ground truth: the writer routes it to the label sink and never into events.
    ``irregular`` names what was unusual about a line that was still recovered.
    """

    dataset: str
    split: str
    ts: datetime
    service: str | None
    level: str | None
    message: str
    host: str | None = None
    rack: str | None = None
    midplane: str | None = None
    nodecard: str | None = None
    logger: str | None = None
    request_id: str | None = None
    instance_id: str | None = None
    http_status: int | None = None
    latency_s: float | None = None
    label: str | None = None
    irregular: str | None = None


@runtime_checkable
class LogAdapter(Protocol):
    name: str

    def files(self) -> list[Path]:
        """Input files, in the order event IDs should be assigned."""
        ...

    def parse_line(self, line: str, file: Path) -> RawRecord | None:
        """Parse one line (no trailing newline). ``None`` means the line is unusable."""
        ...
