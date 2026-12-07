"""Process-scoped ToolContext caching DuckDB views, EvidenceStore, and the Knowledge Graph."""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import duckdb
import networkx as nx

from logpulse.config import LogPulseConfig, get_config
from logpulse.evidence.store import EvidenceStore
from logpulse.graph.build import load_graph
from logpulse.store.duck import connect


class ToolContext:
    """Shared read/write handles for `logpulse.tools`, loaded lazily once per process."""

    def __init__(
        self,
        config: LogPulseConfig | None = None,
        *,
        con: duckdb.DuckDBPyConnection | None = None,
        evidence_store: EvidenceStore | None = None,
        graph: nx.MultiDiGraph | None = None,
    ) -> None:
        self.config = config or get_config()
        self._con = con
        self._evidence_store = evidence_store
        self._graph = graph
        self._lock = threading.RLock()

    @property
    def con(self) -> duckdb.DuckDBPyConnection:
        with self._lock:
            if self._con is None:
                self._con = connect(self.config)
            return self._con

    @contextmanager
    def connection(self) -> Iterator[duckdb.DuckDBPyConnection]:
        """Thread-safe DuckDB access that sees both persistent views and registered temp tables."""
        with self._lock:
            yield self.con

    @property
    def evidence_store(self) -> EvidenceStore:
        with self._lock:
            if self._evidence_store is None:
                self._evidence_store = EvidenceStore(self.config.evidence_dir)
            return self._evidence_store

    @property
    def graph(self) -> nx.MultiDiGraph:
        with self._lock:
            if self._graph is None:
                graph_path: Path = self.config.graph_path
                if not graph_path.exists():
                    raise FileNotFoundError(
                        f"Knowledge graph not found at {graph_path}. Run 'logpulse graph' first."
                    )
                self._graph = load_graph(graph_path)
            return self._graph

    def has_view(self, view_name: str) -> bool:
        with self.connection() as cur:
            rows = cur.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_name = ?",
                [view_name],
            ).fetchall()
            return len(rows) > 0

    def lookup_events(
        self,
        event_ids: list[int],
        dataset: str | None = None,
    ) -> dict[int, dict[str, Any]]:
        """Event lookup adapter for `verify_finding` (never accesses labels)."""
        if not event_ids or not self.has_view("events"):
            return {}
        with self.connection() as cur:
            marks = ", ".join("?" * len(event_ids))
            where = f"event_id IN ({marks})"
            params: list[Any] = [int(i) for i in event_ids]
            if dataset is not None:
                where += " AND dataset = ?"
                params.append(dataset)
            rows = cur.execute(
                f"SELECT event_id, dataset, ts, service, host, level, template_id "
                f"FROM events WHERE {where}",
                params,
            ).fetchall()
            out: dict[int, dict[str, Any]] = {}
            for row in rows:
                out[int(row[0])] = {
                    "event_id": int(row[0]),
                    "dataset": row[1],
                    "ts": row[2],
                    "service": row[3],
                    "host": row[4],
                    "level": row[5],
                    "template_id": row[6],
                }
            return out

    def close(self) -> None:
        with self._lock:
            if self._con is not None:
                self._con.close()
                self._con = None


_DEFAULT_CONTEXT: ToolContext | None = None
_DEFAULT_LOCK = threading.Lock()


def get_default_context(config: LogPulseConfig | None = None) -> ToolContext:
    """Return the process-wide default `ToolContext` (or build a new one for custom config)."""
    if config is not None:
        return ToolContext(config=config)
    global _DEFAULT_CONTEXT
    with _DEFAULT_LOCK:
        if _DEFAULT_CONTEXT is None:
            _DEFAULT_CONTEXT = ToolContext()
        return _DEFAULT_CONTEXT


def set_default_context(ctx: ToolContext | None) -> None:
    global _DEFAULT_CONTEXT
    with _DEFAULT_LOCK:
        _DEFAULT_CONTEXT = ctx
