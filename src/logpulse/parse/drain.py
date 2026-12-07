"""Drain3 wrapper with a masked-message cache.

Log messages repeat heavily once variables are masked, so most lines are answered from the
cache and never reach Drain3. Defaults to the native Rust implementation (`logpulse_parse_rs`)
when installed, with a pure-Python Drain3 fallback for parity checks and benchmarking.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from drain3 import TemplateMiner
from drain3.file_persistence import FilePersistence
from drain3.template_miner_config import TemplateMinerConfig

from logpulse.config import DEFAULT_MASKS, LogPulseConfig, config
from logpulse.parse.masking import PLACEHOLDER, Backend, Masker, _resolve_backend

try:
    import logpulse_parse_rs as _rs
except ImportError:  # pragma: no cover
    _rs = None

EMPTY_MESSAGE = "<empty>"


class DrainParser:
    def __init__(
        self,
        dataset: str,
        cfg: LogPulseConfig | None = None,
        sim_th: float | None = None,
        *,
        backend: Backend = "auto",
    ) -> None:
        cfg = cfg or config
        resolved_sim_th = sim_th if sim_th is not None else cfg.parse.sim_th[dataset]
        self.backend = _resolve_backend(backend)
        self.sim_th = resolved_sim_th

        if self.backend == "rust":
            assert _rs is not None
            rules = None if tuple(cfg.parse.masks) == DEFAULT_MASKS else list(cfg.parse.masks)
            self._rs_parser = _rs.DrainParser(
                depth=cfg.parse.depth,
                sim_th=resolved_sim_th,
                max_children=cfg.parse.max_children,
                rules=rules,
            )
            self.masker = Masker(cfg.parse.masks, backend="rust")
            # Backwards-compatible shim for callers reading `parser.miner.drain.sim_th`.
            self.miner = SimpleNamespace(drain=SimpleNamespace(sim_th=resolved_sim_th))
        else:
            self._rs_parser = None
            miner_config = TemplateMinerConfig()
            miner_config.drain_depth = cfg.parse.depth
            miner_config.drain_sim_th = resolved_sim_th
            miner_config.drain_max_children = cfg.parse.max_children
            miner_config.masking_instructions = []  # masking is done here, before the cache
            miner_config.profiling_enabled = False
            self.miner = TemplateMiner(config=miner_config)
            self.masker = Masker(cfg.parse.masks, backend="python")
            self._cache: dict[str, int] = {}  # masked message -> cluster ID
            self._raw_cache: dict[str, int] = {}  # exact repeats also skip masking
            self._hits = 0
            self._lookups = 0

    def add(self, message: str) -> int:
        """Return the template ID (Drain3 cluster ID) for a message."""
        if self._rs_parser is not None:
            return self._rs_parser.add(message)
        self._lookups += 1
        cluster_id = self._raw_cache.get(message)
        if cluster_id is not None:
            self._hits += 1
            return cluster_id
        masked = self.masker(message).strip() or EMPTY_MESSAGE
        cluster_id = self._cache.get(masked)
        if cluster_id is None:
            cluster_id = self.miner.add_log_message(masked)["cluster_id"]
            self._cache[masked] = cluster_id
        else:
            self._hits += 1
        self._raw_cache[message] = cluster_id
        return cluster_id

    def add_batch(self, messages: list[str]) -> list[int]:
        """Parse a batch of messages in exact order."""
        if self._rs_parser is not None:
            return self._rs_parser.add_batch(messages)
        return [self.add(m) for m in messages]

    @property
    def cache(self) -> dict[str, int]:
        if self._rs_parser is not None:
            return self._rs_parser.cache
        return self._cache

    @property
    def hits(self) -> int:
        if self._rs_parser is not None:
            return self._rs_parser.hits
        return self._hits

    @property
    def lookups(self) -> int:
        if self._rs_parser is not None:
            return self._rs_parser.lookups
        return self._lookups

    @property
    def cache_hit_rate(self) -> float:
        if self._rs_parser is not None:
            return self._rs_parser.cache_hit_rate
        return self._hits / self._lookups if self._lookups else 0.0

    def templates(self) -> dict[int, str]:
        """Final template text per ID. Templates generalise as mining proceeds."""
        if self._rs_parser is not None:
            return self._rs_parser.templates()
        return {c.cluster_id: c.get_template() for c in self.miner.drain.clusters}

    def save(self, path: Path) -> None:
        if self._rs_parser is not None:
            self._rs_parser.save(path)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        self.miner.persistence_handler = FilePersistence(str(path))
        self.miner.save_state("parse complete")


def variable_positions(template: str) -> tuple[int, ...]:
    if _rs is not None:
        return tuple(_rs.variable_positions(template))
    return tuple(i for i, token in enumerate(template.split()) if PLACEHOLDER in token)


def extract_params(message: str, positions: tuple[int, ...]) -> list[str]:
    """Original tokens at the template's variable positions.

    Masks never span whitespace, so message and template tokens line up one to one.
    """
    if not positions:
        return []
    if _rs is not None:
        return _rs.extract_params(message, list(positions))
    tokens = message.split()
    return [tokens[i] for i in positions if i < len(tokens)]
