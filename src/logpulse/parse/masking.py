"""Ordered regex masking applied before template mining. Rules live in config.

Uses the native Rust scanner (`logpulse_parse_rs`) when installed, with a pure-Python
fallback (and explicit ``backend="python"`` override for A/B benchmarking).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Literal

from logpulse.config import DEFAULT_MASKS

PLACEHOLDER = "<*>"
Backend = Literal["auto", "rust", "python"]

try:
    import logpulse_parse_rs as _rs
except ImportError:  # pragma: no cover
    _rs = None


def rust_available() -> bool:
    return _rs is not None


class Masker:
    def __init__(
        self,
        rules: Iterable[tuple[str, str]] = DEFAULT_MASKS,
        *,
        backend: Backend = "auto",
    ) -> None:
        rule_list = list(rules)
        use_rust = _resolve_backend(backend) == "rust"
        self.backend: Literal["rust", "python"] = "rust" if use_rust else "python"
        if use_rust:
            assert _rs is not None
            is_default = rule_list == list(DEFAULT_MASKS)
            self._rs_masker = _rs.Masker(None if is_default else rule_list)
            self.rules = [(name, re.compile(pattern)) for name, pattern in rule_list]
        else:
            self._rs_masker = None
            self.rules = [(name, re.compile(pattern)) for name, pattern in rule_list]

    def __call__(self, message: str) -> str:
        if self._rs_masker is not None:
            return self._rs_masker(message)
        for _, pattern in self.rules:
            message = pattern.sub(PLACEHOLDER, message)
        return message


def _resolve_backend(backend: Backend) -> Literal["rust", "python"]:
    if backend == "auto":
        return "rust" if _rs is not None else "python"
    if backend == "rust":
        if _rs is None:
            raise RuntimeError(
                "Rust backend requested, but `logpulse_parse_rs` is not installed."
            )
        return "rust"
    if backend == "python":
        return "python"
    raise ValueError(f"unknown parser backend {backend!r}; expected 'auto', 'rust', or 'python'")
