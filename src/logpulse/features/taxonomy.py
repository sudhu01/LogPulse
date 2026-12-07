"""Event class per template, from keyword rules plus the template's usual log level.

Rules are tried in order; the first match wins. Severity words on an INFO line only raise it
to ``warning``: BGL logs many corrected hardware errors at INFO.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

EVENT_CLASSES = ("error", "warning", "restart", "timeout", "slow_request", "resource", "info")


def _rx(*patterns: str) -> re.Pattern[str]:
    return re.compile("|".join(patterns), re.IGNORECASE)


# Routine VM lifecycle and success messages that would otherwise hit "terminat" and friends.
_ROUTINE = _rx(
    r"terminating instance",
    r"destroyed successfully",
    r"spawned successfully",
    r"vm (stopped|started|paused|resumed)",
    r"shutting down",
)
_STARTUP = _rx(r"has been (re)?started")
_CORRECTED = _rx(r"\bcorrected\b", r"^CE sym\b")
_TIMEOUT = _rx(r"time[d\- ]?out", r"timeout")
_RESTART = _rx(r"restart", r"reboot", r"terminat", r"shut(ting)? ?down", r"power(ed)? (off|down)")
_RESOURCE = _rx(
    r"out of memory",
    r"no space",
    r"disk (is )?full",
    r"insufficient",
    r"not enough",
    r"quota",
    r"exhaust",
    r"cannot allocate",
    r"(memory|allocation) (allocation )?fail",
    r"resource temporarily unavailable",
)
_SLOW = _rx(r"\bslow\b", r"took too long", r"deadline exceeded", r"outlasted")
_ERROR_WORDS = _rx(r"fail", r"error", r"refused", r"unavailable")
_WARNING_WORDS = _rx(r"\bwarn")


def classify(template: str, level: str | None, error_levels: Iterable[str]) -> str:
    level = (level or "").upper()
    severe = level in set(error_levels)
    # Checked first: start-up lines echo command-line flags such as "--timeout".
    if _STARTUP.search(template):
        return "restart"
    if not severe:
        if _ROUTINE.search(template):
            return "info"
        if _CORRECTED.search(template):
            return "warning"
    if _TIMEOUT.search(template):
        return "timeout"
    if _RESOURCE.search(template):
        return "resource"
    if _RESTART.search(template):
        return "restart"
    if _SLOW.search(template):
        return "slow_request"
    if severe:
        return "error"
    if level == "WARNING" or _WARNING_WORDS.search(template) or _ERROR_WORDS.search(template):
        return "warning"
    return "info"
