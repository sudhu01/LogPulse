"""BlueGene/L adapter.

A regular line has ten whitespace-separated fields::

    label epoch date node timestamp node_repeat logger component level message

A few hundred lines lose or mangle ``node_repeat``, which shifts the columns. They are
recovered by locating the ``logger component level`` triple and flagged as irregular.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

from logpulse.config import LogPulseConfig, config
from logpulse.ingest.base import RawRecord

LEVELS = frozenset({"INFO", "WARNING", "SEVERE", "ERROR", "FATAL", "FAILURE"})
MISSING_LOCATIONS = frozenset({"-", "NULL", "UNKNOWN_LOCATION", "UNKNOWN"})

_TRIPLE = re.compile(
    r"(?:^|\s)(?P<logger>RAS|NULL)\s+(?P<component>[A-Z_]+)\s+"
    r"(?P<level>INFO|WARNING|SEVERE|ERROR|FATAL|FAILURE)(?:\s+|$)"
)
_RACK = re.compile(r"R\d{2}$")
_MIDPLANE = re.compile(r"M[0-9A-F]$")
_NODECARD = re.compile(r"N[0-9A-F]$")


def split_location(location: str) -> tuple[str | None, str | None, str | None]:
    """``R23-M1-N8-I:J18-U11`` -> ``("R23", "R23-M1", "R23-M1-N8")``."""
    if location in MISSING_LOCATIONS:
        return None, None, None
    parts = location.split(":", 1)[0].split("-")
    if not _RACK.match(parts[0]):
        return None, None, None
    rack = parts[0]
    midplane = nodecard = None
    if len(parts) > 1 and _MIDPLANE.match(parts[1]):
        midplane = f"{rack}-{parts[1]}"
        if len(parts) > 2 and _NODECARD.match(parts[2]):
            nodecard = f"{midplane}-{parts[2]}"
    return rack, midplane, nodecard


def parse_timestamp(text: str) -> datetime:
    """``2005-06-03-15.42.50.363779`` (format ``%Y-%m-%d-%H.%M.%S.%f``), read as UTC.

    Sliced by hand: ``strptime`` is far slower over millions of lines.
    """
    if len(text) != 26:
        raise ValueError(f"bad timestamp {text!r}")
    return datetime(
        int(text[0:4]),
        int(text[5:7]),
        int(text[8:10]),
        int(text[11:13]),
        int(text[14:16]),
        int(text[17:19]),
        int(text[20:26]),
        tzinfo=UTC,
    )


class BGLAdapter:
    name = "bgl"

    def __init__(self, cfg: LogPulseConfig | None = None) -> None:
        self.cfg = cfg or config

    def files(self) -> list[Path]:
        return [self.cfg.raw_dir / "bgl" / "BGL.log"]

    def parse_line(self, line: str, file: Path) -> RawRecord | None:
        parts = line.split(maxsplit=9)
        if len(parts) < 5:
            return None
        try:
            ts = parse_timestamp(parts[4])
        except ValueError:
            return None

        irregular = None
        if len(parts) >= 9 and parts[8] in LEVELS:
            logger, component, level = parts[6], parts[7], parts[8]
            message = parts[9] if len(parts) == 10 else ""
        else:
            rest = line.split(maxsplit=5)
            tail = rest[5] if len(rest) == 6 else ""
            match = _TRIPLE.search(tail)
            if match:
                logger, component, level = match["logger"], match["component"], match["level"]
                message = tail[match.end() :]
                irregular = "shifted_columns"
            else:
                logger = component = level = None
                message = tail
                irregular = "no_level"

        label_tag, location = parts[0], parts[3]
        rack, midplane, nodecard = split_location(location)
        split = self.cfg.bgl_split
        return RawRecord(
            dataset=self.name,
            split="train" if split.train_start <= ts <= split.train_end else "test",
            ts=ts,
            service=component,
            host=None if location in MISSING_LOCATIONS else location,
            rack=rack,
            midplane=midplane,
            nodecard=nodecard,
            level=level,
            logger=logger,
            message=message.rstrip(),
            label=None if label_tag == "-" else label_tag,
            irregular=irregular,
        )
