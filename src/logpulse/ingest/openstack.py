"""OpenStack (nova) adapter."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path

from logpulse.config import LogPulseConfig, config
from logpulse.ingest.base import RawRecord

# Context and message are optional: traceback continuation lines carry no context, and the
# blank line ending a traceback has no message either.
LINE = re.compile(
    r"^(?P<file>\S+) (?P<date>\S+) (?P<time>\S+) (?P<pid>\d+) (?P<level>\w+) "
    r"(?P<logger>\S+)(?: (?:\[(?P<ctx>(?!instance: )[^\]]*)\] )?(?P<msg>.*))?$"
)
_REQUEST_ID = re.compile(r"req-[0-9a-f-]{36}")
_INSTANCE_ID = re.compile(r"\[instance: ([0-9a-f-]{36})\]")
_HTTP = re.compile(r"status: (\d+) len: (\d+) time: ([\d.]+)")
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")

ANOMALOUS_INSTANCE = "anomalous_instance"


class OpenStackAdapter:
    name = "openstack"

    def __init__(self, cfg: LogPulseConfig | None = None) -> None:
        self.cfg = cfg or config
        self._anomalous: frozenset[str] | None = None

    @property
    def root(self) -> Path:
        return self.cfg.raw_dir / "openstack"

    def files(self) -> list[Path]:
        names = ("openstack_normal1.log", "openstack_normal2.log", "openstack_abnormal.log")
        return [self.root / name for name in names]

    def anomalous_instances(self) -> frozenset[str]:
        """Ground truth, used only to fill the label sink."""
        if self._anomalous is None:
            path = self.root / "anomaly_labels.txt"
            lines = path.read_text(encoding="utf-8").split() if path.exists() else []
            self._anomalous = frozenset(token for token in lines if _UUID.match(token))
        return self._anomalous

    def parse_line(self, line: str, file: Path) -> RawRecord | None:
        match = LINE.match(line.rstrip())
        if not match:
            return None
        try:
            ts = datetime.fromisoformat(f"{match['date']} {match['time']}").replace(tzinfo=UTC)
        except ValueError:
            return None

        message = match["msg"] or ""
        service = match["file"].split(".log", 1)[0]
        request = _REQUEST_ID.search(match["ctx"] or "")
        instance = _INSTANCE_ID.search(message)
        instance_id = instance[1] if instance else None
        http = _HTTP.search(message) if service == "nova-api" else None
        return RawRecord(
            dataset=self.name,
            split="abnormal" if "abnormal" in file.name else "normal",
            ts=ts,
            service=service,
            host=f"{service}:{match['pid']}",
            level=match["level"],
            logger=match["logger"],
            message=message,
            request_id=request[0] if request else None,
            instance_id=instance_id,
            http_status=int(http[1]) if http else None,
            latency_s=float(http[3]) if http else None,
            label=ANOMALOUS_INSTANCE if instance_id in self.anomalous_instances() else None,
            irregular="no_context" if match["ctx"] is None else None,
        )
