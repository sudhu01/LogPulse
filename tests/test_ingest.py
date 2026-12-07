from datetime import UTC, datetime
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from logpulse.config import LogPulseConfig
from logpulse.ingest import BGLAdapter, LogAdapter, OpenStackAdapter, RawRecord
from logpulse.ingest.bgl import split_location
from logpulse.ingest.writer import ingest_dataset, interim_path

NODE = "R02-M1-N0-C:J12-U11"
BGL_FILE = Path("BGL.log")


def bgl_line(
    tag="-", node=NODE, ts="2005-06-03-15.42.50.363779", level="INFO",
    message="instruction cache parity error corrected", component="KERNEL",
):
    return f"{tag} 1117838570 2005.06.03 {node} {ts} {node} RAS {component} {level} {message}".rstrip()


class FakeAdapter:
    name = "fake"

    def __init__(self, path: Path) -> None:
        self.path = path

    def files(self):
        return [self.path]

    def parse_line(self, line, file):
        if line == "bad":
            return None
        return RawRecord(
            dataset="fake", split="train", ts=datetime(2020, 1, 1, tzinfo=UTC), service="svc",
            level="INFO", message=line, label="boom" if line.startswith("!") else None,
        )


def test_fake_adapter_runs_through_the_writer(tmp_path):
    source = tmp_path / "fake.log"
    source.write_text("a\nbad\n!b\nc\nd\ne\n", encoding="utf-8")
    cfg = LogPulseConfig(project_root=tmp_path)
    cfg.ingest.chunk_size = 2  # force several row groups
    adapter = FakeAdapter(source)
    assert isinstance(adapter, LogAdapter)

    stats = ingest_dataset("fake", cfg, adapter)

    assert (stats["lines"], stats["events"], stats["dropped"]) == (6, 5, 1)
    assert stats["irregular_samples"]["dropped"] == ["fake.log:2: bad"]
    parquet = pq.ParquetFile(interim_path(cfg, "fake"))
    assert parquet.num_row_groups == 3
    events = parquet.read()
    assert "label" not in events.column_names
    assert events.column("event_id").to_pylist() == [0, 1, 2, 3, 4]
    labels = pq.ParquetFile(cfg.table_path("labels", "fake")).read().to_pylist()
    assert labels == [{"event_id": 1, "label": "boom"}]


def test_bgl_regular_line():
    record = BGLAdapter().parse_line(bgl_line(), BGL_FILE)
    assert record.ts == datetime(2005, 6, 3, 15, 42, 50, 363779, tzinfo=UTC)
    assert (record.service, record.logger, record.level) == ("KERNEL", "RAS", "INFO")
    assert record.host == NODE
    assert (record.rack, record.midplane, record.nodecard) == ("R02", "R02-M1", "R02-M1-N0")
    assert record.message == "instruction cache parity error corrected"
    assert record.label is None and record.irregular is None
    assert record.split == "test"


def test_bgl_alert_tag_goes_to_label_and_train_split_is_inclusive():
    adapter = BGLAdapter()
    record = adapter.parse_line(
        bgl_line(tag="KERNDTLB", ts="2005-09-30-23.59.59.999999", level="FATAL"), BGL_FILE
    )
    assert record.label == "KERNDTLB"
    assert record.split == "train"
    after = adapter.parse_line(bgl_line(ts="2005-10-01-00.00.00.000000"), BGL_FILE)
    assert after.split == "test"


def test_bgl_empty_message_is_not_irregular():
    record = BGLAdapter().parse_line(bgl_line(level="FATAL", message=""), BGL_FILE)
    assert record.message == "" and record.level == "FATAL" and record.irregular is None


@pytest.mark.parametrize(
    "line, level, message",
    [
        (
            "- 1119415930 2005.06.21 - 2005-06-21-21.52.10.214285 RAS KERNEL FATAL "
            "Kill job 20251 timed out. Block freed.",
            "FATAL",
            "Kill job 20251 timed out. Block freed.",
        ),
        (
            "- 1133447861 2005.12.01 - 2005-12-01-06.37.41.417709 time for a single instance of "
            "a correctable ddr. RAS KERNEL INFO 0 microseconds spent in the rbs signal handler",
            "INFO",
            "0 microseconds spent in the rbs signal handler",
        ),
    ],
)
def test_bgl_shifted_columns_are_recovered_and_flagged(line, level, message):
    record = BGLAdapter().parse_line(line, BGL_FILE)
    assert (record.level, record.message) == (level, message)
    assert record.service == "KERNEL"
    assert record.host is None
    assert record.irregular == "shifted_columns"


def test_bgl_unusable_line():
    assert BGLAdapter().parse_line("garbage", BGL_FILE) is None
    assert BGLAdapter().parse_line(bgl_line(ts="not-a-timestamp"), BGL_FILE) is None


@pytest.mark.parametrize(
    "location, expected",
    [
        ("R23-M1-N8-I:J18-U11", ("R23", "R23-M1", "R23-M1-N8")),
        ("R17-M0-L2", ("R17", "R17-M0", None)),
        ("R63-M0", ("R63", "R63-M0", None)),
        ("NULL", (None, None, None)),
        ("UNKNOWN_LOCATION", (None, None, None)),
    ],
)
def test_split_location(location, expected):
    assert split_location(location) == expected


REQ = "req-5a2050e7-b381-4ae9-92d2-8b08e9f9f4c0"
INSTANCE = "544fd51c-4edc-4780-baae-ba1d80a0acfc"


def os_line(service="nova-api", level="INFO", logger="nova.api", body=""):
    return f"{service}.log.2017-05-14_21:27:04 2017-05-14 19:39:01.445 25746 {level} {logger} {body}"


def openstack(tmp_path) -> OpenStackAdapter:
    cfg = LogPulseConfig(project_root=tmp_path)
    (cfg.raw_dir / "openstack").mkdir(parents=True)
    (cfg.raw_dir / "openstack" / "anomaly_labels.txt").write_text(
        f"The following VM instances have injected anomalies.\n\n{INSTANCE}\n", encoding="utf-8"
    )
    return OpenStackAdapter(cfg)


def test_openstack_api_request(tmp_path):
    body = (
        f'[{REQ} 113d 54fa - - -] 10.11.10.1 "GET /v2/x/servers/detail HTTP/1.1" '
        "status: 200 len: 1583 time: 0.1919448"
    )
    record = openstack(tmp_path).parse_line(os_line(body=body), Path("openstack_normal1.log"))
    assert record.ts == datetime(2017, 5, 14, 19, 39, 1, 445000, tzinfo=UTC)
    assert (record.service, record.host) == ("nova-api", "nova-api:25746")
    assert record.request_id == REQ
    assert (record.http_status, record.latency_s) == (200, 0.1919448)
    assert (record.split, record.instance_id, record.label) == ("normal", None, None)


def test_openstack_anomalous_instance_is_labelled(tmp_path):
    body = f"[{REQ} - - -] [instance: {INSTANCE}] Creating image"
    record = openstack(tmp_path).parse_line(
        os_line("nova-compute", body=body), Path("openstack_abnormal.log")
    )
    assert record.instance_id == INSTANCE
    assert record.message == f"[instance: {INSTANCE}] Creating image"
    assert (record.split, record.label) == ("abnormal", "anomalous_instance")


@pytest.mark.parametrize(
    "body, message",
    [
        ("Traceback (most recent call last):", "Traceback (most recent call last):"),
        (f"[instance: {INSTANCE}] boom", f"[instance: {INSTANCE}] boom"),
        ("", ""),
    ],
)
def test_openstack_lines_without_context(tmp_path, body, message):
    line = os_line("nova-compute", "ERROR", "oslo_service.periodic_task", body).rstrip()
    record = openstack(tmp_path).parse_line(line, Path("openstack_normal1.log"))
    assert record.message == message
    assert record.request_id is None
    assert record.irregular == "no_context"


def test_openstack_unusable_line(tmp_path):
    assert openstack(tmp_path).parse_line("not a nova line", Path("openstack_normal1.log")) is None
