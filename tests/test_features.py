"""The data pipeline end to end on a few synthetic lines, plus the taxonomy rules."""

from datetime import UTC, datetime, timedelta

import pyarrow.parquet as pq
import pytest

from logpulse.config import LogPulseConfig
from logpulse.features.pipeline import build_features
from logpulse.features.plots import make_plots
from logpulse.features.taxonomy import EVENT_CLASSES, classify
from logpulse.ingest.profile import profile_dataset
from logpulse.ingest.writer import ingest_dataset
from logpulse.parse.templates import parse_dataset
from logpulse.store.duck import (
    connect,
    events_by_id,
    query_events,
    query_metrics,
    query_templates,
)

NODE_A = "R00-M0-N0-C:J02-U01"
NODE_B = "R01-M1-N3-C:J04-U11"
VM_1 = "11111111-1111-1111-1111-111111111111"
VM_2 = "22222222-2222-2222-2222-222222222222"


def bgl_line(when: datetime, node: str, level: str, message: str, tag: str = "-") -> str:
    stamp = when.strftime("%Y-%m-%d-%H.%M.%S.%f")
    return f"{tag} 0 2005.01.01 {node} {stamp} {node} RAS KERNEL {level} {message}"


def os_line(when: str, service: str, level: str, body: str) -> str:
    return f"{service}.log.1 {when} 100 {level} nova.x [req-{VM_1} - - -] {body}"


@pytest.fixture(scope="module")
def cfg(tmp_path_factory) -> LogPulseConfig:
    root = tmp_path_factory.mktemp("project")
    cfg = LogPulseConfig(project_root=root)
    cfg.ingest.chunk_size = 4

    june = datetime(2005, 6, 10, 12, 0, tzinfo=UTC)
    july = datetime(2005, 7, 10, 12, 0, tzinfo=UTC)
    bgl = [
        bgl_line(june, NODE_A, "FATAL", "data TLB error interrupt", "KERNDTLB"),
        bgl_line(june + timedelta(seconds=1), NODE_A, "INFO", "generating core.1"),
    ]
    # Four train windows, an hour apart, with 2, 4, 6 and 8 lines.
    for hour, count in enumerate((2, 4, 6, 8)):
        bgl += [
            bgl_line(july + timedelta(hours=hour, seconds=i), NODE_B, "INFO", f"generating core.{i}")
            for i in range(count)
        ]
    (cfg.raw_dir / "bgl").mkdir(parents=True)
    (cfg.raw_dir / "bgl" / "BGL.log").write_text("\n".join(bgl) + "\n", encoding="utf-8")

    def api(when: str, latency: float, status: int = 200) -> str:
        body = f'10.0.0.1 "GET /v2/servers HTTP/1.1" status: {status} len: 10 time: {latency}'
        return os_line(when, "nova-api", "INFO", body)

    def vm(when: str, instance: str, text: str) -> str:
        return os_line(when, "nova-compute", "INFO", f"[instance: {instance}] {text}")

    files = {
        "openstack_normal1.log": [
            api("2017-05-16 00:00:00.000", 0.2),
            vm("2017-05-16 00:00:01.000", VM_1, "VM Started (Lifecycle Event)"),
            vm("2017-05-16 00:00:02.000", VM_1, "VM Paused (Lifecycle Event)"),
        ],
        "openstack_normal2.log": [api("2017-05-16 00:10:00.000", 0.4)],
        # Dated before the normal files, as in the real dataset.
        "openstack_abnormal.log": [
            api("2017-05-14 00:00:00.000", 0.3, 503),
            vm("2017-05-14 00:00:01.000", VM_2, "VM Started (Lifecycle Event)"),
            os_line("2017-05-14 00:00:02.000", "nova-compute", "ERROR", "Something new broke"),
        ],
    }
    directory = cfg.raw_dir / "openstack"
    directory.mkdir(parents=True)
    for name, lines in files.items():
        (directory / name).write_text("\n".join(lines) + "\n", encoding="utf-8")

    for dataset in cfg.datasets:
        ingest_dataset(dataset, cfg)
        profile_dataset(dataset, cfg)
        parse_dataset(dataset, cfg)
        build_features(dataset, cfg)
    return cfg


@pytest.mark.parametrize(
    "template, level, expected",
    [
        ("data TLB error interrupt", "FATAL", "error"),
        ("instruction cache parity error corrected", "INFO", "warning"),
        ("Lustre mount FAILED : <*>", "INFO", "warning"),
        ("rts: kernel terminated for reason <*>", "FATAL", "restart"),
        ("ciodb has been restarted.", "INFO", "restart"),
        ("mmcs_db_server has been started: --timeout <*>", "INFO", "restart"),
        ("Ido packet timeout", "ERROR", "timeout"),
        ("Error creating node map Cannot allocate memory", "FATAL", "resource"),
        ("[instance: <*>] Terminating instance", "INFO", "info"),
        ("[instance: <*>] VM Stopped (Lifecycle Event)", "INFO", "info"),
        ("Unknown base file: <*>", "WARNING", "warning"),
        ("request was slow", "INFO", "slow_request"),
        ("generating core.<*>", "INFO", "info"),
    ],
)
def test_classify(template, level, expected):
    assert classify(template, level, ("ERROR", "FATAL")) == expected


def test_events_and_templates(cfg):
    con = connect(cfg)
    counts = dict(con.execute("SELECT dataset, count(*) FROM events GROUP BY 1").fetchall())
    assert counts == {"bgl": 22, "openstack": 7}
    classes = [r[0] for r in con.execute("SELECT event_class FROM templates").fetchall()]
    assert classes and all(c in EVENT_CLASSES for c in classes)
    top = query_templates(con, "bgl", limit=1)[0]
    assert (top["template"], top["count"], top["services"]) == (
        "generating core.<*>", 21, ["KERNEL"],
    )


def test_labels_are_not_reachable(cfg):
    con = connect(cfg)
    assert "labels" not in {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    for view in ("events", "templates", "window_metrics", "sessions"):
        assert "label" not in {r[0] for r in con.execute(f"DESCRIBE {view}").fetchall()}


def test_standard_queries(cfg):
    con = connect(cfg)
    june = datetime(2005, 6, 1, tzinfo=UTC), datetime(2005, 7, 1, tzinfo=UTC)
    assert len(query_events(con, "bgl", start=june[0], end=june[1])) == 2
    assert len(query_events(con, "bgl", host=NODE_B, limit=100)) == 20
    assert len(query_events(con, "bgl", level="FATAL")) == 1
    assert [e["message"] for e in query_events(con, "bgl", text="tlb")] == [
        "data TLB error interrupt"
    ]
    assert len(query_events(con, "openstack", instance_id=VM_1)) == 2
    assert [e["event_id"] for e in events_by_id(con, "bgl", [1, 0])] == [0, 1]


def test_window_metrics_add_up(cfg):
    con = connect(cfg)
    for size in ("1m", "5m", "1h"):
        total, new, errors = con.execute(
            "SELECT sum(n_events), sum(n_new_templates), sum(n_error) FROM window_metrics "
            "WHERE dataset = 'bgl' AND scope_type = 'global' AND window_size = ?",
            [size],
        ).fetchone()
        assert (total, new, errors) == (22, 2, 1)
    scopes = con.execute(
        "SELECT DISTINCT scope_type FROM window_metrics WHERE dataset = 'bgl' ORDER BY 1"
    ).fetchall()
    assert [s[0] for s in scopes] == ["global", "rack", "service"]


def test_baselines_use_train_only_and_rolling_excludes_the_current_window(cfg):
    rows = query_metrics(connect(cfg), "bgl", metric="n_events", window_size="1h")
    june, july = rows[0], rows[1:]
    # Train windows hold 2, 4, 6, 8 lines: median 5, MAD 2. June is scored against them too.
    assert {(r["n_events_median"], r["n_events_mad"]) for r in rows} == {(5.0, 2.0)}
    assert june["n_events_roll_median"] is None
    assert [r["n_events_roll_median"] for r in july] == [2.0, 2.0, 2.0, 3.0]


def test_latency_5xx_and_history_order(cfg):
    con = connect(cfg)
    row = con.execute(
        "SELECT latency_p50, latency_max, http_5xx, n_new_templates FROM window_metrics "
        "WHERE dataset = 'openstack' AND window_size = '1h' AND scope_type = 'global' "
        "AND split = 'abnormal'"
    ).fetchone()
    # Only the unseen error line is new, although this capture is dated before the normal one.
    assert row == (0.3, 0.3, 1, 1)


def test_matrices(cfg):
    directory = cfg.processed_dir / "matrices" / "dataset=openstack"
    counts = pq.ParquetFile(directory / "counts_global_1h.parquet").read().to_pylist()
    props = pq.ParquetFile(directory / "props_global_1h.parquet").read().to_pylist()
    abnormal = next(r for r in counts if r["split"] == "abnormal")
    features = [k for k in abnormal if k.startswith("t") or k == "other"]
    assert abnormal["other"] == 1  # the template never seen in the normal split
    assert sum(abnormal[k] for k in features) == 3
    for row in props:
        assert sum(row[k] for k in features) == pytest.approx(1.0)


def test_sessions(cfg):
    con = connect(cfg)
    rows = con.execute(
        "SELECT session_id, split, template_seq, event_ids FROM sessions "
        "WHERE dataset = 'openstack' ORDER BY session_id"
    ).fetchall()
    assert [(r[0], r[1], len(r[2])) for r in rows] == [(VM_1, "normal", 2), (VM_2, "abnormal", 1)]
    assert rows[0][2][0] != rows[0][2][1]  # Started and Paused are separate templates
    node = con.execute(
        "SELECT count(*), sum(len(event_ids)) FROM sessions WHERE dataset = 'bgl'"
    ).fetchone()
    assert node == (5, 22)


def test_reports_and_plots(cfg):
    assert "Labelled events: 1 " in (cfg.reports_dir / "profile_bgl.md").read_text("utf-8")
    paths = make_plots(cfg.datasets, cfg)
    assert len(paths) == 4 and all(p.stat().st_size > 0 for p in paths)
