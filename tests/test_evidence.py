"""Tests for D1.6.1-6.2: Evidence models, JSONL store, ID minting, and verify_finding."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from logpulse.evidence.models import Anomaly, Attribution, CitedValue, Finding, Scope, TimeWindow
from logpulse.evidence.store import EvidenceStore, verify_finding


def _make_sample_anomaly(
    *,
    dataset: str = "bgl",
    detector: str = "iforest_window",
    score: float = 0.81,
    start: datetime | None = None,
    log_ids: list[int] | None = None,
) -> Anomaly:
    s = start or datetime(2005, 6, 4, 0, 20, 0, tzinfo=UTC)
    return Anomaly(
        dataset=dataset,
        detector=detector,
        scope=Scope(type="rack", id="R23"),
        window=TimeWindow(start=s, end=s + timedelta(minutes=5)),
        score=score,
        threshold=0.62,
        signal="template_mix",
        summary="Template E142 at 37x baseline",
        attributions=[
            Attribution(
                feature="tpl:E142",
                value=412.0,
                baseline=11.0,
                shap=0.34,
                template_id=142,
                description="ciod: failed to read message prefix",
            ),
            Attribution(feature="error_rate", value=0.61, baseline=0.04, shap=0.12),
        ],
        log_ids=log_ids if log_ids is not None else [88213, 88214, 88290],
        metric_refs=["bgl/rack/R23/2005-06-04T00:20/5m"],
    )


def test_evidence_store_roundtrip_and_id_minting(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path / "evidence")

    a1 = store.add_anomaly(_make_sample_anomaly(dataset="bgl"))
    a2 = store.add_anomaly(_make_sample_anomaly(dataset="bgl", score=0.92))
    a3 = store.add_anomaly(_make_sample_anomaly(dataset="openstack", score=0.75))

    assert a1.anomaly_id == "A-bgl-000001"
    assert a2.anomaly_id == "A-bgl-000002"
    assert a3.anomaly_id == "A-os-000001"

    f1 = store.add_finding(
        Finding(
            agent="explorer",
            title="Control-stream failures on R23",
            claim="Template E142 surged to 412 events on R23.",
            severity="high",
            dataset="bgl",
            anomaly_ids=[a1.anomaly_id],
            log_ids=[88213, 88290],
        )
    )
    assert f1.finding_id == "F-0001"

    # Reload from disk and verify round-trip + monotonic counters
    reloaded = EvidenceStore(tmp_path / "evidence")
    assert reloaded.get_anomaly("A-bgl-000001") is not None
    assert reloaded.get_anomaly("A-bgl-000001").score == pytest.approx(0.81)  # type: ignore[union-attr]
    assert reloaded.get_finding("F-0001") is not None

    a4 = reloaded.add_anomaly(_make_sample_anomaly(dataset="bgl"))
    assert a4.anomaly_id == "A-bgl-000003"
    f2 = reloaded.add_finding(
        Finding(agent="explorer", title="Second", claim="...", anomaly_ids=[a2.anomaly_id])
    )
    assert f2.finding_id == "F-0002"

    # Update finding status persists
    updated = reloaded.update_finding_status("F-0001", "verified", "All citations valid")
    assert updated.status == "verified"
    reloaded2 = EvidenceStore(tmp_path / "evidence")
    assert reloaded2.get_finding("F-0001").status == "verified"  # type: ignore[union-attr]


def test_verify_finding_valid_and_fabricated(tmp_path: Path) -> None:
    store = EvidenceStore(tmp_path / "evidence")
    t0 = datetime(2005, 6, 4, 0, 20, 0, tzinfo=UTC)
    anom = store.add_anomaly(_make_sample_anomaly(start=t0, log_ids=[88213, 88214, 88290]))

    # Write a small synthetic events.parquet matching the data contract
    events_path = tmp_path / "events.parquet"
    pl.DataFrame(
        {
            "event_id": [88213, 88214, 88290, 99999],
            "dataset": ["bgl", "bgl", "bgl", "bgl"],
            "ts": [
                t0 + timedelta(seconds=10),
                t0 + timedelta(seconds=30),
                t0 + timedelta(minutes=3),
                t0 + timedelta(hours=5),  # outside window!
            ],
            "service": ["APP", "APP", "APP", "KERNEL"],
            "host": ["R23-M1-N8-I:J18-U11"] * 4,
            "level": ["ERROR", "ERROR", "ERROR", "INFO"],
            "template_id": [142, 142, 142, 1],
        }
    ).write_parquet(events_path)

    # 1. Valid finding
    valid_finding = store.add_finding(
        Finding(
            agent="explorer",
            title="R23 E142 burst",
            claim="R23 emitted 412 E142 errors (score 0.81, SHAP 0.34).",
            severity="high",
            dataset="bgl",
            anomaly_ids=[anom.anomaly_id],
            log_ids=[88213, 88290],
            cited_values=[
                CitedValue(anomaly_id=anom.anomaly_id, field="score", expected=0.81),
                CitedValue(anomaly_id=anom.anomaly_id, field="attribution:tpl:E142:value", expected=412.0),
                CitedValue(anomaly_id=anom.anomaly_id, field="attribution:tpl:E142:shap", expected=0.34),
            ],
            time_window=TimeWindow(start=t0, end=t0 + timedelta(minutes=5)),
        )
    )
    res_valid = verify_finding(valid_finding.finding_id, store, events_path=events_path)
    assert res_valid.valid is True, res_valid.issues
    assert all(c.passed for c in res_valid.checks)

    # 2. Fabricated finding (bad anomaly_id, bad log_id, wrong cited value, non-overlapping window)
    fabricated = store.add_finding(
        Finding(
            agent="explorer",
            title="Fabricated incident",
            claim="Fake claim with hallucinated IDs and wrong numbers.",
            severity="critical",
            dataset="bgl",
            anomaly_ids=[anom.anomaly_id, "A-bgl-999999"],
            log_ids=[88213, 777777, 99999],
            cited_values=[
                CitedValue(anomaly_id=anom.anomaly_id, field="score", expected=0.99, tolerance=0.02),
                CitedValue(anomaly_id=anom.anomaly_id, field="attribution:tpl:E142:value", expected=9999.0),
            ],
            time_window=TimeWindow(
                start=t0 + timedelta(days=3), end=t0 + timedelta(days=3, minutes=5)
            ),
        )
    )
    res_bad = verify_finding(fabricated.finding_id, store, events_path=events_path)
    assert res_bad.valid is False
    failed_names = {c.name for c in res_bad.checks if not c.passed}
    assert "anomalies_exist" in failed_names
    assert "logs_exist" in failed_names
    assert "cited_values_match" in failed_names
    assert "time_ranges_overlap" in failed_names
