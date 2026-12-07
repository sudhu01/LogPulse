"""Read-only data endpoints the dashboard's slash commands call (src/logpulse/api/data.py)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from logpulse.api.app import create_app
from logpulse.config import get_config

cfg = get_config()
needs_data = pytest.mark.skipif(
    not (cfg.evidence_dir / "anomalies.jsonl").exists(),
    reason="processed data and evidence store not built (run `logpulse pipeline` and detectors)",
)


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    runs = tmp_path_factory.mktemp("runs")
    return TestClient(create_app(use_stub=True, runs_dir=runs))


def _no_labels(payload: object) -> None:
    text = json.dumps(payload).lower()
    assert '"label"' not in text and '"is_anomaly"' not in text


@needs_data
def test_overview_has_counts_and_timeline(client: TestClient) -> None:
    r = client.get("/data/overview/bgl")
    assert r.status_code == 200
    body = r.json()
    assert body["line_count"] > 0
    assert len(body["timeline"]["n_events"]) <= 200
    assert body["timeline"]["anomalies"]
    _no_labels(body)


@needs_data
def test_anomalies_evidence_and_templates(client: TestClient) -> None:
    top = client.get("/data/anomalies/bgl", params={"limit": 3}).json()
    assert 0 < len(top["anomalies"]) <= 3
    first = top["anomalies"][0]["anomaly_id"]

    ev = client.get(f"/data/evidence/{first}").json()
    assert ev["anomaly"]["anomaly_id"] == first
    assert "explanation" in ev
    assert len(ev["sample_logs"]) <= 6
    _no_labels(ev)

    tpl = client.get("/data/templates/openstack", params={"sort": "rarity", "limit": 5}).json()
    assert len(tpl["templates"]) <= 5
    _no_labels(tpl)


@needs_data
def test_unknown_anomaly_is_404(client: TestClient) -> None:
    assert client.get("/data/evidence/A-bgl-999999").status_code == 404


def test_bad_dataset_and_limit_rejected(client: TestClient) -> None:
    assert client.get("/data/anomalies/nope").status_code == 422
    assert client.get("/data/anomalies/bgl", params={"limit": 1000}).status_code == 422


def test_findings_endpoint_shape(client: TestClient) -> None:
    r = client.get("/data/findings")
    assert r.status_code == 200
    assert set(r.json()) == {"count", "findings"}
