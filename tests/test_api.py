"""API-level tests using FastAPI's TestClient — requires trained models,
same skip behavior as test_predict.py."""

import pytest
from fastapi.testclient import TestClient

from nids.config import MODEL_ARTIFACT_PATHS

pytestmark = pytest.mark.skipif(
    not MODEL_ARTIFACT_PATHS["binary_model"].exists(),
    reason="No trained model artifacts found — run `python -m nids.train` first.",
)


@pytest.fixture(scope="module")
def client():
    from api.main import app
    return TestClient(app)


def test_root(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert "endpoints" in resp.json()


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["n_features"] > 0


def test_metrics(client):
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "champion_binary_model" in resp.json()


def test_predict_endpoint(client, sample_normal_record):
    resp = client.post("/v1/predict", json=sample_normal_record)
    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] in ("normal", "anomaly")


def test_predict_endpoint_flags_dos(client, sample_dos_record):
    resp = client.post("/v1/predict", json=sample_dos_record)
    assert resp.status_code == 200
    assert resp.json()["is_attack"] is True


def test_predict_batch_endpoint(client, sample_normal_record, sample_dos_record):
    resp = client.post("/v1/predict/batch", json={"records": [sample_normal_record, sample_dos_record]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"]["total"] == 2
    assert len(body["results"]) == 2


def test_predict_batch_rejects_empty(client):
    resp = client.post("/v1/predict/batch", json={"records": []})
    assert resp.status_code == 400


def test_explain_endpoint(client, sample_dos_record):
    resp = client.post("/v1/explain", json=sample_dos_record)
    assert resp.status_code == 200
    assert resp.json()["supported"] is True


def test_predict_with_defaults_only(client):
    resp = client.post("/v1/predict", json={})
    assert resp.status_code == 200
