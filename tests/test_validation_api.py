"""
tests/test_validation_api.py
Stage 12.3.5: Validation, Calibration & Diagnostics REST API Endpoints Tests
"""

import pytest
from fastapi.testclient import TestClient
from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_get_validation_summary(client):
    r = client.get("/api/live/analytics/validation/summary")
    assert r.status_code == 200
    data = r.json()
    assert "run_id" in data
    assert "metrics" in data
    assert "confusion_matrix" in data
    assert data["is_synthetic"] is True
    assert "scientific_disclaimer" in data
    m = data["metrics"]
    assert "precision" in m
    assert "recall" in m
    assert "f1_score" in m
    assert "false_positive_rate" in m


def test_get_validation_results(client):
    r = client.get("/api/live/analytics/validation/results")
    assert r.status_code == 200
    data = r.json()
    assert "run_id" in data
    assert "scenario_results" in data
    scenarios = data["scenario_results"]
    assert len(scenarios) == 8
    for sc in scenarios:
        assert "scenario_id" in sc
        assert "status" in sc
        assert "expected_outcome" in sc
        assert "actual_outcome" in sc
        assert "classification" in sc


def test_get_validation_history(client):
    r = client.get("/api/live/analytics/validation/history?limit=10")
    assert r.status_code == 200
    data = r.json()
    assert "history" in data
    assert isinstance(data["history"], list)


def test_run_validation_suite(client):
    payload = {"executed_by": "AutomatedTestRunner"}
    r = client.post("/api/live/analytics/validation/run", json=payload)
    assert r.status_code == 200
    data = r.json()
    assert data["is_synthetic"] is True
    assert data["total_scenarios"] == 8
    assert data["passed_scenarios"] == 8
    assert data["failed_scenarios"] == 0
    assert data["metrics"]["f1_score"] == 1.0


def test_get_calibration_config(client):
    r = client.get("/api/live/analytics/validation/config")
    assert r.status_code == 200
    data = r.json()
    assert "temporal_matching_window" in data
    assert "expected_min_travel_time" in data
    assert "expected_max_travel_time" in data
    assert "correlation_confidence_threshold" in data


def test_update_calibration_config_valid(client):
    update_payload = {
        "temporal_matching_window": 35.0,
        "correlation_confidence_threshold": 55.0,
        "updated_by": "Test Operator",
    }
    r = client.put("/api/live/analytics/validation/config", json=update_payload)
    assert r.status_code == 200
    res = r.json()
    assert res["status"] == "ok"
    assert res["config"]["temporal_matching_window"] == 35.0
    assert res["config"]["correlation_confidence_threshold"] == 55.0
    assert res["config"]["updated_by"] == "Test Operator"


def test_update_calibration_config_invalid_boundaries(client):
    # Confidence > 100
    bad_payload = {"correlation_confidence_threshold": 120.0}
    r = client.put("/api/live/analytics/validation/config", json=bad_payload)
    assert r.status_code in (400, 422)

    # Negative matching window
    bad_payload2 = {"temporal_matching_window": -5.0}
    r2 = client.put("/api/live/analytics/validation/config", json=bad_payload2)
    assert r2.status_code in (400, 422)


def test_reset_calibration_config(client):
    r = client.post("/api/live/analytics/validation/config/reset", json={"updated_by": "ResetTest"})
    assert r.status_code == 200
    res = r.json()
    assert res["status"] == "ok"
    assert res["config"]["temporal_matching_window"] == 30.0
    assert res["config"]["expected_min_travel_time"] == 2.0


def test_correlation_diagnostics_all(client):
    r = client.get("/api/live/analytics/correlation/diagnostics")
    assert r.status_code == 200
    data = r.json()
    assert "total_diagnostics_evaluated" in data
    assert "diagnostics" in data


def test_correlation_diagnostics_pairwise(client):
    r = client.get("/api/live/analytics/correlation/diagnostics?source_id=CAM_01&target_id=CAM_02")
    assert r.status_code == 200
    data = r.json()
    assert data["source_camera_id"] == "CAM_01"
    assert data["target_camera_id"] == "CAM_02"
    assert "diagnostics" in data
    assert "code" in data["diagnostics"]

