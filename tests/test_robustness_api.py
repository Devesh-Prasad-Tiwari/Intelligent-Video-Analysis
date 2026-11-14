"""
Tests for Stage 12.3.6 Environmental Robustness REST Endpoints in api/main.py
Verifies:
- GET /live/analytics/robustness/summary
- GET /live/analytics/robustness/scenarios
- GET /live/analytics/robustness/history
- POST /live/analytics/robustness/run
- GET /live/analytics/robustness/diagnostics
- GET /live/analytics/robustness/camera-health
- GET /live/analytics/robustness/config
- PUT /live/analytics/robustness/config
"""

import pytest
from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)


def test_get_robustness_scenarios_endpoint():
    resp = client.get("/api/live/analytics/robustness/scenarios")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_scenarios"] == 10
    assert len(data["scenarios"]) == 10


def test_get_robustness_summary_endpoint():
    resp = client.get("/api/live/analytics/robustness/summary")
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_synthetic"] is True
    assert "scientific_disclaimer" in data
    assert "total_scenarios" in data


def test_run_robustness_suite_endpoint():
    resp = client.post("/api/live/analytics/robustness/run", json={"intensity": 0.5, "seed": 42})
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_scenarios"] == 10
    assert data["passed_scenarios"] == 10
    assert "suite_robustness_score" in data


def test_get_robustness_history_endpoint():
    resp = client.get("/api/live/analytics/robustness/history?limit=5")
    assert resp.status_code == 200
    data = resp.json()
    assert "history" in data
    assert isinstance(data["history"], list)


def test_get_camera_health_endpoint():
    resp = client.get("/api/live/analytics/robustness/camera-health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_cameras"] >= 1
    assert "summary_counts" in data
    assert "HEALTHY" in data["summary_counts"]


def test_get_environmental_diagnostics_endpoint():
    resp = client.get("/api/live/analytics/robustness/diagnostics")
    assert resp.status_code == 200
    data = resp.json()
    assert "diagnostics" in data


def test_robustness_config_endpoints():
    get_resp = client.get("/api/live/analytics/robustness/config")
    assert get_resp.status_code == 200
    cfg = get_resp.json()
    assert "default_intensity" in cfg

    put_resp = client.put("/api/live/analytics/robustness/config", json={"default_intensity": 0.6})
    assert put_resp.status_code == 200
    updated = put_resp.json()
    assert updated["default_intensity"] == 0.6

