"""
tests/test_correlation_api.py
=============================
Integration and unit tests for Multi-Camera Spatial Correlation and Activity Sequence REST API endpoints.
"""

import pytest
from fastapi.testclient import TestClient
from api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_correlation_summary_endpoint(client):
    r = client.get("/api/live/analytics/correlation/summary")
    assert r.status_code == 200
    data = r.json()
    assert "active_sequences" in data
    assert "completed_sequences" in data
    assert "high_correlation_count" in data
    assert "total_events" in data
    assert "top_correlated_pairs" in data


def test_topology_endpoints(client):
    # 1. Fetch topology graph
    r = client.get("/api/live/analytics/correlation/topology")
    assert r.status_code == 200
    topo = r.json()
    assert "total_nodes" in topo
    assert "total_edges" in topo
    assert "edges" in topo

    # 2. Add custom relationship
    new_edge = {
        "source_camera_id": "CAM_01",
        "target_camera_id": "CAM_05",
        "relationship_type": "CHOKEPOINT_PATH",
        "min_travel_time_seconds": 5.0,
        "max_travel_time_seconds": 25.0,
        "confidence": 0.88,
        "bidirectional": False,
        "notes": "Test chokepoint between 01 and 05",
    }
    r_add = client.post("/api/live/analytics/correlation/topology", json=new_edge)
    assert r_add.status_code == 200
    res_add = r_add.json()
    assert res_add["status"] == "ok"
    rel_id = res_add["relationship"]["relationship_id"]

    # 3. Update the relationship
    update_data = {
        "confidence": 0.95,
        "min_travel_time_seconds": 8.0,
        "notes": "Updated note",
    }
    r_up = client.put(f"/api/live/analytics/correlation/topology/{rel_id}", json=update_data)
    assert r_up.status_code == 200
    assert r_up.json()["relationship"]["confidence"] == 0.95

    # 4. Delete the relationship
    r_del = client.delete(f"/api/live/analytics/correlation/topology/{rel_id}")
    assert r_del.status_code == 200
    assert r_del.json()["status"] == "ok"

    # 5. Delete again should return 404
    r_del404 = client.delete(f"/api/live/analytics/correlation/topology/{rel_id}")
    assert r_del404.status_code == 404


def test_correlation_events_and_camera_endpoints(client):
    # 1. Events list
    r = client.get("/api/live/analytics/correlation/events")
    assert r.status_code == 200
    data = r.json()
    assert "events" in data
    assert "total" in data

    # 2. Camera correlations
    r_cam = client.get("/api/live/cameras/CAM_01/correlations")
    assert r_cam.status_code == 200
    cam_data = r_cam.json()
    assert cam_data["camera_id"] == "CAM_01"
    assert "correlations" in cam_data

    # 3. Acknowledge non-existent event returns 404
    r_ack404 = client.post("/api/live/analytics/correlation/events/NON_EXISTENT_EVT/acknowledge")
    assert r_ack404.status_code == 404

