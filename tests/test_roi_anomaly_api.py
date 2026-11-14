"""
tests/test_roi_anomaly_api.py
=============================
Integration tests for Stage 12.3.8: ROI-Aware Anomaly Intelligence & Spatial Event Localization API endpoints.
Verifies:
  - GET /api/live/cameras/{camera_id}/rois/{roi_id}/baseline
  - POST /api/live/cameras/{camera_id}/rois/{roi_id}/baseline/reset
  - GET /api/live/cameras/{camera_id}/rois/{roi_id}/anomaly
  - GET /api/live/cameras/{camera_id}/rois/{roi_id}/anomaly/history
  - GET /api/live/analytics/roi-anomalies/summary
  - GET /api/live/analytics/roi-anomalies/events
  - GET /api/live/analytics/roi-anomalies/events/{event_id}
  - POST /api/live/analytics/roi-anomalies/events/{event_id}/acknowledge
  - GET /api/live/analytics/roi-correlation/summary
  - GET /api/live/analytics/roi-correlation/events
  - POST /api/live/analytics/roi-anomalies/validation/run
"""

import datetime
import pytest
from fastapi.testclient import TestClient
from api.main import app, motion_analytics_manager


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_roi_baseline_and_reset_endpoints(client):
    """Test retrieval and controlled reset of an ROI baseline via REST API."""
    cam_id = "CAM_01"

    # Clean existing test ROIs if any
    list_res = client.get(f"/api/live/cameras/{cam_id}/rois")
    if list_res.status_code == 200:
        for r in list_res.json().get("rois", []):
            if "Perimeter Gate Test Alpha" in r.get("name", ""):
                client.delete(f"/api/live/cameras/{cam_id}/rois/{r['roi_id']}")

    # 1. Create a monitored ROI via API
    poly = [[0.1, 0.1], [0.7, 0.1], [0.7, 0.7], [0.1, 0.7]]
    create_res = client.post(
        f"/api/live/cameras/{cam_id}/rois",
        json={
            "name": "Perimeter Gate Test Alpha",
            "polygon": poly,
            "region_type": "MONITORED",
            "sensitivity": 1.0,
            "enabled": True,
        },
    )
    assert create_res.status_code == 201
    roi_id = create_res.json()["roi_id"]

    # 2. Seed baseline tracker via motion_analytics_manager
    tracker = motion_analytics_manager.roi_baseline_manager.get_or_create_tracker(
        camera_id=cam_id,
        roi_id=roi_id,
        roi_name="Perimeter Gate Test Alpha",
        roi_version=1,
        region_type="MONITORED",
    )
    for _ in range(45):
        tracker.update(12.0)

    # 3. Query baseline endpoint
    res = client.get(f"/api/live/cameras/{cam_id}/rois/{roi_id}/baseline")
    assert res.status_code == 200
    data = res.json()
    assert data["camera_id"] == cam_id
    assert data["roi_id"] == roi_id
    assert data["learning_status"] == "READY"
    assert data["observations"] >= 30

    # 4. Reset baseline endpoint
    reset_res = client.post(
        f"/api/live/cameras/{cam_id}/rois/{roi_id}/baseline/reset",
        json={"reset_reason": "Camera recalibrated after maintenance"},
    )
    assert reset_res.status_code == 200
    reset_data = reset_res.json()
    assert reset_data["status"] == "reset"
    assert "maintenance" in reset_data["reason"]

    # 5. Query after reset -> observations reset to 0, status INIT
    res2 = client.get(f"/api/live/cameras/{cam_id}/rois/{roi_id}/baseline")
    assert res2.status_code == 200
    assert res2.json()["observations"] == 0
    assert res2.json()["learning_status"] == "INIT"

    # 6. Non-existent ROI returns 404
    bad_res = client.get(f"/api/live/cameras/{cam_id}/rois/nonexistent_roi/baseline")
    assert bad_res.status_code == 404


def test_roi_anomaly_and_history_endpoints(client):
    """Test retrieval of latest anomaly evaluation and history for an ROI."""
    cam_id = "CAM_02"

    # Clean existing test ROIs if any
    list_res = client.get(f"/api/live/cameras/{cam_id}/rois")
    if list_res.status_code == 200:
        for r in list_res.json().get("rois", []):
            if "Watchtower North Test" in r.get("name", ""):
                client.delete(f"/api/live/cameras/{cam_id}/rois/{r['roi_id']}")

    # 1. Create a high priority ROI via API
    poly = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
    create_res = client.post(
        f"/api/live/cameras/{cam_id}/rois",
        json={
            "name": "Watchtower North Test",
            "polygon": poly,
            "region_type": "HIGH_PRIORITY",
            "sensitivity": 1.2,
            "enabled": True,
        },
    )
    assert create_res.status_code == 201
    roi_id = create_res.json()["roi_id"]

    # 2. Update anomaly manager with assessments
    b_stats = {
        "rolling_median": 10.0,
        "mad": 1.5,
        "std": 2.0,
        "learning_status": "READY",
        "observations": 50,
        "roi_version": 1,
    }
    motion_analytics_manager.roi_anomaly_manager.evaluate_roi(
        camera_id=cam_id,
        roi_id=roi_id,
        raw_energy=45.0,
        baseline_stats=b_stats,
        roi_name="Watchtower North Test",
        region_type="HIGH_PRIORITY",
        sensitivity=1.2,
    )

    # 3. Query latest anomaly
    res = client.get(f"/api/live/cameras/{cam_id}/rois/{roi_id}/anomaly")
    assert res.status_code == 200
    data = res.json()
    assert data["camera_id"] == cam_id
    assert data["roi_id"] == roi_id
    assert "robust_z_score" in data
    assert "operational_score" in data
    assert data["anomaly_level"] in ("MODERATE_DEVIATION", "HIGH_DEVIATION")

    # 4. Query history
    res_hist = client.get(f"/api/live/cameras/{cam_id}/rois/{roi_id}/anomaly/history?limit=10")
    assert res_hist.status_code == 200
    hist_data = res_hist.json()
    assert hist_data["camera_id"] == cam_id
    assert hist_data["total_records"] >= 1
    assert len(hist_data["history"]) >= 1


def test_roi_anomaly_summary_and_events_endpoints(client):
    """Test aggregate ROI anomaly summary, event listing, retrieval, and acknowledgement."""
    # Record mock ROI anomaly event via process_assessment
    assessment = {
        "camera_id": "CAM_03",
        "roi_id": "roi_test_api_03",
        "roi_name": "Ridge Route",
        "region_type": "MONITORED",
        "roi_version": 1,
        "raw_energy": 55.0,
        "operational_score": 55.0,
        "robust_z_score": 4.2,
        "baseline_deviation": 45.0,
        "anomaly_level": "HIGH_DEVIATION",
        "temporal_state": "SUSTAINED_DEVIATION",
        "is_sustained_anomaly": True,
        "sustained_duration_sec": 1.0,
        "explanation": "Sustained motion energy exceeded threshold",
        "timestamp": datetime.datetime.now().isoformat(),
    }
    evt = motion_analytics_manager.roi_event_manager.process_assessment(assessment)
    assert evt is not None
    event_id = evt["event_id"]

    # 1. Summary endpoint
    res_sum = client.get("/api/live/analytics/roi-anomalies/summary")
    assert res_sum.status_code == 200
    sum_data = res_sum.json()
    assert "total_monitored_rois" in sum_data
    assert "active_sustained_anomalies" in sum_data
    assert "active_events" in sum_data

    # 2. Events list endpoint
    res_evts = client.get("/api/live/analytics/roi-anomalies/events?limit=50")
    assert res_evts.status_code == 200
    evts_data = res_evts.json()
    assert evts_data["total"] >= 1
    ids = [e["event_id"] for e in evts_data["events"]]
    assert event_id in ids

    # 3. Specific event detail endpoint
    res_single = client.get(f"/api/live/analytics/roi-anomalies/events/{event_id}")
    assert res_single.status_code == 200
    assert res_single.json()["event_id"] == event_id
    assert res_single.json()["camera_id"] == "CAM_03"
    assert res_single.json()["roi_id"] == "roi_test_api_03"

    # 4. Acknowledge event
    ack_payload = {
        "acknowledged_by": "Senior Officer",
        "note": "Perimeter patrol dispatched to verify Ridge Route",
    }
    res_ack = client.post(f"/api/live/analytics/roi-anomalies/events/{event_id}/acknowledge", json=ack_payload)
    assert res_ack.status_code == 200
    ack_data = res_ack.json()
    assert ack_data["status"] == "ACKNOWLEDGED"
    assert ack_data["acknowledged_by"] == "Senior Officer"
    assert "patrol dispatched" in ack_data["acknowledgement_note"]

    # 5. Non-existent event returns 404
    bad_ack = client.post("/api/live/analytics/roi-anomalies/events/nonexistent_evt_999/acknowledge", json=ack_payload)
    assert bad_ack.status_code == 404


def test_roi_correlation_endpoints(client):
    """Test ROI-annotated cross-camera correlation endpoints."""
    # 1. Summary
    res_sum = client.get("/api/live/analytics/roi-correlation/summary")
    assert res_sum.status_code == 200
    sum_data = res_sum.json()
    assert "total_correlation_events" in sum_data
    assert "roi_localized_events" in sum_data

    # 2. Events list
    res_evts = client.get("/api/live/analytics/roi-correlation/events?limit=10")
    assert res_evts.status_code == 200
    assert "events" in res_evts.json()
    assert isinstance(res_evts.json()["events"], list)


def test_roi_validation_suite_endpoint(client):
    """Test execution of the 10-scenario synthetic validation suite via REST API."""
    res = client.post("/api/live/analytics/roi-anomalies/validation/run", json={"seed": 42})
    assert res.status_code == 200
    val_data = res.json()
    assert val_data["total_scenarios"] == 10
    assert val_data["passed_scenarios"] == 10
    assert len(val_data["scenarios"]) == 10
    assert val_data["suite_precision"] >= 0.95
    assert val_data["suite_recall"] >= 0.95
    assert val_data["excluded_suppression_rate"] >= 0.95
