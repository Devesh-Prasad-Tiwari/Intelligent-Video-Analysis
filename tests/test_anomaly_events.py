"""
tests/test_anomaly_events.py
============================
Unit tests for Anomaly Event Management and Persistence (Stage 12.3.3).
"""

import os
import tempfile
import pytest

from api.anomaly_events import AnomalyEventManager


@pytest.fixture
def temp_event_mgr():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        temp_db = tf.name
    mgr = AnomalyEventManager(db_path=temp_db)
    yield mgr
    if os.path.exists(temp_db):
        try:
            os.remove(temp_db)
        except Exception:
            pass


def test_event_lifecycle_sustained_only(temp_event_mgr):
    mgr = temp_event_mgr

    # 1. Transient deviation should NOT create an event
    transient_assessment = {
        "temporal_state": "TRANSIENT_DEVIATION",
        "anomaly_level": "HIGH_DEVIATION",
        "robust_z_score": 5.2,
        "current_motion_energy": 35.0,
        "baseline_median": 8.0,
        "baseline_mad": 2.0,
        "baseline_average": 8.0,
        "epoch": 1000.0,
        "timestamp": "2026-11-14T10:00:00",
        "explanation": "Transient spike",
    }
    evt1 = mgr.process_assessment("CAM_01", "Sector 1", transient_assessment)
    assert evt1 is None
    assert len(mgr.get_active_events()) == 0

    # 2. Sustained deviation DOES create an ACTIVE event
    sustained_assessment = {
        "temporal_state": "SUSTAINED_DEVIATION",
        "anomaly_level": "HIGH_DEVIATION",
        "robust_z_score": 5.4,
        "current_motion_energy": 38.0,
        "baseline_median": 8.0,
        "baseline_mad": 2.0,
        "baseline_average": 8.0,
        "epoch": 1002.0,
        "timestamp": "2026-11-14T10:00:02",
        "explanation": "Sustained high deviation",
    }
    evt2 = mgr.process_assessment("CAM_01", "Sector 1", sustained_assessment)
    assert evt2 is not None
    assert evt2["camera_id"] == "CAM_01"
    assert evt2["event_status"] == "ACTIVE"
    assert evt2["max_anomaly_score"] == 5.4

    active_events = mgr.get_active_events()
    assert len(active_events) == 1
    event_id = active_events[0]["event_id"]

    # 3. Continued sustained deviation updates existing event (no new event created)
    sustained_assessment2 = {
        "temporal_state": "SUSTAINED_DEVIATION",
        "anomaly_level": "HIGH_DEVIATION",
        "robust_z_score": 6.1,  # higher score
        "current_motion_energy": 42.0,
        "baseline_median": 8.0,
        "baseline_mad": 2.0,
        "baseline_average": 8.0,
        "epoch": 1005.0,
        "timestamp": "2026-11-14T10:00:05",
        "explanation": "Peak sustained anomaly",
    }
    evt3 = mgr.process_assessment("CAM_01", "Sector 1", sustained_assessment2)
    assert evt3["event_id"] == event_id  # SAME EVENT ID!
    assert evt3["max_anomaly_score"] == 6.1
    assert evt3["duration"] == 3.0  # 1005 - 1002

    # 4. Recovery transitions event to RECOVERED
    recovered_assessment = {
        "temporal_state": "RECOVERED",
        "anomaly_level": "NORMAL",
        "robust_z_score": 0.5,
        "current_motion_energy": 9.0,
        "baseline_median": 8.0,
        "baseline_mad": 2.0,
        "baseline_average": 8.0,
        "epoch": 1010.0,
        "timestamp": "2026-11-14T10:00:10",
        "explanation": "Activity returned to baseline",
    }
    evt4 = mgr.process_assessment("CAM_01", "Sector 1", recovered_assessment)
    assert evt4["event_id"] == event_id
    assert evt4["event_status"] == "RECOVERED"
    assert evt4["duration"] == 8.0  # 1010 - 1002


def test_event_acknowledgement(temp_event_mgr):
    mgr = temp_event_mgr

    # Create active event
    assessment = {
        "temporal_state": "SUSTAINED_DEVIATION",
        "anomaly_level": "MODERATE_DEVIATION",
        "robust_z_score": 3.8,
        "current_motion_energy": 24.0,
        "baseline_median": 6.0,
        "baseline_mad": 2.0,
        "baseline_average": 6.0,
        "epoch": 2000.0,
        "timestamp": "2026-11-14T12:00:00",
        "explanation": "Sustained moderate deviation",
    }
    evt = mgr.process_assessment("CAM_ACK", "North Gate", assessment)
    event_id = evt["event_id"]

    # Acknowledge event
    ok = mgr.acknowledge_event(event_id)
    assert ok is True

    # Check updated status
    recents = mgr.get_recent_events(limit=5)
    target = next((e for e in recents if e["event_id"] == event_id), None)
    assert target is not None
    assert target["event_status"] == "ACKNOWLEDGED"

    # Non-existent ID returns False
    assert mgr.acknowledge_event("non_existent_id") is False
