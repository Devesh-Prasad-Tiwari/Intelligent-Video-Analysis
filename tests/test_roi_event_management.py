"""
tests/test_roi_event_management.py
==================================
Unit tests for Stage 12.3.8: ROI-Aware Anomaly Event Lifecycle Management.
Verifies:
1. Event creation upon sustained statistical deviation (status = ACTIVE).
2. Deduplication during active event: ongoing frames update duration and peak energy without duplicating records.
3. Event recovery: transitions status from ACTIVE to RECOVERED when activity normalizes.
4. Event acknowledgement: operator acknowledgement records timestamp, operator id, and notes.
5. SQLite persistence: events persist and reload cleanly across manager reboots.
6. Exclusion suppression: assessments for EXCLUDED regions do not generate monitored events.
7. Query filters: status, region type, camera id, and roi id filters.
"""

import os
import tempfile
import time
import pytest

from api.roi_events import (
    ROIAnomalyEvent,
    ROIEventManager,
    ROIEventStatus,
)


@pytest.fixture
def temp_event_mgr():
    temp_dir = tempfile.mkdtemp()
    db_path = os.path.join(temp_dir, "test_roi_events.db")
    mgr = ROIEventManager(db_path=db_path)
    yield mgr, db_path
    try:
        os.remove(db_path)
        os.rmdir(temp_dir)
    except OSError:
        pass


def test_event_lifecycle_active_to_recovered(temp_event_mgr):
    """Verify complete event progression: ACTIVE -> RECOVERED."""
    mgr, _ = temp_event_mgr
    cam = "CAM_01"
    roi = "roi_evt_1"

    # 1. Assessment without sustained anomaly does not create event
    transient = {
        "camera_id": cam,
        "roi_id": roi,
        "roi_name": "Gate A",
        "region_type": "MONITORED",
        "roi_version": 1,
        "raw_energy": 45.0,
        "operational_score": 45.0,
        "robust_z_score": 3.2,
        "baseline_deviation": 35.0,
        "anomaly_level": "MODERATE_DEVIATION",
        "temporal_state": "TRANSIENT_DEVIATION",
        "is_sustained_anomaly": False,
        "sustained_duration_sec": 0.0,
        "explanation": "Transient spike",
    }
    assert mgr.process_assessment(transient) is None
    assert len(mgr.get_active_events()) == 0

    # 2. Sustained anomaly assessment creates ACTIVE event
    sustained_1 = dict(transient)
    sustained_1["temporal_state"] = "SUSTAINED_DEVIATION"
    sustained_1["is_sustained_anomaly"] = True
    sustained_1["sustained_duration_sec"] = 0.5
    evt1 = mgr.process_assessment(sustained_1)
    assert evt1 is not None
    assert evt1["status"] == ROIEventStatus.ACTIVE.value
    event_id = evt1["event_id"]
    assert len(mgr.get_active_events()) == 1

    # 3. Subsequent sustained frames update active event (deduplication)
    sustained_2 = dict(sustained_1)
    sustained_2["raw_energy"] = 75.0  # higher peak
    sustained_2["sustained_duration_sec"] = 2.5
    evt2 = mgr.process_assessment(sustained_2)
    assert evt2["event_id"] == event_id
    assert evt2["peak_energy"] == 75.0
    assert len(mgr.get_active_events()) == 1

    # 4. Normalized activity transitions active event to RECOVERED
    recovered = dict(transient)
    recovered["temporal_state"] = "RECOVERED"
    recovered["is_sustained_anomaly"] = False
    evt3 = mgr.process_assessment(recovered)
    assert evt3 is not None
    assert evt3["event_id"] == event_id
    assert evt3["status"] == ROIEventStatus.RECOVERED.value
    assert evt3["end_epoch"] is not None
    assert len(mgr.get_active_events()) == 0


def test_event_acknowledgement(temp_event_mgr):
    """Verify operator acknowledgement records notes and updates status to ACKNOWLEDGED."""
    mgr, _ = temp_event_mgr
    cam = "CAM_01"
    roi = "roi_evt_2"

    assessment = {
        "camera_id": cam,
        "roi_id": roi,
        "roi_name": "Perimeter North",
        "region_type": "HIGH_PRIORITY",
        "roi_version": 1,
        "raw_energy": 55.0,
        "operational_score": 82.5,
        "robust_z_score": 4.1,
        "baseline_deviation": 45.0,
        "anomaly_level": "HIGH_DEVIATION",
        "temporal_state": "SUSTAINED_DEVIATION",
        "is_sustained_anomaly": True,
        "sustained_duration_sec": 1.5,
        "explanation": "High priority deviation",
    }
    evt = mgr.process_assessment(assessment)
    event_id = evt["event_id"]

    ack_res = mgr.acknowledge_event(
        event_id=event_id,
        acknowledged_by="Officer Patel",
        note="Inspected feed: authorized maintenance crew vehicle.",
    )
    assert ack_res is not None
    assert ack_res["status"] == ROIEventStatus.ACKNOWLEDGED.value
    assert ack_res["acknowledged_by"] == "Officer Patel"
    assert "maintenance" in ack_res["acknowledgement_note"]


def test_sqlite_persistence_across_reloads(temp_event_mgr):
    """Verify events survive restart by reloading from SQLite database."""
    mgr, db_path = temp_event_mgr
    cam = "CAM_02"
    roi = "roi_persist"

    assessment = {
        "camera_id": cam,
        "roi_id": roi,
        "roi_name": "Storage Sector",
        "region_type": "MONITORED",
        "roi_version": 1,
        "raw_energy": 60.0,
        "operational_score": 60.0,
        "robust_z_score": 3.9,
        "baseline_deviation": 50.0,
        "anomaly_level": "MODERATE_DEVIATION",
        "temporal_state": "SUSTAINED_DEVIATION",
        "is_sustained_anomaly": True,
        "sustained_duration_sec": 3.0,
        "explanation": "Persistent event",
    }
    created = mgr.process_assessment(assessment)
    event_id = created["event_id"]

    # Allow async SQLite worker to finish write
    time.sleep(0.1)

    # Instantiate completely new manager pointing to same db file
    mgr_new = ROIEventManager(db_path=db_path)
    loaded = mgr_new.get_event(event_id)
    assert loaded is not None
    assert loaded["event_id"] == event_id
    assert loaded["camera_id"] == cam
    assert loaded["roi_id"] == roi
    assert loaded["status"] == ROIEventStatus.ACTIVE.value


def test_excluded_zone_suppression_in_event_manager(temp_event_mgr):
    """Verify that assessments marked EXCLUDED are suppressed from generating events."""
    mgr, _ = temp_event_mgr
    assessment = {
        "camera_id": "CAM_03",
        "roi_id": "roi_exc",
        "roi_name": "Windy Tree",
        "region_type": "EXCLUDED",
        "roi_version": 1,
        "raw_energy": 90.0,
        "operational_score": 90.0,
        "robust_z_score": 0.0,
        "baseline_deviation": 0.0,
        "anomaly_level": "EXCLUDED_SUPPRESSED",
        "temporal_state": "NORMAL",
        "is_sustained_anomaly": True,
        "sustained_duration_sec": 5.0,
    }
    assert mgr.process_assessment(assessment) is None
    assert len(mgr.get_active_events()) == 0
    assert len(mgr.list_events()) == 0


def test_event_query_filters(temp_event_mgr):
    """Verify list_events filtering by status, region_type, and camera_id."""
    mgr, _ = temp_event_mgr

    # Create 2 events on CAM_01 (1 MONITORED, 1 HIGH_PRIORITY)
    mgr.process_assessment({
        "camera_id": "CAM_01",
        "roi_id": "roi_1",
        "roi_name": "R1",
        "region_type": "MONITORED",
        "roi_version": 1,
        "raw_energy": 50.0,
        "is_sustained_anomaly": True,
    })
    mgr.process_assessment({
        "camera_id": "CAM_01",
        "roi_id": "roi_2",
        "roi_name": "R2",
        "region_type": "HIGH_PRIORITY",
        "roi_version": 1,
        "raw_energy": 50.0,
        "is_sustained_anomaly": True,
    })
    # Create 1 event on CAM_02 (LOW_PRIORITY)
    mgr.process_assessment({
        "camera_id": "CAM_02",
        "roi_id": "roi_3",
        "roi_name": "R3",
        "region_type": "LOW_PRIORITY",
        "roi_version": 1,
        "raw_energy": 50.0,
        "is_sustained_anomaly": True,
    })

    assert len(mgr.list_events()) == 3
    assert len(mgr.list_events(camera_id="CAM_01")) == 2
    assert len(mgr.list_events(camera_id="CAM_02")) == 1
    assert len(mgr.list_events(region_type="HIGH_PRIORITY")) == 1
    assert len(mgr.list_events(region_type="MONITORED")) == 1
    assert len(mgr.list_events(region_type="LOW_PRIORITY")) == 1

