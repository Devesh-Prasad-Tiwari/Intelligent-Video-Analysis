"""
tests/test_roi_correlation.py
=============================
Unit tests for Stage 12.3.8: ROI-Aware Cross-Camera Correlation.
Verifies:
1. Primary active ROI extraction from camera telemetry during update_camera_activity.
2. Cross-camera sequence candidates attach source_roi_id and target_roi_id.
3. Excluded ROI activity is excluded from driving cross-camera sequence handovers.
4. Correlation event serialization includes ROI fields (source_roi_id, target_roi_id, region_type).
5. get_roi_correlation_summary and list_roi_correlation_events methods.
"""

import os
import tempfile
import time
import pytest

from api.camera_topology import CameraTopologyManager
from api.cross_camera_correlation import (
    CorrelationEventManager,
    CrossCameraCorrelationEngine,
    CorrelationEvent,
    SequenceStatus,
)


@pytest.fixture
def correlation_setup():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        temp_db = tf.name
    top_mgr = CameraTopologyManager(db_path=temp_db)
    evt_mgr = CorrelationEventManager(db_path=temp_db)
    engine = CrossCameraCorrelationEngine(
        topology_manager=top_mgr,
        event_manager=evt_mgr,
        matching_window_seconds=15.0,
    )
    yield top_mgr, evt_mgr, engine
    if os.path.exists(temp_db):
        try:
            os.remove(temp_db)
        except Exception:
            pass


def test_primary_roi_extraction_in_activity_update(correlation_setup):
    """Verify that update_camera_activity identifies the non-excluded ROI with highest energy."""
    top_mgr, evt_mgr, engine = correlation_setup

    rois = [
        {"roi_id": "roi_exc", "name": "Tree", "region_type": "EXCLUDED", "motion_energy": 90.0},
        {"roi_id": "roi_mon", "name": "Perimeter Path", "region_type": "MONITORED", "motion_energy": 45.0},
        {"roi_id": "roi_low", "name": "Alley", "region_type": "LOW_PRIORITY", "motion_energy": 15.0},
    ]

    engine.update_camera_activity(
        camera_id="CAM_01",
        motion_energy=45.0,
        intensity="Moderate",
        trend="STABLE",
        duration=3.0,
        robust_z=3.5,
        anomaly_level="MODERATE_DEVIATION",
        temporal_state="SUSTAINED_DEVIATION",
        rois=rois,
    )

    state = engine._camera_activity_state["CAM_01"]
    # Even though roi_exc had energy 90, it is EXCLUDED so roi_mon (energy 45) must be chosen
    assert state["primary_roi_id"] == "roi_mon"
    assert state["primary_roi_name"] == "Perimeter Path"
    assert state["primary_region_type"] == "MONITORED"


def test_cross_camera_correlation_attaches_rois(correlation_setup):
    """Verify that a sequence event between CAM_01 and CAM_02 captures source and target ROIs."""
    top_mgr, evt_mgr, engine = correlation_setup

    now = time.time()
    # 1. Activity on CAM_01 in Sector A Exit ROI
    engine.update_camera_activity(
        camera_id="CAM_01",
        motion_energy=60.0,
        intensity="High",
        trend="INCREASING",
        duration=2.0,
        robust_z=4.0,
        anomaly_level="MODERATE_DEVIATION",
        temporal_state="SUSTAINED_DEVIATION",
        epoch=now,
        rois=[{"roi_id": "roi_c1_exit", "name": "South Exit Gate", "region_type": "MONITORED", "motion_energy": 60.0}],
    )
    # Start tracking candidate for CAM_01
    engine.evaluate_correlations(now_epoch=now)

    # 2. Activity on CAM_02 in Sector B Entry ROI within topology transit window (4.0s later)
    engine.update_camera_activity(
        camera_id="CAM_02",
        motion_energy=55.0,
        intensity="High",
        trend="STABLE",
        duration=2.5,
        robust_z=3.8,
        anomaly_level="MODERATE_DEVIATION",
        temporal_state="SUSTAINED_DEVIATION",
        epoch=now + 4.0,
        rois=[{"roi_id": "roi_c2_entry", "name": "North Entry Corridor", "region_type": "HIGH_PRIORITY", "motion_energy": 55.0}],
    )

    # Evaluate correlations
    events = engine.evaluate_correlations(now_epoch=now + 4.5)
    assert len(events) >= 1

    # Check that event contains localized ROI data
    match = None
    for e in events:
        if "CAM_01" in e["camera_sequence"] and "CAM_02" in e["camera_sequence"]:
            match = e
            break

    assert match is not None
    assert match["source_roi_id"] == "roi_c1_exit"
    assert match["source_roi_name"] == "South Exit Gate"
    assert match["target_roi_id"] == "roi_c2_entry"
    assert match["target_roi_name"] == "North Entry Corridor"
    assert match["target_region_type"] == "HIGH_PRIORITY"


def test_roi_correlation_summary_and_listing(correlation_setup):
    """Verify get_roi_correlation_summary and list_roi_correlation_events methods."""
    top_mgr, evt_mgr, engine = correlation_setup

    # Record mock correlation event with ROIs
    evt = CorrelationEvent(
        event_id="corr_test_01",
        participating_cameras=["CAM_01", "CAM_02"],
        camera_sequence=["CAM_01", "CAM_02"],
        start_time="2026-11-14T10:00:00",
        last_observed_time="2026-11-14T10:00:05",
        start_epoch=1000.0,
        last_observed_epoch=1005.0,
        duration_seconds=5.0,
        correlation_score=82.5,
        sequence_status=SequenceStatus.COMPLETED_SEQUENCE.value,
        supporting_motion_stats={"source_roi_id": "roi_1", "target_roi_id": "roi_2"},
        score_breakdown={},
        source_roi_id="roi_1",
        source_roi_name="Gate 1",
        target_roi_id="roi_2",
        target_roi_name="Gate 2",
    )
    evt_mgr.record_or_update_event(evt)

    summary = evt_mgr.get_roi_correlation_summary()
    assert summary["total_correlation_events"] == 1
    assert summary["roi_localized_events"] == 1
    assert summary["completed_roi_sequences"] == 1

    listed = evt_mgr.list_roi_correlation_events(limit=10)
    assert len(listed) == 1
    assert listed[0]["source_roi_id"] == "roi_1"
    assert listed[0]["target_roi_id"] == "roi_2"
