"""
tests/test_cross_camera_correlation.py
======================================
Unit tests for CrossCameraCorrelationEngine & CorrelationEventManager (Stage 12.3.4).
"""

import os
import pytest
import tempfile
import time
from api.camera_topology import CameraTopologyManager, CameraRelationship
from api.cross_camera_correlation import (
    CrossCameraCorrelationEngine,
    CorrelationEventManager,
    CorrelationEvent,
    SequenceStatus,
)


@pytest.fixture
def temp_correlation_setup():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        temp_db = tf.name
    topo_mgr = CameraTopologyManager(db_path=temp_db)
    evt_mgr = CorrelationEventManager(db_path=temp_db)
    engine = CrossCameraCorrelationEngine(topology_manager=topo_mgr, event_manager=evt_mgr)
    yield topo_mgr, evt_mgr, engine
    if os.path.exists(temp_db):
        try:
            os.remove(temp_db)
        except Exception:
            pass


def test_pairwise_correlation_scoring_bounds(temp_correlation_setup):
    """Verify mathematical bounds of pairwise correlation scoring (0.0 to 100.0)."""
    topo_mgr, evt_mgr, engine = temp_correlation_setup
    edge = topo_mgr.get_edge("CAM_01", "CAM_02")
    assert edge is not None

    t_now = time.time()
    # Perfect match scenario: onset within travel window (min=3.0, max=40.0) -> delta_t = 10.0
    src_state = {
        "onset_epoch": t_now,
        "last_epoch": t_now + 5.0,
        "motion_energy": 25.0,
        "duration": 4.0,
        "robust_z": 2.5,
        "anomaly_level": "LOW_DEVIATION",
    }
    tgt_state = {
        "onset_epoch": t_now + 10.0,
        "last_epoch": t_now + 15.0,
        "motion_energy": 24.0,
        "duration": 4.2,
        "robust_z": 2.6,
        "anomaly_level": "LOW_DEVIATION",
    }

    breakdown = engine.compute_pairwise_correlation("CAM_01", "CAM_02", src_state, tgt_state, edge)
    assert 0.0 <= breakdown.overall_score <= 100.0
    assert breakdown.temporal_proximity_score == 100.0  # Exactly inside [3, 40]
    assert breakdown.energy_similarity_score > 90.0     # 25 vs 24 energy
    assert breakdown.duration_consistency_score > 90.0  # 4.0 vs 4.2
    assert breakdown.overall_score >= 75.0              # High correlation


def test_pairwise_correlation_temporal_decay(temp_correlation_setup):
    """Verify temporal score decay outside expected travel window."""
    topo_mgr, evt_mgr, engine = temp_correlation_setup
    edge = topo_mgr.get_edge("CAM_01", "CAM_02")
    assert edge is not None

    t_now = time.time()
    src_state = {"onset_epoch": t_now, "motion_energy": 20.0, "duration": 5.0, "robust_z": 2.0}

    # Too fast (< min_travel_time_sec = 3.0)
    tgt_fast = {"onset_epoch": t_now + 1.0, "motion_energy": 20.0, "duration": 5.0, "robust_z": 2.0}
    b_fast = engine.compute_pairwise_correlation("CAM_01", "CAM_02", src_state, tgt_fast, edge)
    assert b_fast.temporal_proximity_score < 100.0

    # Past max_travel_time_sec (40.0), within matching window (decay)
    tgt_decay = {"onset_epoch": t_now + 50.0, "motion_energy": 20.0, "duration": 5.0, "robust_z": 2.0}
    b_decay = engine.compute_pairwise_correlation("CAM_01", "CAM_02", src_state, tgt_decay, edge)
    assert 0.0 < b_decay.temporal_proximity_score < 100.0

    # Far beyond window (delta_t = 120s) -> 0 temporal score
    tgt_late = {"onset_epoch": t_now + 120.0, "motion_energy": 20.0, "duration": 5.0, "robust_z": 2.0}
    b_late = engine.compute_pairwise_correlation("CAM_01", "CAM_02", src_state, tgt_late, edge)
    assert b_late.temporal_proximity_score == 0.0


def test_event_manager_crud_and_acknowledgement(temp_correlation_setup):
    """Verify CorrelationEventManager records, queries, and acknowledges events."""
    topo_mgr, evt_mgr, engine = temp_correlation_setup

    evt = CorrelationEvent(
        event_id="CORR_TEST_001",
        participating_cameras=["CAM_01", "CAM_02"],
        camera_sequence=["CAM_01", "CAM_02"],
        start_time="2026-11-14T10:00:00",
        last_observed_time="2026-11-14T10:00:15",
        start_epoch=1000.0,
        last_observed_epoch=1015.0,
        duration_seconds=15.0,
        correlation_score=85.5,
        sequence_status=SequenceStatus.POSSIBLE_SEQUENCE.value,
        supporting_motion_stats={"CAM_01": {"energy": 20.0}, "CAM_02": {"energy": 22.0}},
        score_breakdown={"overall_score": 85.5},
        direction_description="North Watchtower to Valley Checkpoint",
    )

    recorded = evt_mgr.record_or_update_event(evt)
    assert recorded["event_id"] == "CORR_TEST_001"
    assert recorded["is_acknowledged"] is False

    # Retrieve
    retrieved = evt_mgr.get_event("CORR_TEST_001")
    assert retrieved is not None
    assert retrieved["correlation_score"] == 85.5

    # Filtered list
    evts = evt_mgr.list_events(status=SequenceStatus.POSSIBLE_SEQUENCE.value, min_score=80.0)
    assert len(evts) == 1
    assert evts[0]["event_id"] == "CORR_TEST_001"

    # Acknowledge
    ack_res = evt_mgr.acknowledge_event("CORR_TEST_001", notes="Verified by operator")
    assert ack_res is True

    updated_evt = evt_mgr.get_event("CORR_TEST_001")
    assert updated_evt["is_acknowledged"] is True
    assert updated_evt["notes"] == "Verified by operator"
    assert updated_evt["acknowledged_at"] is not None

    # Summary
    summary = evt_mgr.get_summary()
    assert summary["total_events_recorded"] == 1
    assert summary["top_correlation_score"] == 85.5


def test_unlinked_camera_correlation_penalty(temp_correlation_setup):
    """Verify that camera pairs without configured topology links receive an unlinked penalty factor."""
    topo_mgr, evt_mgr, engine = temp_correlation_setup
    now = time.time()
    s1 = {"energy": 25.0, "duration": 5.0, "is_anomaly": False, "z_score": 0.5, "timestamp": now - 10.0}
    s2 = {"energy": 25.0, "duration": 5.0, "is_anomaly": False, "z_score": 0.5, "timestamp": now}

    # CAM_01 and CAM_08 have no direct link in default topology
    score_unlinked, bk_unlinked = engine.calculate_pairwise_correlation("CAM_01", "CAM_08", s1, s2)
    assert score_unlinked <= 45.0
    assert bk_unlinked.composite_score <= 45.0


def test_missing_samples_produce_zero_correlation(temp_correlation_setup):
    """Verify that empty or None samples return zero score."""
    topo_mgr, evt_mgr, engine = temp_correlation_setup
    score, bk = engine.calculate_pairwise_correlation("CAM_01", "CAM_02", None, None)
    assert score == 0.0
    assert bk.composite_score == 0.0


def test_score_breakdown_serialization():
    """Verify CorrelationScoreBreakdown converts cleanly to dictionary."""
    from api.cross_camera_correlation import CorrelationScoreBreakdown
    bk = CorrelationScoreBreakdown(
        temporal_proximity_score=80.0,
        energy_similarity_score=90.0,
        duration_consistency_score=75.0,
        anomaly_synergy_score=60.0,
        topology_confidence=0.85,
        overall_score=78.2,
    )
    d = bk.to_dict()
    assert d["temporal_proximity_score"] == 80.0
    assert d["composite_score"] == 78.2


def test_acknowledge_nonexistent_event_returns_false():
    """Verify acknowledging an unknown event returns False safely."""
    from api.cross_camera_correlation import CorrelationEventManager
    mgr = CorrelationEventManager()
    assert mgr.acknowledge_event("NON_EXISTENT") is False


def test_empty_correlation_event_manager_summary():
    """Verify summary stats when event history is empty."""
    from api.cross_camera_correlation import CorrelationEventManager
    mgr = CorrelationEventManager(db_path=":memory:")
    summ = mgr.get_summary()
    assert summ["total_events_recorded"] == 0
    assert summ["active_correlated_sequences"] == 0
    assert summ["top_correlation_pair"] == "None"
