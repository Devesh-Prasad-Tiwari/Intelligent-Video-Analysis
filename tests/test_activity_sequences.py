"""
tests/test_activity_sequences.py
================================
Unit tests for multi-camera activity sequence detection and lifecycle transitions (Stage 12.3.4).
"""

import os
import pytest
import tempfile
import time
from api.camera_topology import CameraTopologyManager, RelationshipType
from api.cross_camera_correlation import (
    CrossCameraCorrelationEngine,
    CorrelationEventManager,
    SequenceStatus,
)


@pytest.fixture
def sequence_test_fixture():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        temp_db = tf.name
    topo_mgr = CameraTopologyManager(db_path=temp_db)
    evt_mgr = CorrelationEventManager(db_path=temp_db)
    engine = CrossCameraCorrelationEngine(
        topology_manager=topo_mgr,
        event_manager=evt_mgr,
        matching_window_seconds=15.0,
    )
    yield topo_mgr, evt_mgr, engine
    if os.path.exists(temp_db):
        try:
            os.remove(temp_db)
        except Exception:
            pass


def test_sequence_initiation_and_hop_progression(sequence_test_fixture):
    """Verify that camera activity initiates sequence and expected successor extends it."""
    topo_mgr, evt_mgr, engine = sequence_test_fixture

    t0 = 1000.0

    # 1. Camera 1 activates
    engine.update_camera_activity(
        camera_id="CAM_01",
        motion_energy=18.0,
        intensity="Moderate",
        trend="INCREASING",
        duration=3.5,
        robust_z=2.4,
        anomaly_level="LOW_DEVIATION",
        temporal_state="SUSTAINED_DEVIATION",
        epoch=t0,
    )

    evts_1 = engine.evaluate_correlations(now_epoch=t0)
    assert len(evts_1) == 1
    assert evts_1[0]["camera_sequence"] == ["CAM_01"]
    assert evts_1[0]["sequence_status"] == SequenceStatus.INCOMPLETE_SEQUENCE.value

    # 2. Camera 2 activates 10 seconds later (edge CAM_01 -> CAM_02 min=3.0, max=40.0)
    t1 = t0 + 10.0
    engine.update_camera_activity(
        camera_id="CAM_02",
        motion_energy=17.0,
        intensity="Moderate",
        trend="STABLE",
        duration=3.8,
        robust_z=2.2,
        anomaly_level="LOW_DEVIATION",
        temporal_state="SUSTAINED_DEVIATION",
        epoch=t1,
    )

    evts_2 = engine.evaluate_correlations(now_epoch=t1)
    assert len(evts_2) >= 1
    extended = next((e for e in evts_2 if "CAM_02" in e["camera_sequence"]), None)
    assert extended is not None
    assert extended["camera_sequence"] == ["CAM_01", "CAM_02"]
    assert extended["sequence_status"] == SequenceStatus.POSSIBLE_SEQUENCE.value
    assert extended["correlation_score"] >= 70.0


def test_multi_hop_sequence_completion(sequence_test_fixture):
    """Verify progression across a 3-camera chain: CAM_01 -> CAM_02 -> CAM_03 -> COMPLETED."""
    topo_mgr, evt_mgr, engine = sequence_test_fixture

    t0 = 2000.0
    # Step 1: CAM_01
    engine.update_camera_activity(
        camera_id="CAM_01", motion_energy=22.0, intensity="Moderate",
        trend="INCREASING", duration=4.0, robust_z=2.8,
        anomaly_level="LOW_DEVIATION", temporal_state="SUSTAINED_DEVIATION", epoch=t0
    )
    engine.evaluate_correlations(now_epoch=t0)

    # Step 2: CAM_02 at t0 + 12s
    t1 = t0 + 12.0
    engine.update_camera_activity(
        camera_id="CAM_02", motion_energy=21.0, intensity="Moderate",
        trend="STABLE", duration=4.2, robust_z=2.6,
        anomaly_level="LOW_DEVIATION", temporal_state="SUSTAINED_DEVIATION", epoch=t1
    )
    engine.evaluate_correlations(now_epoch=t1)

    # Step 3: CAM_03 at t1 + 10s (total t0 + 22s)
    t2 = t1 + 10.0
    engine.update_camera_activity(
        camera_id="CAM_03", motion_energy=20.0, intensity="Moderate",
        trend="STABLE", duration=4.0, robust_z=2.5,
        anomaly_level="LOW_DEVIATION", temporal_state="SUSTAINED_DEVIATION", epoch=t2
    )
    evts_3 = engine.evaluate_correlations(now_epoch=t2)

    completed = next((e for e in evts_3 if len(e["camera_sequence"]) >= 3), None)
    assert completed is not None
    assert completed["camera_sequence"] == ["CAM_01", "CAM_02", "CAM_03"]
    assert completed["sequence_status"] == SequenceStatus.COMPLETED_SEQUENCE.value
    assert completed["duration_seconds"] >= 20.0


def test_sequence_expiration_on_timeout(sequence_test_fixture):
    """Verify that candidate sequence expires if no successor appears before window closes."""
    topo_mgr, evt_mgr, engine = sequence_test_fixture

    t0 = 3000.0
    # CAM_01 activates
    engine.update_camera_activity(
        camera_id="CAM_01", motion_energy=20.0, intensity="Moderate",
        trend="INCREASING", duration=4.0, robust_z=2.5,
        anomaly_level="LOW_DEVIATION", temporal_state="SUSTAINED_DEVIATION", epoch=t0
    )
    engine.evaluate_correlations(now_epoch=t0)

    # Fast forward past max travel time (40s) + matching window (15s) = 55s -> t0 + 80s
    t_expired = t0 + 80.0
    evts_exp = engine.evaluate_correlations(now_epoch=t_expired)

    expired = next((e for e in evts_exp if e["sequence_status"] == SequenceStatus.EXPIRED_SEQUENCE.value), None)
    assert expired is not None
    assert expired["camera_sequence"] == ["CAM_01"]


def test_unconnected_camera_does_not_falsely_extend_sequence(sequence_test_fixture):
    """Verify that activity on an unconnected camera does not extend an unrelated sequence."""
    topo_mgr, evt_mgr, engine = sequence_test_fixture

    t0 = 4000.0
    # CAM_01 activates (edges are to CAM_02)
    engine.update_camera_activity(
        camera_id="CAM_01", motion_energy=20.0, intensity="Moderate",
        trend="INCREASING", duration=4.0, robust_z=2.5,
        anomaly_level="LOW_DEVIATION", temporal_state="SUSTAINED_DEVIATION", epoch=t0
    )
    engine.evaluate_correlations(now_epoch=t0)

    # CAM_09 activates (not connected to CAM_01 in topology)
    t1 = t0 + 10.0
    engine.update_camera_activity(
        camera_id="CAM_09", motion_energy=20.0, intensity="Moderate",
        trend="INCREASING", duration=4.0, robust_z=2.5,
        anomaly_level="LOW_DEVIATION", temporal_state="SUSTAINED_DEVIATION", epoch=t1
    )
    evts = engine.evaluate_correlations(now_epoch=t1)

    # There should NOT be any sequence ["CAM_01", "CAM_09"]
    for e in evts:
        assert e["camera_sequence"] != ["CAM_01", "CAM_09"]


def make_mock_event(event_id, cameras, score, status):
    import datetime, time
    from api.cross_camera_correlation import CorrelationEvent
    now_iso = datetime.datetime.now().isoformat()
    now_ep = time.time()
    return CorrelationEvent(
        event_id=event_id,
        participating_cameras=cameras,
        camera_sequence=cameras,
        start_time=now_iso,
        last_observed_time=now_iso,
        start_epoch=now_ep - 10.0,
        last_observed_epoch=now_ep,
        duration_seconds=10.0,
        correlation_score=score,
        sequence_status=status,
        supporting_motion_stats={},
        score_breakdown={},
        created_at=now_iso,
        updated_at=now_iso,
    )


def test_status_filtering_in_event_manager(sequence_test_fixture):
    """Verify event filtering by status enum string."""
    topo_mgr, evt_mgr, engine = sequence_test_fixture
    from api.cross_camera_correlation import SequenceStatus

    e1 = make_mock_event("E1", ["CAM_01"], 50.0, SequenceStatus.POSSIBLE_SEQUENCE.value)
    e2 = make_mock_event("E2", ["CAM_01", "CAM_02"], 85.0, SequenceStatus.COMPLETED_SEQUENCE.value)
    evt_mgr.record_or_update_event(e1)
    evt_mgr.record_or_update_event(e2)

    poss = evt_mgr.list_events(status=SequenceStatus.POSSIBLE_SEQUENCE.value)
    comp = evt_mgr.list_events(status=SequenceStatus.COMPLETED_SEQUENCE.value)
    assert any(e["event_id"] == "E1" for e in poss)
    assert any(e["event_id"] == "E2" for e in comp)


def test_camera_filtering_in_event_manager(sequence_test_fixture):
    """Verify event filtering by camera_id presence."""
    topo_mgr, evt_mgr, engine = sequence_test_fixture
    from api.cross_camera_correlation import SequenceStatus

    e1 = make_mock_event("E_CAM3", ["CAM_03", "CAM_04"], 80.0, SequenceStatus.COMPLETED_SEQUENCE.value)
    evt_mgr.record_or_update_event(e1)

    c3_events = evt_mgr.list_events(camera_id="CAM_03")
    c9_events = evt_mgr.list_events(camera_id="CAM_09")
    assert any(e["event_id"] == "E_CAM3" for e in c3_events)
    assert not any(e["event_id"] == "E_CAM3" for e in c9_events)


def test_min_score_filtering_in_event_manager(sequence_test_fixture):
    """Verify event filtering by minimum correlation score."""
    topo_mgr, evt_mgr, engine = sequence_test_fixture
    from api.cross_camera_correlation import SequenceStatus

    e_low = make_mock_event("E_LOW", ["CAM_01"], 30.0, SequenceStatus.EXPIRED_SEQUENCE.value)
    e_high = make_mock_event("E_HIGH", ["CAM_01", "CAM_02"], 92.0, SequenceStatus.COMPLETED_SEQUENCE.value)
    evt_mgr.record_or_update_event(e_low)
    evt_mgr.record_or_update_event(e_high)

    high_only = evt_mgr.list_events(min_score=75.0)
    assert any(e["event_id"] == "E_HIGH" for e in high_only)
    assert not any(e["event_id"] == "E_LOW" for e in high_only)


def test_clear_all_events(sequence_test_fixture):
    """Verify clear_all removes active and history events."""
    topo_mgr, evt_mgr, engine = sequence_test_fixture
    from api.cross_camera_correlation import SequenceStatus

    e = make_mock_event("E_CLR", ["CAM_01"], 50.0, SequenceStatus.POSSIBLE_SEQUENCE.value)
    evt_mgr.record_or_update_event(e)
    assert len(evt_mgr.list_events()) > 0
    evt_mgr.clear_all()
    assert len(evt_mgr.list_events()) == 0

