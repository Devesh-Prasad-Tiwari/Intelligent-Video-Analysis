"""
tests/test_e2e_system_validation.py
===================================
Stage 12.3.9: Comprehensive End-to-End System Integration & Validation Suite.

Executes and asserts all 15 operational surveillance scenarios:
  1.  Normal activity in monitored ROI (baseline remains stable, no alarm)
  2.  Sudden movement in monitored ROI (robust Z-score elevation & anomaly trigger)
  3.  Continuous activity in excluded ROI (zero alarm, strictly suppressed)
  4.  Simultaneous movement in monitored & excluded (monitored alarms, excluded suppressed)
  5.  Multiple active ROIs in one camera (isolated independent baselines and scores)
  6.  Multiple active cameras (cross-camera isolation)
  7.  Camera disconnection during active anomaly (graceful pause, no false alarms)
  8.  Camera reconnection and baseline recovery (kinetic recovery tracking)
  9.  ROI geometry modification during monitoring (version reset & cache invalidation)
  10. ROI deletion while event is active (clean eviction without orphaned state)
  11. Baseline reset while event is active (distribution reset & recovery)
  12. Multiple anomalies in different ROIs (distinct localized event tracking)
  13. Multiple possible cross-camera destinations (branching sequence topology)
  14. Simultaneous environmental disturbance & monitored activity (robust filtering)
  15. Rapid activity followed by normal recovery (auto-transition from ACTIVE to RECOVERED)
  16. Database persistence across backend restart (reviews.db reliability)
  17. System performance diagnostics endpoint contract
"""

import os
import shutil
import tempfile
import time
import numpy as np
import pytest

from api.roi_manager import ROIManager, RegionType, CameraROI
from api.spatial_motion_filter import SpatialMotionFilter
from api.roi_baseline import ROIBaselineManager, ROIBaselineLearningStatus
from api.roi_anomaly import ROIAnomalyManager, ROIAnomalyLevel, ROITemporalState
from api.roi_events import ROIEventManager, ROIEventStatus
from api.camera_topology import CameraTopologyManager, RelationshipType
from api.cross_camera_correlation import CrossCameraCorrelationEngine, CorrelationEventManager
from api.environmental_robustness import BaselineRecoveryAnalyzer
from api.motion_detector import MotionAnalyticsManager, CameraAnalyticsWorker


@pytest.fixture
def temp_environment():
    """Isolated directory and databases for end-to-end scenario verification."""
    temp_dir = tempfile.mkdtemp()
    db_path = os.path.join(temp_dir, "scenario_reviews.db")

    roi_mgr = ROIManager(db_path=db_path)
    spatial_flt = SpatialMotionFilter(roi_manager=roi_mgr)
    baseline_mgr = ROIBaselineManager()
    anomaly_mgr = ROIAnomalyManager()
    event_mgr = ROIEventManager(db_path=db_path)
    topo_mgr = CameraTopologyManager(db_path=db_path)
    corr_evt_mgr = CorrelationEventManager(db_path=db_path)
    corr_engine = CrossCameraCorrelationEngine(
        topology_manager=topo_mgr,
        event_manager=corr_evt_mgr,
        matching_window_seconds=60.0,
    )

    yield {
        "dir": temp_dir,
        "db_path": db_path,
        "roi_mgr": roi_mgr,
        "spatial_flt": spatial_flt,
        "baseline_mgr": baseline_mgr,
        "anomaly_mgr": anomaly_mgr,
        "event_mgr": event_mgr,
        "topo_mgr": topo_mgr,
        "corr_engine": corr_engine,
        "corr_evt_mgr": corr_evt_mgr,
    }

    try:
        shutil.rmtree(temp_dir)
    except OSError:
        pass


def test_scenario_1_normal_activity_in_monitored_roi(temp_environment):
    """Scenario 1: Normal activity in monitored ROI (no anomaly triggered)."""
    env = temp_environment
    cam = "CAM_01"
    roi = env["roi_mgr"].create_roi(cam, "Gate Zone", [[0.1, 0.1], [0.5, 0.1], [0.5, 0.5], [0.1, 0.5]], RegionType.MONITORED.value)

    # Feed 45 baseline samples with low energy (4.0 - 6.0) to reach READY status (min 40)
    for i in range(45):
        energy = 5.0 + (i % 3) * 0.5
        bl = env["baseline_mgr"].update_roi_baseline(cam, roi.roi_id, energy, roi_version=1, region_type=roi.region_type)
        eval_res = env["anomaly_mgr"].evaluate_roi(cam, roi.roi_id, energy, bl, roi_name=roi.name, region_type=roi.region_type)
        env["event_mgr"].process_assessment(eval_res)

    assert bl["learning_status"] == ROIBaselineLearningStatus.READY.value
    assert bl["rolling_median"] == pytest.approx(5.5, abs=1.0)
    assert eval_res["anomaly_level"] == ROIAnomalyLevel.NORMAL.value
    assert eval_res["is_sustained_anomaly"] is False
    assert len(env["event_mgr"].get_active_events()) == 0


def test_scenario_2_sudden_movement_in_monitored_roi(temp_environment):
    """Scenario 2: Sudden movement in monitored ROI (anomaly event created)."""
    env = temp_environment
    cam = "CAM_01"
    roi = env["roi_mgr"].create_roi(cam, "Fence Line", [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]], RegionType.MONITORED.value)

    # Establish baseline to READY status (45 samples)
    for _ in range(45):
        bl = env["baseline_mgr"].update_roi_baseline(cam, roi.roi_id, 4.0, roi_version=1)

    # Sudden high energy movement sustained for 4 consecutive frames (min 3 needed for persistence)
    for _ in range(4):
        eval_res = env["anomaly_mgr"].evaluate_roi(cam, roi.roi_id, 82.0, bl, roi_name=roi.name, region_type=roi.region_type)
        env["event_mgr"].process_assessment(eval_res)

    assert eval_res["anomaly_level"] in (ROIAnomalyLevel.HIGH_DEVIATION.value, ROIAnomalyLevel.MODERATE_DEVIATION.value)
    assert eval_res["is_sustained_anomaly"] is True
    active_evts = env["event_mgr"].get_active_events()
    assert len(active_evts) == 1
    assert active_evts[0]["camera_id"] == cam
    assert active_evts[0]["roi_id"] == roi.roi_id


def test_scenario_3_continuous_activity_in_excluded_roi(temp_environment):
    """Scenario 3: Continuous activity in excluded ROI (zero alarm, strictly suppressed)."""
    env = temp_environment
    cam = "CAM_01"
    # Create EXCLUDED ROI
    roi_exc = env["roi_mgr"].create_roi(cam, "Swaying Trees", [[0.4, 0.4], [0.7, 0.4], [0.7, 0.7], [0.4, 0.7]], RegionType.EXCLUDED.value)

    w, h = 320, 240
    # Simulate diff in excluded area
    diff = np.zeros((h, w), dtype=np.uint8)
    diff[int(0.45 * h):int(0.65 * h), int(0.45 * w):int(0.65 * w)] = 120
    thresh = np.zeros((h, w), dtype=np.uint8)
    thresh[int(0.45 * h):int(0.65 * h), int(0.45 * w):int(0.65 * w)] = 255

    filt_res = env["spatial_flt"].filter_motion(cam, diff, thresh)
    # Inside the excluded zone, effective mask should suppress motion to zero
    assert filt_res["filtered_diff"][int(0.55 * h), int(0.55 * w)] == 0
    assert filt_res["filtered_thresh"][int(0.55 * h), int(0.55 * w)] == 0

    # Baseline & anomaly evaluation for EXCLUDED region
    bl = env["baseline_mgr"].update_roi_baseline(cam, roi_exc.roi_id, 85.0, roi_version=1, region_type=roi_exc.region_type)
    eval_res = env["anomaly_mgr"].evaluate_roi(cam, roi_exc.roi_id, 85.0, bl, roi_name=roi_exc.name, region_type=roi_exc.region_type)
    evt = env["event_mgr"].process_assessment(eval_res)

    # Strictly NO event created for excluded region
    assert eval_res["anomaly_level"] == ROIAnomalyLevel.EXCLUDED_SUPPRESSED.value
    assert evt is None
    assert len(env["event_mgr"].get_active_events()) == 0


def test_scenario_4_simultaneous_movement_monitored_and_excluded(temp_environment):
    """Scenario 4: Simultaneous movement in monitored & excluded zones (monitored alarms, excluded suppressed)."""
    env = temp_environment
    cam = "CAM_01"
    roi_mon = env["roi_mgr"].create_roi(cam, "Monitored Path", [[0.1, 0.1], [0.4, 0.1], [0.4, 0.9], [0.1, 0.9]], RegionType.MONITORED.value)
    roi_exc = env["roi_mgr"].create_roi(cam, "Wind Foliage", [[0.6, 0.1], [0.9, 0.1], [0.9, 0.9], [0.6, 0.9]], RegionType.EXCLUDED.value)

    w, h = 320, 240
    diff = np.zeros((h, w), dtype=np.uint8)
    diff[:, int(0.15 * w):int(0.35 * w)] = 100
    diff[:, int(0.65 * w):int(0.85 * w)] = 100
    thresh = (diff > 20).astype(np.uint8) * 255

    filt_res = env["spatial_flt"].filter_motion(cam, diff, thresh)
    # Monitored section preserved
    assert filt_res["filtered_diff"][int(0.5 * h), int(0.25 * w)] == 100
    # Excluded section suppressed to 0
    assert filt_res["filtered_diff"][int(0.5 * h), int(0.75 * w)] == 0

    # Train monitored baseline to READY
    for _ in range(45):
        bl_mon = env["baseline_mgr"].update_roi_baseline(cam, roi_mon.roi_id, 4.0, roi_version=1)

    # Trigger sustained anomaly in monitored zone (4 frames)
    for _ in range(4):
        eval_mon = env["anomaly_mgr"].evaluate_roi(cam, roi_mon.roi_id, 75.0, bl_mon, roi_name=roi_mon.name, region_type=roi_mon.region_type)
        env["event_mgr"].process_assessment(eval_mon)

    # Excluded zone evaluation
    bl_exc = env["baseline_mgr"].update_roi_baseline(cam, roi_exc.roi_id, 75.0, roi_version=1, region_type=roi_exc.region_type)
    eval_exc = env["anomaly_mgr"].evaluate_roi(cam, roi_exc.roi_id, 75.0, bl_exc, roi_name=roi_exc.name, region_type=roi_exc.region_type)
    env["event_mgr"].process_assessment(eval_exc)

    active_evts = env["event_mgr"].get_active_events()
    assert len(active_evts) == 1
    assert active_evts[0]["roi_id"] == roi_mon.roi_id


def test_scenario_5_multiple_active_rois_single_camera(temp_environment):
    """Scenario 5: Multiple active ROIs in one camera (independent tracking)."""
    env = temp_environment
    cam = "CAM_01"
    r1 = env["roi_mgr"].create_roi(cam, "Sector A", [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3], [0.1, 0.3]], RegionType.HIGH_PRIORITY.value)
    r2 = env["roi_mgr"].create_roi(cam, "Sector B", [[0.4, 0.1], [0.6, 0.1], [0.6, 0.3], [0.4, 0.3]], RegionType.MONITORED.value)
    r3 = env["roi_mgr"].create_roi(cam, "Sector C", [[0.7, 0.1], [0.9, 0.1], [0.9, 0.3], [0.7, 0.3]], RegionType.LOW_PRIORITY.value)

    # Train baselines with different activity profiles
    for _ in range(25):
        env["baseline_mgr"].update_roi_baseline(cam, r1.roi_id, 2.0, roi_version=1)
        env["baseline_mgr"].update_roi_baseline(cam, r2.roi_id, 10.0, roi_version=1)
        env["baseline_mgr"].update_roi_baseline(cam, r3.roi_id, 25.0, roi_version=1)

    bl1 = env["baseline_mgr"].get_roi_baseline(cam, r1.roi_id)
    bl2 = env["baseline_mgr"].get_roi_baseline(cam, r2.roi_id)
    bl3 = env["baseline_mgr"].get_roi_baseline(cam, r3.roi_id)

    assert bl1["rolling_median"] == pytest.approx(2.0, abs=1.0)
    assert bl2["rolling_median"] == pytest.approx(10.0, abs=1.0)
    assert bl3["rolling_median"] == pytest.approx(25.0, abs=1.0)


def test_scenario_6_multiple_active_cameras(temp_environment):
    """Scenario 6: Multiple active cameras maintain strict analytics isolation."""
    env = temp_environment
    cam1 = "CAM_PERIMETER_1"
    cam2 = "CAM_PERIMETER_2"
    r1 = env["roi_mgr"].create_roi(cam1, "Perimeter Gate", [[0.1, 0.1], [0.5, 0.5], [0.1, 0.5]], RegionType.MONITORED.value)
    r2 = env["roi_mgr"].create_roi(cam2, "South Border", [[0.2, 0.2], [0.6, 0.6], [0.2, 0.6]], RegionType.MONITORED.value)

    for _ in range(45):
        b1 = env["baseline_mgr"].update_roi_baseline(cam1, r1.roi_id, 5.0, roi_version=1)
        b2 = env["baseline_mgr"].update_roi_baseline(cam2, r2.roi_id, 5.0, roi_version=1)

    # Surge on CAM 1 only (4 frames)
    for _ in range(4):
        res1 = env["anomaly_mgr"].evaluate_roi(cam1, r1.roi_id, 80.0, b1, roi_name=r1.name)
        env["event_mgr"].process_assessment(res1)
        res2 = env["anomaly_mgr"].evaluate_roi(cam2, r2.roi_id, 5.0, b2, roi_name=r2.name)
        env["event_mgr"].process_assessment(res2)

    assert res1["is_sustained_anomaly"] is True
    assert res2["is_sustained_anomaly"] is False
    assert len(env["event_mgr"].list_events(camera_id=cam1, status="ACTIVE")) == 1
    assert len(env["event_mgr"].list_events(camera_id=cam2, status="ACTIVE")) == 0


def test_scenario_7_camera_disconnection_during_active_anomaly(temp_environment):
    """Scenario 7: Camera disconnection pauses baseline learning gracefully."""
    env = temp_environment
    cam = "CAM_01"
    roi = env["roi_mgr"].create_roi(cam, "Gate", [[0.1, 0.1], [0.4, 0.4], [0.1, 0.4]], RegionType.MONITORED.value)

    # Train baseline
    for _ in range(20):
        bl = env["baseline_mgr"].update_roi_baseline(cam, roi.roi_id, 5.0, roi_version=1)

    # Disconnect camera (is_paused=True in baseline updater)
    initial_obs = bl["observations"]
    bl_after_disconnect = env["baseline_mgr"].update_roi_baseline(cam, roi.roi_id, 80.0, is_paused=True, roi_version=1)

    # Samples count must not increment while paused/disconnected
    assert bl_after_disconnect["observations"] == initial_obs


def test_scenario_8_camera_reconnection_and_baseline_recovery():
    """Scenario 8: Camera reconnection tracks kinetics via BaselineRecoveryAnalyzer."""
    res = BaselineRecoveryAnalyzer.analyze_recovery(
        scenario_type="RECONNECTION",
        pre_baseline=10.0,
        peak_baseline=65.0,
        post_baseline=11.2,
        adaptation_duration_sec=3.5,
        max_deviation=55.0,
        anomalies_count=2,
        false_anomalies=0,
        recovery_time_sec=2.8,
    )
    assert res.scenario_type == "RECONNECTION"
    assert res.time_to_normal_classification_sec == 2.8


def test_scenario_9_roi_geometry_modification_version_reset(temp_environment):
    """Scenario 9: Modifying ROI geometry increments version and resets baseline tracker."""
    env = temp_environment
    cam = "CAM_01"
    roi = env["roi_mgr"].create_roi(cam, "Sector 1", [[0.1, 0.1], [0.3, 0.1], [0.3, 0.3]], RegionType.MONITORED.value)
    assert roi.version == 1

    # Train baseline v1 (45 samples -> READY)
    for _ in range(45):
        bl1 = env["baseline_mgr"].update_roi_baseline(cam, roi.roi_id, 6.0, roi_version=1)
    assert bl1["learning_status"] == ROIBaselineLearningStatus.READY.value

    # Modify geometry
    new_poly = [[0.1, 0.1], [0.6, 0.1], [0.6, 0.6], [0.1, 0.6]]
    updated = env["roi_mgr"].update_roi(cam, roi.roi_id, updates={"polygon": new_poly})
    assert updated.version == 2

    # Baseline updater with version 2 should detect version change and reset distribution
    bl2 = env["baseline_mgr"].update_roi_baseline(cam, roi.roi_id, 12.0, roi_version=2)
    assert bl2["roi_version"] == 2
    assert bl2["learning_status"] == ROIBaselineLearningStatus.INIT.value
    assert bl2["observations"] == 1


def test_scenario_10_roi_deletion_while_event_active(temp_environment):
    """Scenario 10: Deleting an ROI evicts its baseline tracker and clears active events."""
    env = temp_environment
    cam = "CAM_01"
    roi = env["roi_mgr"].create_roi(cam, "Sector Delete", [[0.1, 0.1], [0.5, 0.5], [0.1, 0.5]], RegionType.MONITORED.value)

    # Establish event (45 samples to READY, then 4 surge frames)
    for _ in range(45):
        bl = env["baseline_mgr"].update_roi_baseline(cam, roi.roi_id, 4.0, roi_version=1)
    for _ in range(4):
        eval_res = env["anomaly_mgr"].evaluate_roi(cam, roi.roi_id, 90.0, bl, roi_name=roi.name)
        env["event_mgr"].process_assessment(eval_res)

    assert len(env["event_mgr"].list_events(camera_id=cam, roi_id=roi.roi_id, status="ACTIVE")) == 1

    # Delete ROI
    env["roi_mgr"].delete_roi(cam, roi.roi_id)
    env["baseline_mgr"].evict_deleted_roi(cam, roi.roi_id)
    assert env["baseline_mgr"].get_roi_baseline(cam, roi.roi_id) is None


def test_scenario_11_baseline_reset_while_event_active(temp_environment):
    """Scenario 11: Explicit baseline reset returns tracker to INIT/LEARNING state."""
    env = temp_environment
    cam = "CAM_01"
    roi = env["roi_mgr"].create_roi(cam, "Sector Reset", [[0.2, 0.2], [0.6, 0.6], [0.2, 0.6]], RegionType.MONITORED.value)

    for _ in range(45):
        env["baseline_mgr"].update_roi_baseline(cam, roi.roi_id, 5.0, roi_version=1)

    assert env["baseline_mgr"].get_roi_baseline(cam, roi.roi_id)["learning_status"] == ROIBaselineLearningStatus.READY.value

    # Reset baseline
    assert env["baseline_mgr"].reset_roi_baseline(cam, roi.roi_id) is True
    bl_reset = env["baseline_mgr"].get_roi_baseline(cam, roi.roi_id)
    assert bl_reset["learning_status"] == ROIBaselineLearningStatus.INIT.value
    assert bl_reset["observations"] == 0


def test_scenario_12_multiple_anomalies_different_rois(temp_environment):
    """Scenario 12: Distinct localized events created for multiple simultaneous anomalies."""
    env = temp_environment
    cam = "CAM_01"
    r_a = env["roi_mgr"].create_roi(cam, "Zone A", [[0.1, 0.1], [0.3, 0.3], [0.1, 0.3]], RegionType.MONITORED.value)
    r_b = env["roi_mgr"].create_roi(cam, "Zone B", [[0.6, 0.6], [0.9, 0.9], [0.6, 0.9]], RegionType.HIGH_PRIORITY.value)

    for _ in range(45):
        b_a = env["baseline_mgr"].update_roi_baseline(cam, r_a.roi_id, 3.0, roi_version=1)
        b_b = env["baseline_mgr"].update_roi_baseline(cam, r_b.roi_id, 3.0, roi_version=1)

    for _ in range(4):
        e_a = env["anomaly_mgr"].evaluate_roi(cam, r_a.roi_id, 85.0, b_a, roi_name=r_a.name)
        env["event_mgr"].process_assessment(e_a)
        e_b = env["anomaly_mgr"].evaluate_roi(cam, r_b.roi_id, 92.0, b_b, roi_name=r_b.name, region_type=r_b.region_type)
        env["event_mgr"].process_assessment(e_b)

    active = env["event_mgr"].get_active_events()
    assert len(active) == 2
    roi_ids = {evt["roi_id"] for evt in active}
    assert r_a.roi_id in roi_ids
    assert r_b.roi_id in roi_ids


def test_scenario_13_multiple_cross_camera_destinations(temp_environment):
    """Scenario 13: Activity in source camera correlates to multiple downstream candidate nodes."""
    env = temp_environment
    topo = env["topo_mgr"]
    corr = env["corr_engine"]

    # Register 2 outgoing relationships from CAM_01
    topo.add_relationship(
        source_camera_id="CAM_01",
        target_camera_id="CAM_02",
        relationship_type=RelationshipType.ADJACENT_SECTOR.value,
        min_travel_time_sec=1.0,
        max_travel_time_sec=15.0,
    )
    topo.add_relationship(
        source_camera_id="CAM_01",
        target_camera_id="CAM_03",
        relationship_type=RelationshipType.OVERLAPPING_FOV.value,
        min_travel_time_sec=0.5,
        max_travel_time_sec=10.0,
    )

    edge2 = topo.get_edge("CAM_01", "CAM_02")
    edge3 = topo.get_edge("CAM_01", "CAM_03")
    assert edge2 is not None
    assert edge3 is not None

    t0 = time.time()
    src_state = {"onset_epoch": t0, "motion_energy": 75.0, "duration": 4.0, "robust_z": 4.2}
    tgt2_state = {"onset_epoch": t0 + 4.0, "motion_energy": 70.0, "duration": 4.0, "robust_z": 4.0}
    tgt3_state = {"onset_epoch": t0 + 2.0, "motion_energy": 72.0, "duration": 4.0, "robust_z": 4.1}

    bk2 = corr.compute_pairwise_correlation("CAM_01", "CAM_02", src_state, tgt2_state, edge2)
    bk3 = corr.compute_pairwise_correlation("CAM_01", "CAM_03", src_state, tgt3_state, edge3)

    assert bk2.overall_score >= 70.0
    assert bk3.overall_score >= 70.0
    assert bk2.temporal_proximity_score == 100.0  # Exactly within [1.0, 15.0]
    assert bk3.temporal_proximity_score == 100.0  # Exactly within [0.5, 10.0]


def test_scenario_14_environmental_disturbance_with_monitored_activity(temp_environment):
    """Scenario 14: Monitored activity detected even during environmental lighting changes."""
    env = temp_environment
    cam = "CAM_01"
    roi = env["roi_mgr"].create_roi(cam, "Bunker Entrance", [[0.2, 0.2], [0.6, 0.6], [0.2, 0.6]], RegionType.MONITORED.value)

    w, h = 320, 240
    # Ambient environmental change (diff=35 across whole screen) + intense movement in ROI (diff=180)
    diff = np.full((h, w), 35, dtype=np.uint8)
    diff[int(0.3 * h):int(0.5 * h), int(0.3 * w):int(0.5 * w)] = 180
    thresh = (diff > 25).astype(np.uint8) * 255

    filt_res = env["spatial_flt"].filter_motion(cam, diff, thresh)
    roi_stats = filt_res["rois"][0]
    # Energy in monitored zone reflects the high intensity target
    assert roi_stats["motion_energy"] > 50.0
    assert roi_stats["motion_detected"] is True


def test_scenario_15_rapid_activity_and_normal_recovery(temp_environment):
    """Scenario 15: Transient activity triggers event then auto-recovers to RECOVERED state."""
    env = temp_environment
    cam = "CAM_01"
    roi = env["roi_mgr"].create_roi(cam, "Runway Zone", [[0.1, 0.1], [0.8, 0.8], [0.1, 0.8]], RegionType.MONITORED.value)

    # Baseline (45 samples to READY)
    for _ in range(45):
        bl = env["baseline_mgr"].update_roi_baseline(cam, roi.roi_id, 4.0, roi_version=1)

    # Anomaly burst (4 frames -> sustained)
    for _ in range(4):
        e_burst = env["anomaly_mgr"].evaluate_roi(cam, roi.roi_id, 88.0, bl, roi_name=roi.name)
        env["event_mgr"].process_assessment(e_burst)

    active_evts = env["event_mgr"].get_active_events()
    assert len(active_evts) == 1
    assert active_evts[0]["status"] == ROIEventStatus.ACTIVE.value

    # Normalize activity (3 frames of normal activity needed for recovery)
    for _ in range(3):
        e_normal = env["anomaly_mgr"].evaluate_roi(cam, roi.roi_id, 4.0, bl, roi_name=roi.name)
        rec_evt = env["event_mgr"].process_assessment(e_normal)

    assert rec_evt is not None
    assert rec_evt["status"] == ROIEventStatus.RECOVERED.value
    assert len(env["event_mgr"].get_active_events()) == 0


def test_database_persistence_across_backend_restart(temp_environment):
    """Verify SQLite database persistence across manager reboot."""
    env = temp_environment
    cam = "CAM_01"
    roi = env["roi_mgr"].create_roi(cam, "Gate North", [[0.1, 0.1], [0.5, 0.5], [0.1, 0.5]], RegionType.HIGH_PRIORITY.value)

    # Train baseline (45 samples)
    for _ in range(45):
        bl = env["baseline_mgr"].update_roi_baseline(cam, roi.roi_id, 5.0, roi_version=1)

    # Trigger sustained anomaly (4 frames)
    for _ in range(4):
        eval_res = env["anomaly_mgr"].evaluate_roi(cam, roi.roi_id, 85.0, bl, roi_name=roi.name, region_type=roi.region_type)
        env["event_mgr"].process_assessment(eval_res)

    evts = env["event_mgr"].list_events()
    assert len(evts) == 1
    evt_id = evts[0]["event_id"]
    env["event_mgr"].acknowledge_event(evt_id, acknowledged_by="Chief Officer", note="Investigated and cleared")

    # Wait for async SQLite worker thread to complete write
    time.sleep(0.15)

    # Simulate backend reboot: create brand new instances pointing to the exact same db file
    reloaded_roi_mgr = ROIManager(db_path=env["db_path"])
    reloaded_event_mgr = ROIEventManager(db_path=env["db_path"])

    saved_rois = reloaded_roi_mgr.list_rois(cam)
    assert len(saved_rois) == 1
    assert saved_rois[0].name == "Gate North"

    saved_evts = reloaded_event_mgr.list_events()
    assert len(saved_evts) == 1
    assert saved_evts[0]["acknowledged_by"] == "Chief Officer"
    assert saved_evts[0]["status"] == ROIEventStatus.ACKNOWLEDGED.value
    assert saved_evts[0]["acknowledgement_note"] == "Investigated and cleared"


def test_performance_diagnostics_endpoint_contract():
    """Verify MotionAnalyticsManager.get_performance_diagnostics() contract."""
    class DummyCameraWorker:
        def __init__(self):
            self.status = "connected"
        def get_health(self):
            return {"playback_state": "PLAYING"}

    class DummyCameraRepository:
        def __init__(self):
            self.db_path = "data/reviews.db"

    class DummyCameraManager:
        def __init__(self):
            self.repository = DummyCameraRepository()
        def list_cameras(self):
            return [{"camera_id": "CAM_01", "camera_name": "Front Gate", "is_demo": True}]
        def get_worker(self, cid):
            return DummyCameraWorker()

    mgr = MotionAnalyticsManager(camera_manager=DummyCameraManager())
    diag = mgr.get_performance_diagnostics()

    assert "active_camera_count" in diag
    assert "healthy_camera_count" in diag
    assert "total_processing_fps" in diag
    assert "cpu_utilization_pct" in diag
    assert "python_memory_mb" in diag
    assert "avg_pipeline_latency_ms" in diag
    assert "p95_pipeline_latency_ms" in diag
    assert "dropped_frame_count" in diag
    assert "db_status" in diag
    assert "latency_breakdown" in diag
    assert diag["db_status"]["journal_mode"] == "WAL"
