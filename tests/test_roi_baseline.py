"""
tests/test_roi_baseline.py
==========================
Unit tests for Stage 12.3.8: ROI-Specific Adaptive Baseline Management.
Verifies:
1. Baseline initialization, sample ingestion, and status progression (INIT -> LEARNING -> READY).
2. Robust statistics calculation: rolling median, MAD, EMA, std, and Z-score.
3. Safe version compatibility handling: incrementing roi_version resets baseline to prevent stale reuse.
4. Excluded ROI handling: RegionType.EXCLUDED is marked EXCLUDED and suppressed from normal alarms.
5. Controlled reset functionality at individual and camera levels.
6. Camera and ROI isolation: independent baselines for distinct ROIs on the same or different cameras.
"""

import numpy as np
import pytest

from api.roi_baseline import (
    ROIBaselineLearningStatus,
    ROIBaselineManager,
    ROIBaselineTracker,
)
from api.roi_manager import RegionType


def test_roi_baseline_initialization_and_progression():
    """Verify state transitions: INIT (< 10) -> LEARNING (10 to min_ready) -> READY (>= min_ready)."""
    tracker = ROIBaselineTracker(
        camera_id="CAM_01",
        roi_id="roi_test_1",
        roi_name="Perimeter Gate",
        min_ready_samples=25,
        history_capacity=50,
    )

    stats = tracker.get_stats()
    assert stats["learning_status"] == ROIBaselineLearningStatus.INIT.value
    assert stats["observations"] == 0
    assert stats["confidence"] == 0.0

    # Ingest 5 samples (< 10)
    for _ in range(5):
        stats = tracker.update(energy=10.0)
    assert stats["learning_status"] == ROIBaselineLearningStatus.INIT.value
    assert stats["observations"] == 5

    # Ingest 10 more samples (total 15 -> LEARNING)
    for _ in range(10):
        stats = tracker.update(energy=12.0)
    assert stats["learning_status"] == ROIBaselineLearningStatus.LEARNING.value
    assert stats["observations"] == 15
    assert 0.0 < stats["confidence"] < 1.0

    # Ingest 15 more samples (total 30 >= 25 -> READY)
    for _ in range(15):
        stats = tracker.update(energy=11.0)
    assert stats["learning_status"] == ROIBaselineLearningStatus.READY.value
    assert stats["observations"] == 30
    assert stats["confidence"] == 1.0


def test_roi_baseline_robust_statistics():
    """Verify rolling median, MAD, EMA, and Robust Z-score computations."""
    tracker = ROIBaselineTracker(
        camera_id="CAM_01",
        roi_id="roi_test_2",
        min_ready_samples=20,
    )

    # Ingest 25 samples around energy = 20.0 with minor variance
    for e in [19.0, 20.0, 21.0, 20.0, 19.5, 20.5] * 4:
        tracker.update(energy=e)

    stats = tracker.get_stats()
    assert stats["learning_status"] == ROIBaselineLearningStatus.READY.value
    assert 19.5 <= stats["rolling_median"] <= 20.5
    assert stats["mad"] >= 0.5
    assert 19.0 <= stats["ema"] <= 21.0

    # Now ingest a strong outlier (e.g. 70.0)
    outlier_stats = tracker.update(energy=70.0)
    assert outlier_stats["current_motion_energy"] == 70.0
    assert outlier_stats["robust_z_score"] > 3.0
    assert outlier_stats["normal_range_min"] < stats["rolling_median"] < outlier_stats["normal_range_max"]


def test_roi_baseline_version_compatibility_reset():
    """Verify that when an ROI's configuration version changes, baseline is safely recalibrated."""
    tracker = ROIBaselineTracker(
        camera_id="CAM_01",
        roi_id="roi_test_3",
        roi_version=1,
        min_ready_samples=20,
    )

    # Train v1 to READY
    for _ in range(25):
        tracker.update(energy=5.0, roi_version=1)
    stats1 = tracker.get_stats()
    assert stats1["learning_status"] == ROIBaselineLearningStatus.READY.value
    assert stats1["roi_version"] == 1
    assert stats1["version_reset_count"] == 0

    # Ingest sample with roi_version = 2 (e.g. operator edited polygon or sensitivity)
    stats2 = tracker.update(energy=45.0, roi_version=2)
    assert stats2["roi_version"] == 2
    assert stats2["version_reset_count"] == 1
    assert stats2["observations"] == 1
    assert stats2["learning_status"] == ROIBaselineLearningStatus.INIT.value


def test_roi_baseline_excluded_zone_suppression():
    """Verify that EXCLUDED region baselines are classified as EXCLUDED and suppressed."""
    tracker = ROIBaselineTracker(
        camera_id="CAM_02",
        roi_id="roi_exc_1",
        region_type=RegionType.EXCLUDED.value,
        min_ready_samples=20,
    )

    for _ in range(30):
        stats = tracker.update(energy=85.0)

    assert stats["region_type"] == RegionType.EXCLUDED.value
    assert stats["learning_status"] == ROIBaselineLearningStatus.EXCLUDED.value
    assert stats["confidence"] == 0.0


def test_roi_baseline_controlled_reset():
    """Verify manual baseline reset clears history and resets EMA."""
    tracker = ROIBaselineTracker(
        camera_id="CAM_01",
        roi_id="roi_reset_1",
        min_ready_samples=15,
    )

    for _ in range(20):
        tracker.update(energy=25.0)
    assert tracker.get_stats()["learning_status"] == ROIBaselineLearningStatus.READY.value

    tracker.reset()
    stats = tracker.get_stats()
    assert stats["learning_status"] == ROIBaselineLearningStatus.INIT.value
    assert stats["observations"] == 0
    assert stats["ema"] == 0.0


def test_roi_baseline_manager_isolation_and_lifecycle():
    """Verify ROIBaselineManager provides camera and ROI isolation and clean eviction."""
    mgr = ROIBaselineManager(default_min_ready=20)

    # Update two distinct ROIs on CAM_01
    mgr.update_roi_baseline("CAM_01", "roi_A", energy=10.0)
    mgr.update_roi_baseline("CAM_01", "roi_B", energy=50.0)

    # Update ROI on CAM_02
    mgr.update_roi_baseline("CAM_02", "roi_A", energy=90.0)

    bl_1a = mgr.get_roi_baseline("CAM_01", "roi_A")
    bl_1b = mgr.get_roi_baseline("CAM_01", "roi_B")
    bl_2a = mgr.get_roi_baseline("CAM_02", "roi_A")

    assert bl_1a["current_motion_energy"] == 10.0
    assert bl_1b["current_motion_energy"] == 50.0
    assert bl_2a["current_motion_energy"] == 90.0

    # Summary
    summary = mgr.get_summary()
    assert summary["total_roi_baselines"] == 3

    # Reset single ROI
    assert mgr.reset_roi_baseline("CAM_01", "roi_A") is True
    assert mgr.get_roi_baseline("CAM_01", "roi_A")["observations"] == 0
    assert mgr.get_roi_baseline("CAM_01", "roi_B")["observations"] == 1

    # Evict deleted ROI
    assert mgr.evict_deleted_roi("CAM_01", "roi_A") is True
    assert mgr.get_roi_baseline("CAM_01", "roi_A") is None

