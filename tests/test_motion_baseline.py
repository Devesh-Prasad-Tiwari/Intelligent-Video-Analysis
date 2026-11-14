"""
tests/test_motion_baseline.py
=============================
Unit tests for Adaptive Baseline Learning Engine (Stage 12.3.3).
"""

import numpy as np
import pytest

from api.motion_baseline import (
    BaselineLearningStatus,
    CameraBaselineTracker,
    MotionBaselineManager,
)


def test_baseline_tracker_initial_state():
    tracker = CameraBaselineTracker(camera_id="CAM_TEST_01", min_ready_samples=30)
    stats = tracker.get_stats()

    assert stats["camera_id"] == "CAM_TEST_01"
    assert stats["learning_status"] == BaselineLearningStatus.INSUFFICIENT_DATA.value
    assert stats["observations"] == 0
    assert stats["confidence"] == 0.0
    assert stats["ema_energy"] == 0.0
    assert stats["median_energy"] == 0.0
    assert stats["mad"] == 0.0


def test_baseline_tracker_learning_progression():
    tracker = CameraBaselineTracker(camera_id="CAM_TEST_02", min_ready_samples=20)

    # 1. First 5 samples -> INITIALIZING (< 10)
    for i in range(5):
        stats = tracker.update(energy=10.0 + i)
    assert stats["learning_status"] == BaselineLearningStatus.INITIALIZING.value
    assert stats["observations"] == 5
    assert stats["confidence"] < 0.3

    # 2. Next 10 samples (total 15) -> LEARNING (10 <= N < 20)
    for i in range(10):
        stats = tracker.update(energy=12.0)
    assert stats["learning_status"] == BaselineLearningStatus.LEARNING.value
    assert stats["observations"] == 15
    assert 0.5 <= stats["confidence"] < 1.0

    # 3. Next 10 samples (total 25 >= 20) -> READY
    for i in range(10):
        stats = tracker.update(energy=12.0)
    assert stats["learning_status"] == BaselineLearningStatus.READY.value
    assert stats["observations"] == 25
    assert stats["confidence"] == 1.0


def test_baseline_ema_calculation():
    # alpha = 0.1
    tracker = CameraBaselineTracker(camera_id="CAM_EMA", alpha=0.1)

    # First value initializes EMA
    stats = tracker.update(energy=50.0)
    assert pytest.approx(stats["ema_energy"], 0.01) == 50.0

    # Second value: 0.1 * 100.0 + 0.9 * 50.0 = 10.0 + 45.0 = 55.0
    stats = tracker.update(energy=100.0)
    assert pytest.approx(stats["ema_energy"], 0.01) == 55.0

    # Third value: 0.1 * 50.0 + 0.9 * 55.0 = 5.0 + 49.5 = 54.5
    stats = tracker.update(energy=50.0)
    assert pytest.approx(stats["ema_energy"], 0.01) == 54.5


def test_baseline_median_and_mad_calculation():
    tracker = CameraBaselineTracker(camera_id="CAM_MAD")

    # Supply known sample series: [10, 12, 14, 16, 18, 20, 22]
    # Median = 16.0
    # Absolute diffs from median: [6, 4, 2, 0, 2, 4, 6]
    # Sorted abs diffs: [0, 2, 2, 4, 4, 6, 6]
    # MAD = 4.0
    for v in [10.0, 12.0, 14.0, 16.0, 18.0, 20.0, 22.0]:
        stats = tracker.update(v)

    assert pytest.approx(stats["median_energy"], 0.1) == 16.0
    assert pytest.approx(stats["mad"], 0.1) == 4.0
    # Normal range: [16 - 2*4, 16 + 2*4] = [8.0, 24.0]
    assert pytest.approx(stats["normal_range_min"], 0.1) == 8.0
    assert pytest.approx(stats["normal_range_max"], 0.1) == 24.0


def test_baseline_outlier_learning_damping():
    tracker_standard = CameraBaselineTracker(camera_id="CAM_STD", alpha=0.1)
    tracker_damped = CameraBaselineTracker(camera_id="CAM_DAMPED", alpha=0.1)

    # Prime both with baseline 20.0
    tracker_standard.update(20.0)
    tracker_damped.update(20.0)

    # Send massive spike 100.0
    # Standard update
    s_std = tracker_standard.update(100.0, is_outlier=False)
    # Damped outlier update (effective alpha = 0.1 / 5 = 0.02)
    s_damped = tracker_damped.update(100.0, is_outlier=True)

    # Standard EMA: 0.1 * 100 + 0.9 * 20 = 28.0
    assert pytest.approx(s_std["ema_energy"], 0.1) == 28.0
    # Damped EMA: 0.02 * 100 + 0.98 * 20 = 2.0 + 19.6 = 21.6
    assert pytest.approx(s_damped["ema_energy"], 0.1) == 21.6
    assert s_damped["ema_energy"] < s_std["ema_energy"]


def test_baseline_paused_handling():
    tracker = CameraBaselineTracker(camera_id="CAM_PAUSE")
    for _ in range(15):
        tracker.update(energy=15.0)

    # Update with paused state
    stats = tracker.update(energy=90.0, is_paused=True)
    assert stats["learning_status"] == BaselineLearningStatus.PAUSED.value
    assert stats["confidence"] == 0.0
    # History must not have accepted the paused value
    assert stats["observations"] == 15


def test_baseline_reset():
    tracker = CameraBaselineTracker(camera_id="CAM_RESET")
    for _ in range(25):
        tracker.update(energy=30.0)

    assert tracker.get_stats()["observations"] == 25
    tracker.reset()

    after_reset = tracker.get_stats()
    assert after_reset["observations"] == 0
    assert after_reset["learning_status"] == BaselineLearningStatus.INSUFFICIENT_DATA.value
    assert after_reset["ema_energy"] == 0.0


def test_baseline_manager_per_camera_independence():
    mgr = MotionBaselineManager(min_ready_samples=15)

    # Camera 1 is normally low motion (~5.0)
    for _ in range(20):
        mgr.update_baseline("CAM_LOW", 5.0)

    # Camera 2 is normally moderate motion (~35.0)
    for _ in range(20):
        mgr.update_baseline("CAM_HIGH", 35.0)

    b1 = mgr.get_baseline("CAM_LOW")
    b2 = mgr.get_baseline("CAM_HIGH")

    assert pytest.approx(b1["median_energy"], 0.5) == 5.0
    assert pytest.approx(b2["median_energy"], 0.5) == 35.0
    assert b1["learning_status"] == BaselineLearningStatus.READY.value
    assert b2["learning_status"] == BaselineLearningStatus.READY.value

    # Reset CAM_LOW only
    mgr.reset_camera_baseline("CAM_LOW")
    assert mgr.get_baseline("CAM_LOW")["observations"] == 0
    # CAM_HIGH remains untouched
    assert mgr.get_baseline("CAM_HIGH")["observations"] == 20
