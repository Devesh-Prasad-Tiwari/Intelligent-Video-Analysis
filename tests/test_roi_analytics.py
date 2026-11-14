"""
tests/test_roi_analytics.py
===========================
Unit tests for per-ROI independent quantitative motion analytics (Stage 12.3.7).
Verifies:
  - Per-ROI independent motion energy, percentage, and pixel tracking
  - Continuous active duration calculation and reset logic
  - Activity trend classification (INCREASING, DECREASING, STABLE)
  - Sensitivity weighting (attenuation / amplification)
  - Rolling history maintenance and eviction
"""

import time
import numpy as np
import pytest

from api.spatial_motion_filter import ROITracker, SpatialMotionFilter
from api.roi_manager import ROIManager, RegionType


def test_roi_tracker_basic_update():
    """Verify ROITracker records samples and produces valid latest stats."""
    tracker = ROITracker(camera_id="CAM_01", roi_id="roi_01", max_history=60)
    stats = tracker.update(
        motion_energy=35.5,
        motion_percentage=2.4,
        pixel_count=180,
        roi_area=7500,
        motion_detected=True,
        epoch=1000.0,
        iso_timestamp="2026-11-14T20:00:00",
    )
    assert stats["camera_id"] == "CAM_01"
    assert stats["roi_id"] == "roi_01"
    assert stats["motion_energy"] == 35.5
    assert stats["motion_percentage"] == 2.4
    assert stats["pixel_count"] == 180
    assert stats["roi_area"] == 7500
    assert stats["motion_detected"] is True
    assert stats["samples_count"] == 1


def test_roi_continuous_active_duration():
    """Verify active duration accumulates when motion is detected and resets when clear."""
    tracker = ROITracker(camera_id="CAM_01", roi_id="roi_01")

    # Sample 1 at t=0
    s1 = tracker.update(20.0, 1.0, 50, 5000, True, epoch=100.0)
    assert s1["continuous_active_duration_sec"] == 0.0

    # Sample 2 at t=2.5s (sustained motion)
    s2 = tracker.update(25.0, 1.2, 60, 5000, True, epoch=102.5)
    assert s2["continuous_active_duration_sec"] == 2.5

    # Sample 3 at t=5.0s (still sustained motion)
    s3 = tracker.update(22.0, 1.1, 55, 5000, True, epoch=105.0)
    assert s3["continuous_active_duration_sec"] == 5.0

    # Sample 4 at t=6.0s (motion stopped)
    s4 = tracker.update(0.0, 0.0, 0, 5000, False, epoch=106.0)
    assert s4["continuous_active_duration_sec"] == 0.0
    assert s4["motion_detected"] is False


def test_roi_activity_trend_classification():
    """Verify trend is classified as INCREASING, DECREASING, or STABLE."""
    tracker = ROITracker(camera_id="CAM_01", roi_id="roi_01", max_history=60)

    # Feed increasing values
    for i in range(10):
        tracker.update(float(10 + i * 5), 1.0, 50, 5000, True, epoch=100.0 + i)
    assert tracker.get_latest_stats()["activity_trend"] == "INCREASING"

    # Feed decreasing values
    for i in range(10):
        tracker.update(float(60 - i * 5), 1.0, 50, 5000, True, epoch=110.0 + i)
    assert tracker.get_latest_stats()["activity_trend"] == "DECREASING"

    # Feed stable values
    for i in range(10):
        tracker.update(20.0, 1.0, 50, 5000, True, epoch=120.0 + i)
    assert tracker.get_latest_stats()["activity_trend"] == "STABLE"


def test_sensitivity_weighting_effect():
    """Verify sensitivity multiplier scales energy appropriately."""
    mgr = ROIManager(db_path=":memory:")
    filt = SpatialMotionFilter(roi_manager=mgr)

    # Zone 1: low sensitivity (0.5x)
    mgr.create_roi("CAM_01", "LowSens", [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]], sensitivity=0.5)
    # Zone 2: high sensitivity (1.5x)
    mgr.create_roi("CAM_01", "HighSens", [[0.6, 0.6], [0.9, 0.6], [0.9, 0.9], [0.6, 0.9]], sensitivity=1.5)

    w, h = 320, 240
    # Uniform 20% threshold pattern and uniform diff of 5 across entire frame
    diff = np.full((h, w), 5, dtype=np.uint8)
    thresh = np.zeros((h, w), dtype=np.uint8)
    thresh[::5, :] = 255  # exactly 20% coverage in every sub-region

    res = filt.filter_motion("CAM_01", diff, thresh)
    rois_stats = {r["name"]: r for r in res["rois"]}

    low_energy = rois_stats["LowSens"]["motion_energy"]
    high_energy = rois_stats["HighSens"]["motion_energy"]

    assert high_energy > low_energy
    assert high_energy / max(0.1, low_energy) == pytest.approx(3.0, rel=0.1)


def test_rolling_history_bounded():
    """Verify tracker history does not exceed max_history and properly evicts oldest samples."""
    tracker = ROITracker(camera_id="CAM_01", roi_id="roi_01", max_history=15)
    for i in range(30):
        tracker.update(float(i), 1.0, 50, 5000, False, epoch=float(i))

    assert len(tracker._energy_history) == 15
    # Oldest sample should be 15
    assert tracker._energy_history[0] == 15.0
    # Newest sample should be 29
    assert tracker._energy_history[-1] == 29.0
