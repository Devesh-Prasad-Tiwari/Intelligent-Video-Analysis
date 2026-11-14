"""
tests/test_roi_environmental_integration.py
============================================
Integration test suite for Stage 12.3.7: ROI Intelligence & Spatial Motion Filtering
under real-world environmental disturbances.

Demonstrates and verifies:
1. Foliage suppression in EXCLUDED zone: synthetic wind-blown foliage motion is completely
   masked out, reducing false positive motion to 0.0%.
2. Simultaneous target detection: true movement in a MONITORED zone is reliably detected
   while adjacent EXCLUDED foliage movement is completely suppressed.
3. Camera baseline stability: continuous foliage noise does not distort the camera baseline
   or trigger false anomaly alerts when covered by an EXCLUDED zone.
4. Glare / Environmental reflection filtering: localized solar glare / reflection in an
   EXCLUDED zone is suppressed without desensitizing adjacent MONITORED zones.
"""

import os
import tempfile
import numpy as np
import pytest

from api.roi_manager import ROIManager
from api.spatial_motion_filter import SpatialMotionFilter
from api.motion_detector import MotionDetector, CameraBaselineTracker


@pytest.fixture
def temp_roi_setup():
    temp_dir = tempfile.mkdtemp()
    db_path = os.path.join(temp_dir, "test_roi_env.db")
    mgr = ROIManager(db_path=db_path)
    filt = SpatialMotionFilter(roi_manager=mgr)
    detector = MotionDetector(
        analysis_width=320,
        analysis_height=240,
        motion_percentage_threshold=0.5,
    )
    yield mgr, filt, detector
    try:
        os.remove(db_path)
        os.rmdir(temp_dir)
    except OSError:
        pass


def test_foliage_exclusion_suppresses_false_motion(temp_roi_setup):
    """
    Test that wind-blown foliage motion located entirely inside an EXCLUDED zone
    is completely filtered out, resulting in zero motion detected at the camera level.
    """
    mgr, filt, detector = temp_roi_setup
    cam_id = "CAM_TEST_ENV"

    # Define EXCLUDED zone over left half where tree / foliage is swaying
    # Left half: x from 0.0 to 0.5, y from 0.0 to 1.0
    foliage_poly = [[0.0, 0.0], [0.48, 0.0], [0.48, 1.0], [0.0, 1.0]]
    mgr.create_roi(
        camera_id=cam_id,
        name="Windblown Foliage Zone",
        polygon=foliage_poly,
        region_type="EXCLUDED",
        sensitivity=1.0,
        enabled=True,
    )

    # Initialize two independent detectors with 15 static frames
    detector_raw = MotionDetector(analysis_width=320, analysis_height=240, motion_percentage_threshold=0.5)
    detector_filtered = MotionDetector(analysis_width=320, analysis_height=240, motion_percentage_threshold=0.5)
    base_frame = np.ones((240, 320, 3), dtype=np.uint8) * 100
    for _ in range(15):
        detector_raw.process_frame(base_frame.copy())
        detector_filtered.process_frame(base_frame.copy())

    # Simulate 10 frames of foliage motion (moving foliage patches inside left half only)
    detected_without_filter = 0
    detected_with_filter = 0

    for i in range(10):
        frame = base_frame.copy()
        # Moving foliage cluster in left half (x between 30 and 130, y between 40 and 180)
        offset = (i * 7) % 25
        frame[40 + offset:150 + offset, 30:120] = 230

        # 1. Test WITHOUT spatial filter (raw baseline behavior)
        stats_raw = detector_raw.process_frame(frame.copy(), spatial_filter=None, camera_id=cam_id)
        if stats_raw["motion_detected"]:
            detected_without_filter += 1

        # 2. Test WITH spatial filter (ROI intelligence active)
        stats_filtered = detector_filtered.process_frame(frame.copy(), spatial_filter=filt, camera_id=cam_id)
        if stats_filtered["motion_detected"]:
            detected_with_filter += 1

    # Raw frame should trigger motion due to moving foliage
    assert detected_without_filter >= 8, f"Expected raw frames to detect motion, got {detected_without_filter}"
    # Filtered frame should suppress 100% of the foliage false alarms
    assert detected_with_filter == 0, f"Expected filtered frames to suppress false alarms, got {detected_with_filter}"
    assert stats_filtered["motion_percentage"] < 0.2


def test_simultaneous_monitored_target_and_excluded_foliage(temp_roi_setup):
    """
    Test scenario where moving target enters MONITORED zone on right half
    while wind disturbs foliage in adjacent EXCLUDED zone on left half.
    The system must cleanly detect the target while suppressing the foliage.
    """
    mgr, filt, detector = temp_roi_setup
    cam_id = "CAM_TEST_ENV"

    # Zone 1: EXCLUDED tree on left
    mgr.create_roi(
        camera_id=cam_id,
        name="Foliage Exclusion",
        polygon=[[0.0, 0.0], [0.45, 0.0], [0.45, 1.0], [0.0, 1.0]],
        region_type="EXCLUDED",
        sensitivity=1.0,
        enabled=True,
    )
    # Zone 2: MONITORED road / perimeter on right
    mgr.create_roi(
        camera_id=cam_id,
        name="Perimeter Pathway",
        polygon=[[0.55, 0.0], [1.0, 0.0], [1.0, 1.0], [0.55, 1.0]],
        region_type="MONITORED",
        sensitivity=1.2,
        enabled=True,
    )

    # Initialize background
    base_frame = np.ones((240, 320, 3), dtype=np.uint8) * 80
    for _ in range(15):
        detector.process_frame(base_frame.copy())

    rng = np.random.RandomState(99)

    # Simulate frame with BOTH foliage commotion on left AND true vehicle/person on right
    frame = base_frame.copy()
    # Left: foliage flutter
    frame[40:180, 20:120] = rng.randint(20, 220, (140, 100, 3), dtype=np.uint8)
    # Right: moving white vehicle block (x: 200 to 280, y: 100 to 180)
    frame[100:180, 200:280] = 250

    stats = detector.process_frame(frame, spatial_filter=filt, camera_id=cam_id)

    # Must detect motion because of right target
    assert stats["motion_detected"] is True
    # Contours should be localized strictly to the right half (x >= 170)
    if stats["largest_motion_region"]:
        x, y, w, h = stats["largest_motion_region"]
        assert x >= 170, f"Largest contour should be on the right side, but got x={x}"

    # Check per-ROI analytics
    roi_analytics = stats.get("rois", [])
    assert len(roi_analytics) == 2

    # Map by name
    by_name = {r["name"]: r for r in roi_analytics}
    assert "Perimeter Pathway" in by_name
    assert "Foliage Exclusion" in by_name

    # The monitored perimeter must have significant motion
    assert by_name["Perimeter Pathway"]["motion_energy"] > 10.0
    assert by_name["Perimeter Pathway"]["motion_detected"] is True


def test_roi_baseline_stability_under_foliage(temp_roi_setup):
    """
    Test that continuous environmental noise in an EXCLUDED zone maintains
    stable baseline motion metrics and prevents false anomaly triggers.
    """
    mgr, filt, detector = temp_roi_setup
    cam_id = "CAM_TEST_ENV"

    mgr.create_roi(
        camera_id=cam_id,
        name="Wind Zone",
        polygon=[[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]],
        region_type="EXCLUDED",
        sensitivity=1.0,
        enabled=True,
    )

    baseline_tracker = CameraBaselineTracker(camera_id=cam_id, buffer_size=60)
    base_frame = np.ones((240, 320, 3), dtype=np.uint8) * 120
    for _ in range(10):
        detector.process_frame(base_frame.copy())

    rng = np.random.RandomState(7)
    energies = []

    # Stream 20 frames of high noise inside the excluded zone
    for _ in range(20):
        frame = base_frame.copy()
        frame[50:190, 50:270] = rng.randint(0, 255, (140, 220, 3), dtype=np.uint8)
        res = detector.process_frame(frame, spatial_filter=filt, camera_id=cam_id)
        e = res["motion_energy"]
        energies.append(e)
        baseline_tracker.update(e)

    # Since all noise was inside the EXCLUDED zone, effective energy should remain 0
    assert all(e == 0.0 for e in energies), f"Expected 0 energy under full exclusion, got {energies}"
    bl = baseline_tracker.get_baseline()
    assert bl["ema_energy"] == 0.0
    assert bl["median_energy"] == 0.0


def test_roi_glare_filtering(temp_roi_setup):
    """
    Test spatial filtering on simulated solar reflection / glare patch.
    Placing an EXCLUDED zone over a reflective water puddle or metal roof
    suppresses false alarms from specular highlights.
    """
    mgr, filt, detector = temp_roi_setup
    cam_id = "CAM_TEST_ENV"

    # Exclude pond reflection in bottom left
    mgr.create_roi(
        camera_id=cam_id,
        name="Reflective Puddle",
        polygon=[[0.0, 0.6], [0.4, 0.6], [0.4, 1.0], [0.0, 1.0]],
        region_type="EXCLUDED",
        sensitivity=1.0,
        enabled=True,
    )

    base = np.ones((240, 320, 3), dtype=np.uint8) * 90
    for _ in range(12):
        detector.process_frame(base.copy())

    # Frame with bright specular glare patch in bottom-left (x: 10 to 100, y: 160 to 230)
    glare_frame = base.copy()
    glare_frame[160:230, 10:100] = 255  # Saturating glare

    # With exclusion filter
    stats = detector.process_frame(glare_frame, spatial_filter=filt, camera_id=cam_id)
    assert stats["motion_detected"] is False
    assert stats["motion_percentage"] < 0.1
