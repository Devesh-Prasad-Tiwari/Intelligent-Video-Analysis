"""
tests/test_spatial_motion_filter.py
===================================
Unit tests for Spatial Motion Filter and OpenCV mask rasterization (Stage 12.3.7).
Verifies:
  - Resolution-independent polygon mask rasterization
  - Mask caching and version-based cache invalidation
  - Overlap priority rules:
      - MONITORED inclusion masking
      - EXCLUDED strict suppression priority
      - Overlapping MONITORED and EXCLUDED regions
  - Non-destructive annotation on raw frame buffers
"""

import os
import tempfile
import cv2
import numpy as np
import pytest

from api.roi_manager import ROIManager, RegionType, CameraROI
from api.spatial_motion_filter import SpatialMotionFilter, REGION_COLOR_MAP_BGR


@pytest.fixture
def temp_manager():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    mgr = ROIManager(db_path=path)
    yield mgr
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


@pytest.fixture
def spatial_filter(temp_manager):
    return SpatialMotionFilter(roi_manager=temp_manager)


def test_mask_rasterization_and_cache(spatial_filter, temp_manager):
    """Verify polygon is correctly rasterized to OpenCV uint8 binary mask and cached."""
    poly = [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]]
    roi = temp_manager.create_roi("CAM_01", "Zone A", poly, RegionType.MONITORED.value)

    w, h = 320, 240
    mask1 = spatial_filter._get_roi_mask(roi, w, h)
    assert mask1.shape == (h, w)
    assert mask1.dtype == np.uint8

    # Inside polygon should be 255
    assert mask1[int(0.4 * h), int(0.4 * w)] == 255
    # Outside polygon should be 0
    assert mask1[int(0.05 * h), int(0.05 * w)] == 0

    # Cache hit
    mask2 = spatial_filter._get_roi_mask(roi, w, h)
    assert mask1 is mask2

    # Invalidate cache
    spatial_filter.invalidate_cache("CAM_01")
    assert len(spatial_filter._mask_cache) == 0


def test_monitored_inclusion_masking(spatial_filter, temp_manager):
    """Verify motion outside MONITORED zone is masked out to 0."""
    # Monitored rectangle in left half: [0.1, 0.1] to [0.4, 0.9]
    poly = [[0.1, 0.1], [0.4, 0.1], [0.4, 0.9], [0.1, 0.9]]
    temp_manager.create_roi("CAM_01", "Left Monitor", poly, RegionType.MONITORED.value)

    w, h = 320, 240
    # Create diff image with motion everywhere
    diff = np.full((h, w), 80, dtype=np.uint8)
    thresh = np.full((h, w), 255, dtype=np.uint8)

    filtered = spatial_filter.filter_motion("CAM_01", diff, thresh)
    assert filtered["has_rois"] is True
    f_diff = filtered["filtered_diff"]
    f_thresh = filtered["filtered_thresh"]

    # Inside left zone: motion preserved
    assert f_diff[int(0.5 * h), int(0.25 * w)] == 80
    assert f_thresh[int(0.5 * h), int(0.25 * w)] == 255

    # Right half (outside monitored zone): motion completely masked to 0
    assert f_diff[int(0.5 * h), int(0.75 * w)] == 0
    assert f_thresh[int(0.5 * h), int(0.75 * w)] == 0


def test_excluded_suppression_priority(spatial_filter, temp_manager):
    """Verify EXCLUDED zones strictly suppress motion even if overlapping a MONITORED zone."""
    w, h = 320, 240
    # Large MONITORED zone covering [0.1, 0.1] to [0.9, 0.9]
    poly_mon = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
    temp_manager.create_roi("CAM_01", "Broad Monitor", poly_mon, RegionType.MONITORED.value)

    # Smaller EXCLUDED zone in center: [0.4, 0.4] to [0.6, 0.6] (e.g. swaying foliage)
    poly_exc = [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]]
    temp_manager.create_roi("CAM_01", "Foliage Mask", poly_exc, RegionType.EXCLUDED.value)

    diff = np.full((h, w), 100, dtype=np.uint8)
    thresh = np.full((h, w), 255, dtype=np.uint8)

    filtered = spatial_filter.filter_motion("CAM_01", diff, thresh)
    f_diff = filtered["filtered_diff"]

    # In center (excluded): strictly suppressed to 0
    assert f_diff[int(0.5 * h), int(0.5 * w)] == 0

    # In outer monitored zone: preserved
    assert f_diff[int(0.2 * h), int(0.2 * w)] == 100

    # Outside monitored zone: masked to 0
    assert f_diff[int(0.05 * h), int(0.05 * w)] == 0


def test_excluded_only_mode(spatial_filter, temp_manager):
    """Verify when only EXCLUDED regions exist, the rest of the frame remains monitored."""
    w, h = 320, 240
    # Only an excluded region in bottom-right corner
    poly_exc = [[0.7, 0.7], [0.95, 0.7], [0.95, 0.95], [0.7, 0.95]]
    temp_manager.create_roi("CAM_01", "Corner Excluded", poly_exc, RegionType.EXCLUDED.value)

    diff = np.full((h, w), 90, dtype=np.uint8)
    thresh = np.full((h, w), 255, dtype=np.uint8)

    filtered = spatial_filter.filter_motion("CAM_01", diff, thresh)
    f_diff = filtered["filtered_diff"]

    # In excluded corner: suppressed to 0
    assert f_diff[int(0.85 * h), int(0.85 * w)] == 0

    # Everywhere else: preserved
    assert f_diff[int(0.3 * h), int(0.3 * w)] == 90


def test_non_destructive_frame_annotation(spatial_filter, temp_manager):
    """Verify annotate_rois_on_frame creates a copy and does not mutate the original buffer."""
    poly = [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]]
    temp_manager.create_roi("CAM_01", "Test Zone", poly, RegionType.MONITORED.value)

    orig = np.zeros((240, 320, 3), dtype=np.uint8)
    orig_copy = orig.copy()

    annotated = spatial_filter.annotate_rois_on_frame(orig, "CAM_01")
    # Original frame must be unmodified
    assert np.array_equal(orig, orig_copy)
    # Annotated frame has polygon drawn (non-zero pixels)
    assert not np.array_equal(annotated, orig)


def test_empty_rois_passthrough(spatial_filter):
    """Verify when no ROIs exist, filter_motion passes diff and thresh through without modification."""
    w, h = 320, 240
    diff = np.full((h, w), 45, dtype=np.uint8)
    thresh = np.full((h, w), 255, dtype=np.uint8)

    res = spatial_filter.filter_motion("CAM_EMPTY", diff, thresh)
    assert res["has_rois"] is False
    assert np.array_equal(res["filtered_diff"], diff)
    assert np.array_equal(res["filtered_thresh"], thresh)
    assert res["effective_mask"] is None
