"""
tests/test_roi_manager.py
=========================
Unit tests for Region of Interest (ROI) Manager (Stage 12.3.7).
Verifies:
  - SQLite schema initialization and persistence
  - ROI creation, update, retrieval, deletion (CRUD)
  - Camera-level isolation
  - Duplicate name prevention within camera scope
  - Configuration version increments
  - Enable/disable state toggling
"""

import os
import tempfile
import pytest

from api.roi_manager import ROIManager, RegionType, CameraROI


@pytest.fixture
def temp_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


@pytest.fixture
def manager(temp_db):
    return ROIManager(db_path=temp_db)


def test_create_and_get_roi(manager):
    """Verify creating a valid ROI persists and can be retrieved."""
    poly = [[0.1, 0.1], [0.8, 0.1], [0.8, 0.8], [0.1, 0.8]]
    roi = manager.create_roi(
        camera_id="CAM_TEST_01",
        name="North Perimeter",
        polygon=poly,
        region_type=RegionType.MONITORED.value,
        sensitivity=1.25,
        enabled=True,
    )
    assert roi.roi_id.startswith("roi_CAM_TEST_01_")
    assert roi.camera_id == "CAM_TEST_01"
    assert roi.name == "North Perimeter"
    assert roi.region_type == RegionType.MONITORED.value
    assert roi.sensitivity == 1.25
    assert roi.enabled is True
    assert roi.version == 1

    fetched = manager.get_roi("CAM_TEST_01", roi.roi_id)
    assert fetched is not None
    assert fetched.roi_id == roi.roi_id
    assert fetched.polygon == poly


def test_duplicate_name_rejection(manager):
    """Verify duplicate ROI names within the same camera are rejected."""
    poly = [[0.2, 0.2], [0.5, 0.2], [0.5, 0.5], [0.2, 0.5]]
    manager.create_roi(camera_id="CAM_TEST_01", name="Sector Alpha", polygon=poly)

    with pytest.raises(ValueError, match="already exists"):
        manager.create_roi(camera_id="CAM_TEST_01", name="Sector Alpha", polygon=poly)


def test_camera_isolation(manager):
    """Verify cameras are isolated; same name can exist in different cameras, list filters by camera."""
    poly = [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]]
    roi1 = manager.create_roi(camera_id="CAM_01", name="Gate Zone", polygon=poly)
    roi2 = manager.create_roi(camera_id="CAM_02", name="Gate Zone", polygon=poly)

    c1_rois = manager.list_rois("CAM_01")
    c2_rois = manager.list_rois("CAM_02")

    assert len(c1_rois) == 1
    assert len(c2_rois) == 1
    assert c1_rois[0].roi_id == roi1.roi_id
    assert c2_rois[0].roi_id == roi2.roi_id
    assert manager.get_roi("CAM_01", roi2.roi_id) is None


def test_update_roi_version_increment(manager):
    """Verify updating ROI modifies fields and increments configuration version."""
    poly1 = [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]]
    roi = manager.create_roi(camera_id="CAM_01", name="Zone 1", polygon=poly1, sensitivity=1.0)
    assert roi.version == 1
    ver_pre = manager.get_config_version("CAM_01")

    poly2 = [[0.2, 0.2], [0.7, 0.2], [0.7, 0.7], [0.2, 0.7]]
    updated = manager.update_roi("CAM_01", roi.roi_id, {"polygon": poly2, "sensitivity": 1.75})
    assert updated.version == 2
    assert updated.sensitivity == 1.75
    assert updated.polygon == poly2
    assert manager.get_config_version("CAM_01") > ver_pre


def test_set_roi_enabled_and_filter(manager):
    """Verify toggling enabled state and filtering list_rois by enabled_only."""
    poly = [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]]
    roi = manager.create_roi(camera_id="CAM_01", name="Zone A", polygon=poly, enabled=True)

    manager.set_roi_enabled("CAM_01", roi.roi_id, False)
    assert len(manager.list_rois("CAM_01", enabled_only=False)) == 1
    assert len(manager.list_rois("CAM_01", enabled_only=True)) == 0

    manager.set_roi_enabled("CAM_01", roi.roi_id, True)
    assert len(manager.list_rois("CAM_01", enabled_only=True)) == 1


def test_delete_roi_and_clear(manager):
    """Verify deleting individual ROIs and clearing camera configurations."""
    poly = [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]]
    roi1 = manager.create_roi(camera_id="CAM_01", name="Zone 1", polygon=poly)
    roi2 = manager.create_roi(camera_id="CAM_01", name="Zone 2", polygon=[[0.5, 0.5], [0.9, 0.5], [0.9, 0.9], [0.5, 0.9]])

    assert len(manager.list_rois("CAM_01")) == 2

    ok = manager.delete_roi("CAM_01", roi1.roi_id)
    assert ok is True
    assert len(manager.list_rois("CAM_01")) == 1
    assert manager.get_roi("CAM_01", roi1.roi_id) is None

    cleared = manager.clear_camera_rois("CAM_01")
    assert cleared == 1
    assert len(manager.list_rois("CAM_01")) == 0

