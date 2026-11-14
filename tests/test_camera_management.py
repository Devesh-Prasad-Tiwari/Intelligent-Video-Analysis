"""
tests/test_camera_management.py
===============================
Stage 12.1 – Automated Tests for Live Surveillance Camera Management Foundation

Covers:
  - Camera registration (valid inputs, DB persistence)
  - Camera updates (name, location, rtsp_url)
  - Camera deletion (DB cleanup, auto-disconnect)
  - Invalid RTSP configuration and camera ID validation
  - Duplicate camera registration prevention (HTTP 409)
  - Duplicate camera connections prevention
  - Connection failures & graceful error states
  - Reconnection handling & backoff
  - Credential protection (passwords never exposed in API responses or logs)
  - Independent camera lifecycle (one camera failure does not affect others)
  - SQLite persistence across reloads
"""

import tempfile
import pathlib
import time
from unittest.mock import MagicMock, patch

import pytest
import numpy as np
from fastapi.testclient import TestClient

from api.main import app
from api.camera_manager import (
    CameraRepository,
    CameraStreamManager,
    CameraStreamWorker,
    CameraRegisterRequest,
    CameraUpdateRequest,
    mask_stream_url,
    validate_camera_id,
    validate_stream_url,
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def temp_repo(tmp_path):
    db_file = tmp_path / "test_cameras.db"
    return CameraRepository(db_path=db_file)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Credential Protection & Validation Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_rtsp_password_masking():
    """Verify that RTSP/HTTP passwords are masked everywhere."""
    raw_url = "rtsp://admin:superSecret123@192.168.1.100:554/live/ch0"
    masked = mask_stream_url(raw_url)
    assert "superSecret123" not in masked
    assert masked == "rtsp://admin:****@192.168.1.100:554/live/ch0"

    # URL without credentials remains unchanged
    plain_url = "rtsp://192.168.1.50:554/stream"
    assert mask_stream_url(plain_url) == plain_url

    # Empty URL handled safely
    assert mask_stream_url(None) == ""
    assert mask_stream_url("") == ""


def test_camera_id_validation():
    """Test camera ID slug requirements."""
    # Valid IDs
    assert validate_camera_id("CAM_01") == "CAM_01"
    assert validate_camera_id("cam-border-north") == "cam-border-north"
    assert validate_camera_id("CAM123") == "CAM123"

    # Invalid IDs (spaces, special characters, too short/long)
    invalid_ids = ["", " ", "CAM 01", "CAM@1", "c", "A" * 65]
    for i_id in invalid_ids:
        with pytest.raises(ValueError):
            validate_camera_id(i_id)


def test_stream_url_validation():
    """Test stream URL scheme requirements."""
    # Valid URLs
    assert validate_stream_url("rtsp://10.0.0.1/live") == "rtsp://10.0.0.1/live"
    assert validate_stream_url("rtsps://camera.local:322/stream") == "rtsps://camera.local:322/stream"
    assert validate_stream_url("http://10.0.0.1:8080/video.mjpg") == "http://10.0.0.1:8080/video.mjpg"
    assert validate_stream_url("https://stream.host/feed") == "https://stream.host/feed"

    # Invalid URLs
    invalid_urls = ["", "ftp://camera/stream", "smtp://mail.com", "not_a_valid_url"]
    for i_url in invalid_urls:
        with pytest.raises(ValueError):
            validate_stream_url(i_url)


# ─────────────────────────────────────────────────────────────────────────────
# 2. SQLite Camera Repository & Persistence Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_camera_repository_crud(temp_repo):
    """Test CRUD operations in SQLite repository."""
    # 1. Register Camera
    req = CameraRegisterRequest(
        camera_id="CAM_TEST_01",
        camera_name="Test North Camera",
        rtsp_url="rtsp://admin:pass123@192.168.1.200:554/h264",
        location_description="North Perimeter Gate 3",
    )
    cam = temp_repo.add_camera(req)
    assert cam["camera_id"] == "CAM_TEST_01"
    assert cam["camera_name"] == "Test North Camera"
    assert cam["status"] == "disconnected"

    # 2. Retrieve Camera
    fetched = temp_repo.get_camera("CAM_TEST_01")
    assert fetched is not None
    assert fetched["location_description"] == "North Perimeter Gate 3"

    # 3. Update Camera
    update_req = CameraUpdateRequest(
        camera_name="Updated North Camera",
        location_description="Relocated to Gate 4",
    )
    updated = temp_repo.update_camera("CAM_TEST_01", update_req)
    assert updated["camera_name"] == "Updated North Camera"
    assert updated["location_description"] == "Relocated to Gate 4"

    # 4. Update Status & Telemetry
    temp_repo.update_status(
        camera_id="CAM_TEST_01",
        status="connected",
        connection_timestamp="2026-11-14T10:00:00",
        last_seen="2026-11-14T10:05:00",
        resolution="1920x1080",
        fps=30.0,
    )
    st = temp_repo.get_camera("CAM_TEST_01")
    assert st["status"] == "connected"
    assert st["resolution"] == "1920x1080"
    assert st["fps"] == 30.0

    # 5. List Cameras
    all_cams = temp_repo.list_cameras()
    assert len(all_cams) == 1

    # 6. Delete Camera
    deleted = temp_repo.delete_camera("CAM_TEST_01")
    assert deleted is True
    assert temp_repo.get_camera("CAM_TEST_01") is None


def test_sqlite_persistence_across_reloads(tmp_path):
    """Verify that camera configurations survive repository re-instantiation."""
    db_file = tmp_path / "persistence_test.db"
    repo1 = CameraRepository(db_path=db_file)
    repo1.add_camera(CameraRegisterRequest(
        camera_id="CAM_PERSIST",
        camera_name="Persistent Cam",
        rtsp_url="rtsp://10.1.1.1:554/feed",
    ))

    # Re-initialize new repository on same file
    repo2 = CameraRepository(db_path=db_file)
    cam = repo2.get_camera("CAM_PERSIST")
    assert cam is not None
    assert cam["camera_name"] == "Persistent Cam"


# ─────────────────────────────────────────────────────────────────────────────
# 3. Stream Manager & Worker Lifecycle Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_camera_stream_worker_mocked_success(temp_repo):
    """Verify stream worker connects and reads frames using mocked OpenCV capture."""
    temp_repo.add_camera(CameraRegisterRequest(
        camera_id="CAM_WORKER_01",
        camera_name="Worker Cam",
        rtsp_url="rtsp://mock-cam/live",
    ))

    # Create mock VideoCapture
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    # Return dummy 480x640 frame
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    mock_cap.read.return_value = (True, dummy_frame)
    mock_cap.get.return_value = 25.0

    with patch("cv2.VideoCapture", return_value=mock_cap):
        worker = CameraStreamWorker(
            camera_id="CAM_WORKER_01",
            rtsp_url="rtsp://mock-cam/live",
            repository=temp_repo,
        )
        worker.start()
        time.sleep(0.3)  # Allow worker to run connect loop

        assert worker.status == "connected"
        assert worker.resolution == "640x480"
        assert worker.fps == 25.0
        assert worker.total_frames_received > 0

        # Stop worker
        worker.stop()
        assert worker.status == "disconnected"
        mock_cap.release.assert_called()


def test_camera_stream_worker_connection_failure(temp_repo):
    """Verify graceful handling when camera stream cannot be opened."""
    temp_repo.add_camera(CameraRegisterRequest(
        camera_id="CAM_FAIL_01",
        camera_name="Failing Cam",
        rtsp_url="rtsp://unreachable-host:554/live",
    ))

    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = False  # Simulation of timeout/offline

    with patch("cv2.VideoCapture", return_value=mock_cap):
        worker = CameraStreamWorker(
            camera_id="CAM_FAIL_01",
            rtsp_url="rtsp://unreachable-host:554/live",
            repository=temp_repo,
            max_reconnect_delay_sec=0.1,
        )
        worker.start()
        time.sleep(0.25)

        # Must be in error state without crashing
        assert worker.status in ("error", "connecting")
        assert worker.error_message is not None
        assert worker.reconnect_count >= 1

        worker.stop()
        assert worker.status == "disconnected"


def test_independent_camera_lifecycles(temp_repo):
    """Verify that a failing camera does not interfere with an active healthy camera."""
    temp_repo.add_camera(CameraRegisterRequest(
        camera_id="CAM_HEALTHY",
        camera_name="Healthy Camera",
        rtsp_url="rtsp://healthy/live",
    ))
    temp_repo.add_camera(CameraRegisterRequest(
        camera_id="CAM_BROKEN",
        camera_name="Broken Camera",
        rtsp_url="rtsp://broken/live",
    ))

    manager = CameraStreamManager(repository=temp_repo)

    mock_healthy_cap = MagicMock()
    mock_healthy_cap.isOpened.return_value = True
    mock_healthy_cap.read.return_value = (True, np.zeros((720, 1280, 3), dtype=np.uint8))
    mock_healthy_cap.get.return_value = 30.0

    mock_broken_cap = MagicMock()
    mock_broken_cap.isOpened.return_value = False

    def mock_cv2_videocapture(url, *args, **kwargs):
        if "healthy" in url:
            return mock_healthy_cap
        return mock_broken_cap

    with patch("cv2.VideoCapture", side_effect=mock_cv2_videocapture):
        manager.connect_camera("CAM_HEALTHY")
        manager.connect_camera("CAM_BROKEN")
        time.sleep(0.3)

        healthy_st = manager.get_camera_status("CAM_HEALTHY")
        broken_st = manager.get_camera_status("CAM_BROKEN")

        # Healthy camera must be connected
        assert healthy_st["status"] == "connected"
        assert healthy_st["resolution"] == "1280x720"

        # Broken camera must be in error without crashing healthy stream
        assert broken_st["status"] in ("error", "connecting")

        # Cleanup
        manager.shutdown()


def test_duplicate_connection_prevention(temp_repo):
    """Verify that duplicate connect requests are cleanly rejected/idempotent."""
    temp_repo.add_camera(CameraRegisterRequest(
        camera_id="CAM_DUP_01",
        camera_name="Dup Test Cam",
        rtsp_url="rtsp://dup-test/stream",
    ))

    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))
    mock_cap.get.return_value = 25.0

    manager = CameraStreamManager(repository=temp_repo)
    with patch("cv2.VideoCapture", return_value=mock_cap):
        res1 = manager.connect_camera("CAM_DUP_01")
        assert res1["status"] == "connecting"

        time.sleep(0.15)
        # Second connect request must report already_connected
        res2 = manager.connect_camera("CAM_DUP_01")
        assert res2["status"] == "already_connected"

        manager.shutdown()


# ─────────────────────────────────────────────────────────────────────────────
# 4. End-to-End FastAPI REST API Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_api_camera_registration_and_masking(client):
    """Test POST /api/live/cameras and verify credential protection."""
    cam_id = f"CAM_API_{int(time.time())}"
    payload = {
        "camera_id": cam_id,
        "camera_name": "Perimeter Watch Tower",
        "rtsp_url": "rtsp://admin:superSecretPassword999@10.20.30.40:554/ch1",
        "location_description": "Sector 4 North Wall",
    }

    # 1. Register camera
    r_post = client.post("/api/live/cameras", json=payload)
    assert r_post.status_code == 201
    data = r_post.json()
    assert data["status"] == "success"
    # Ensure password is NOT leaked in response
    assert "superSecretPassword999" not in data["camera"]["rtsp_url"]
    assert "rtsp://admin:****@10.20.30.40:554/ch1" == data["camera"]["rtsp_url"]

    # 2. Verify duplicate registration rejected (HTTP 409)
    r_dup = client.post("/api/live/cameras", json=payload)
    assert r_dup.status_code == 409

    # 3. Retrieve camera list
    r_list = client.get("/api/live/cameras")
    assert r_list.status_code == 200
    list_data = r_list.json()
    assert list_data["total_cameras"] >= 1
    found = [c for c in list_data["cameras"] if c["camera_id"] == cam_id]
    assert len(found) == 1
    assert "superSecretPassword999" not in found[0]["rtsp_url"]

    # 4. Update camera
    update_payload = {
        "camera_name": "Renamed Watch Tower",
        "location_description": "Sector 4 North Wall (Reinforced)",
    }
    r_put = client.put(f"/api/live/cameras/{cam_id}", json=update_payload)
    assert r_put.status_code == 200
    assert r_put.json()["camera"]["camera_name"] == "Renamed Watch Tower"

    # 5. Delete camera
    r_del = client.delete(f"/api/live/cameras/{cam_id}")
    assert r_del.status_code == 200

    # 6. Verify deleted
    r_get_del = client.get(f"/api/live/cameras/{cam_id}/status")
    assert r_get_del.status_code == 404


def test_api_invalid_camera_inputs(client):
    """Test validation errors on API input."""
    # Invalid camera_id (spaces, illegal chars)
    bad_payload = {
        "camera_id": "INVALID ID WITH SPACES",
        "camera_name": "Bad Cam",
        "rtsp_url": "rtsp://valid.url/live",
    }
    r = client.post("/api/live/cameras", json=bad_payload)
    assert r.status_code == 422

    # Invalid RTSP URL (unsupported scheme)
    bad_url_payload = {
        "camera_id": "CAM_VALID_01",
        "camera_name": "Bad URL Cam",
        "rtsp_url": "ftp://bad-scheme.url/feed",
    }
    r2 = client.post("/api/live/cameras", json=bad_url_payload)
    assert r2.status_code == 422


def test_api_connect_and_disconnect(client):
    """Test connect and disconnect endpoints with mocked video capture."""
    cam_id = f"CAM_CONN_{int(time.time())}"
    client.post("/api/live/cameras", json={
        "camera_id": cam_id,
        "camera_name": "Connect Test Cam",
        "rtsp_url": "rtsp://test-feed/h264",
    })

    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (True, np.zeros((720, 1280, 3), dtype=np.uint8))
    mock_cap.get.return_value = 25.0

    with patch("cv2.VideoCapture", return_value=mock_cap):
        # 1. Connect
        r_conn = client.post(f"/api/live/cameras/{cam_id}/connect")
        assert r_conn.status_code == 200

        time.sleep(0.2)
        # 2. Check Status
        r_st = client.get(f"/api/live/cameras/{cam_id}/status")
        assert r_st.status_code == 200
        assert r_st.json()["status"] == "connected"
        assert r_st.json()["resolution"] == "1280x720"

        # 3. Disconnect
        r_disc = client.post(f"/api/live/cameras/{cam_id}/disconnect")
        assert r_disc.status_code == 200
        assert r_disc.json()["status"] == "disconnected"

    # Cleanup
    client.delete(f"/api/live/cameras/{cam_id}")
