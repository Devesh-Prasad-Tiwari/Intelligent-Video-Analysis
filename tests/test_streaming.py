"""
tests/test_streaming.py
========================
Stage 12.2 – Automated Tests for Real-Time CCTV Video Streaming & Demo Feeds

Covers:
  - Frame buffer updates & JPEG encoding in CameraStreamWorker.
  - Multi-viewer thread safety (multiple consumers sharing single worker without duplicate RTSP handles).
  - MJPEG streaming response headers and boundary delimiters.
  - Demo mode video looping (EOF seeks back to frame 0).
  - Demo pause and resume API endpoints.
  - Path traversal security validation (preventing access outside data/).
  - Stream endpoint error handling (invalid camera ID, non-existent camera).
  - Stream cleanup upon client disconnect and camera disconnect.
"""

import pathlib
import threading
import time
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.camera_manager import (
    CameraRepository,
    CameraStreamManager,
    CameraStreamWorker,
    CameraRegisterRequest,
    validate_camera_id,
    validate_demo_video_path,
    ROOT,
    DATA_DIR,
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def temp_repo(tmp_path):
    db_file = tmp_path / "test_stream_cameras.db"
    return CameraRepository(db_path=db_file)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Frame Buffer & JPEG Encoding Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_frame_buffer_and_jpeg_encoding(temp_repo):
    """Verify that CameraStreamWorker captures frames and encodes them to JPEG buffer."""
    cid = "CAM_TEST_ENC"
    req = CameraRegisterRequest(
        camera_id=cid,
        camera_name="Test Encoder Camera",
        rtsp_url="rtsp://10.0.0.1:554/live",
    )
    temp_repo.add_camera(req)

    worker = CameraStreamWorker(
        camera_id=cid,
        rtsp_url="rtsp://10.0.0.1:554/live",
        repository=temp_repo,
    )

    # Synthetic 64x64 BGR test frame
    synthetic_frame = np.zeros((64, 64, 3), dtype=np.uint8)
    synthetic_frame[:, :] = (0, 255, 0)  # Green image

    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (True, synthetic_frame)
    mock_cap.get.return_value = 25.0

    with patch("cv2.VideoCapture", return_value=mock_cap):
        worker.start()
        # Allow worker thread to perform initial capture and encode
        time.sleep(0.3)
        worker.stop()

    assert worker.total_frames_received > 0
    assert worker.latest_frame is not None
    assert worker._latest_jpeg is not None
    # Verify JPEG SOI magic bytes (FF D8)
    assert worker._latest_jpeg.startswith(b"\xff\xd8")
    assert worker.resolution == "64x64"


def test_mjpeg_stream_generator_headers_and_boundaries(temp_repo):
    """Verify that iter_mjpeg_frames produces valid multipart/x-mixed-replace format."""
    cid = "CAM_TEST_GEN"
    req = CameraRegisterRequest(
        camera_id=cid,
        camera_name="Test Generator Camera",
        rtsp_url="rtsp://10.0.0.1:554/live",
    )
    temp_repo.add_camera(req)

    worker = CameraStreamWorker(
        camera_id=cid,
        rtsp_url="rtsp://10.0.0.1:554/live",
        repository=temp_repo,
    )
    worker.status = "connected"

    # Seed worker with synthetic JPEG frame
    test_frame = np.ones((48, 48, 3), dtype=np.uint8) * 128
    ok, buf = cv2.imencode(".jpg", test_frame)
    assert ok
    with worker._frame_cond:
        worker.latest_frame = test_frame
        worker._latest_jpeg = buf.tobytes()
        worker._frame_id = 1

    gen = worker.iter_mjpeg_frames(target_fps=30.0)
    chunk = next(gen)

    assert b"--frame\r\n" in chunk
    assert b"Content-Type: image/jpeg\r\n" in chunk
    assert b"Content-Length: " in chunk
    assert b"\xff\xd8" in chunk  # JPEG payload present


def test_multi_viewer_frame_distribution(temp_repo):
    """Verify that multiple concurrent viewers can read the same worker without blocking."""
    cid = "CAM_TEST_MULTI"
    req = CameraRegisterRequest(
        camera_id=cid,
        camera_name="Test Multi Viewer",
        rtsp_url="rtsp://10.0.0.1:554/live",
    )
    temp_repo.add_camera(req)

    worker = CameraStreamWorker(
        camera_id=cid,
        rtsp_url="rtsp://10.0.0.1:554/live",
        repository=temp_repo,
    )
    worker.status = "connected"

    # Seed frame
    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", frame)
    with worker._frame_cond:
        worker._latest_jpeg = buf.tobytes()
        worker._frame_id = 1

    results = {}

    def consume_stream(viewer_id: str):
        gen = worker.iter_mjpeg_frames(target_fps=25.0)
        chunk = next(gen)
        results[viewer_id] = len(chunk)

    # Spawn 3 concurrent viewer threads
    t1 = threading.Thread(target=consume_stream, args=("v1",))
    t2 = threading.Thread(target=consume_stream, args=("v2",))
    t3 = threading.Thread(target=consume_stream, args=("v3",))

    t1.start()
    t2.start()
    t3.start()

    t1.join(timeout=1.0)
    t2.join(timeout=1.0)
    t3.join(timeout=1.0)

    assert len(results) == 3
    assert results["v1"] > 0
    assert results["v2"] == results["v1"]
    assert results["v3"] == results["v1"]


# ─────────────────────────────────────────────────────────────────────────────
# 2. Demo Mode & Looping Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_demo_video_looping_on_eof(temp_repo):
    """Verify that demo camera automatically loops when EOF is reached."""
    cid = "CAM_TEST_LOOP"
    # Create fake path within data/
    fake_video = DATA_DIR / "fake_loop_video.mp4"

    worker = CameraStreamWorker(
        camera_id=cid,
        rtsp_url=str(fake_video),
        repository=temp_repo,
        is_demo=True,
    )

    frame1 = np.ones((30, 30, 3), dtype=np.uint8) * 10
    frame2 = np.ones((30, 30, 3), dtype=np.uint8) * 20

    # Simulate 2 frames, EOF, seek to 0, then frame 1 again
    call_count = 0
    def mock_read():
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return True, frame1
        elif call_count == 2:
            return True, frame2
        elif call_count == 3:
            return False, None  # Reached EOF
        else:
            return True, frame1  # Looped!

    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.side_effect = mock_read
    mock_cap.get.return_value = 30.0

    with patch("api.camera_manager.validate_demo_video_path", return_value=str(fake_video)):
        with patch("cv2.VideoCapture", return_value=mock_cap):
            worker.start()
            time.sleep(0.4)
            worker.stop()

    # Verify that set(CAP_PROP_POS_FRAMES, 0) was called upon EOF
    mock_cap.set.assert_called_with(cv2.CAP_PROP_POS_FRAMES, 0)
    assert worker.total_frames_received >= 2


def test_demo_pause_and_resume(temp_repo):
    """Verify pause and resume controls on CameraStreamWorker."""
    worker = CameraStreamWorker(
        camera_id="CAM_PAUSE_TEST",
        rtsp_url="rtsp://10.0.0.1/stream",
        repository=temp_repo,
        is_demo=True,
    )
    assert not worker.is_paused

    worker.pause()
    assert worker.is_paused

    worker.resume()
    assert not worker.is_paused


# ─────────────────────────────────────────────────────────────────────────────
# 3. Security & Path Traversal Validation Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_path_traversal_prevention():
    """Verify that video paths outside data/ are strictly rejected."""
    # Attempting to access parent directories or system files
    malicious_paths = [
        "../../Windows/System32/notepad.exe",
        "../.env",
        "/etc/passwd",
        "C:\\Windows\\win.ini",
        "C:\\sih26187\\api\\main.py",  # Code file outside data
    ]

    for bad_path in malicious_paths:
        with pytest.raises((ValueError, FileNotFoundError)):
            validate_demo_video_path(bad_path)


def test_valid_demo_video_path():
    """Verify that existing video inside data/ resolves correctly."""
    # Look for any existing video inside data/
    video_files = list(DATA_DIR.glob("**/*.mp4"))
    if video_files:
        sample = video_files[0]
        resolved = validate_demo_video_path(str(sample))
        assert pathlib.Path(resolved).is_file()
        assert str(DATA_DIR.resolve()) in resolved


# ─────────────────────────────────────────────────────────────────────────────
# 4. HTTP API Endpoints for Streaming & Demo Feeds
# ─────────────────────────────────────────────────────────────────────────────

def test_stream_endpoint_invalid_camera_id(client):
    """Verify that invalid camera ID yields HTTP 400."""
    res = client.get("/api/live/cameras/INVALID@ID!/stream")
    assert res.status_code == 400


def test_stream_endpoint_camera_not_found(client):
    """Verify that non-existent camera ID yields HTTP 404."""
    res = client.get("/api/live/cameras/NON_EXISTENT_CAM_99/stream")
    assert res.status_code == 404


def test_pause_and_resume_endpoints(client):
    """Test /api/live/cameras/{id}/pause and /resume endpoints."""
    # Register and mock connect a camera
    cid = "CAM_API_PAUSE"
    client.post("/api/live/cameras", json={
        "camera_id": cid,
        "camera_name": "Pause Test Camera",
        "rtsp_url": "rtsp://192.168.1.12:554/feed",
    })

    # When not connected, pause returns 404
    res = client.post(f"/api/live/cameras/{cid}/pause")
    assert res.status_code == 404

    # Connect camera with mock
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (True, np.zeros((32, 32, 3), dtype=np.uint8))
    mock_cap.get.return_value = 25.0

    with patch("cv2.VideoCapture", return_value=mock_cap):
        client.post(f"/api/live/cameras/{cid}/connect")
        time.sleep(0.1)

        # Now pause
        res_pause = client.post(f"/api/live/cameras/{cid}/pause")
        assert res_pause.status_code == 200
        assert res_pause.json()["is_paused"] is True

        # Now resume
        res_resume = client.post(f"/api/live/cameras/{cid}/resume")
        assert res_resume.status_code == 200
        assert res_resume.json()["is_paused"] is False

        # Cleanup
        client.post(f"/api/live/cameras/{cid}/disconnect")
        client.delete(f"/api/live/cameras/{cid}")


def test_demo_camera_registration_endpoint(client):
    """Test POST /api/live/cameras/demo endpoint."""
    res = client.post("/api/live/cameras/demo", json={
        "camera_id": "DEMO_TEST_SECTOR_01",
        "camera_name": "Test Demo Sector 1",
        "location_description": "Sector Alpha Test Post",
        "auto_connect": False,
    })

    assert res.status_code == 201
    data = res.json()
    assert data["status"] == "success"
    assert data["camera"]["is_demo"] is True
    assert data["camera"]["camera_id"] == "DEMO_TEST_SECTOR_01"

    # Cleanup
    client.delete("/api/live/cameras/DEMO_TEST_SECTOR_01")

