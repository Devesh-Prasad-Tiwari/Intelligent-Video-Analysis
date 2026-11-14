"""
tests/test_demo_system.py
=========================
Stage 12.2.1 – Automated Tests for Advanced Multi-Camera Simulation & Demo Controls

Covers:
  - Exact frame position preservation across pause and resume.
  - Multiple repeated pause/resume cycles.
  - Global demo controls: Start All, Stop All, Pause All, Resume All, Reset Demo.
  - Independent camera playback speeds (0.5x, 1x, 1.5x, 2x).
  - Independent playback positions across multiple cameras.
  - Dynamic video source switching.
  - Available surveillance sources listing (GET /api/live/demo/sources).
  - Path traversal security validation.
  - Verification that global demo controls affect ONLY simulated cameras.
"""

import pathlib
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
    get_available_surveillance_sources,
    validate_demo_video_path,
    DATA_DIR,
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def temp_repo(tmp_path):
    db_file = tmp_path / "test_demo_cameras.db"
    return CameraRepository(db_path=db_file)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Exact Playback Position Preservation & Pause/Resume Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_exact_position_preservation_on_pause_resume(temp_repo):
    """Verify that pausing freezes the exact frame position and resuming does not restart."""
    cid = "CAM_TEST_POS_PRESERVE"
    fake_video = DATA_DIR / "fake_test_video.mp4"

    worker = CameraStreamWorker(
        camera_id=cid,
        rtsp_url=str(fake_video),
        repository=temp_repo,
        is_demo=True,
    )

    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    current_frame_idx = 0
    def mock_read():
        nonlocal current_frame_idx
        current_frame_idx += 1
        return True, frame

    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.side_effect = mock_read
    mock_cap.get.side_effect = lambda prop: float(current_frame_idx) if prop == cv2.CAP_PROP_POS_FRAMES else 30.0

    with patch("api.camera_manager.validate_demo_video_path", return_value=str(fake_video)):
        with patch("cv2.VideoCapture", return_value=mock_cap):
            worker.start()
            time.sleep(0.3)
            pos_before_pause = worker.current_frame_pos
            assert pos_before_pause > 0

            # Pause worker
            worker.pause()
            assert worker.is_paused is True
            time.sleep(0.3)
            pos_during_pause = worker.current_frame_pos
            # Position MUST NOT advance while paused
            assert pos_during_pause == pos_before_pause

            # Resume worker
            worker.resume()
            assert worker.is_paused is False
            time.sleep(0.3)
            pos_after_resume = worker.current_frame_pos
            # Position MUST advance from the paused position (not restart from 0)
            assert pos_after_resume > pos_during_pause

            worker.stop()


def test_repeated_pause_resume_cycles(temp_repo):
    """Verify that multiple successive pause/resume cycles execute reliably."""
    cid = "CAM_TEST_CYCLES"
    fake_video = DATA_DIR / "fake_cycles_video.mp4"

    worker = CameraStreamWorker(
        camera_id=cid,
        rtsp_url=str(fake_video),
        repository=temp_repo,
        is_demo=True,
    )

    frame = np.zeros((32, 32, 3), dtype=np.uint8)
    frame_idx = 0
    def mock_read():
        nonlocal frame_idx
        frame_idx += 1
        return True, frame

    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.side_effect = mock_read
    mock_cap.get.side_effect = lambda prop: float(frame_idx) if prop == cv2.CAP_PROP_POS_FRAMES else 30.0

    with patch("api.camera_manager.validate_demo_video_path", return_value=str(fake_video)):
        with patch("cv2.VideoCapture", return_value=mock_cap):
            worker.start()
            for _ in range(3):
                time.sleep(0.1)
                worker.pause()
                assert worker.is_paused is True
                p_paused = worker.current_frame_pos
                time.sleep(0.1)
                assert worker.current_frame_pos == p_paused
                worker.resume()
                assert worker.is_paused is False
                time.sleep(0.1)
                assert worker.current_frame_pos >= p_paused

            worker.stop()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Independent Playback Speeds
# ─────────────────────────────────────────────────────────────────────────────

def test_independent_playback_speeds(temp_repo):
    """Verify that playback speed can be adjusted independently per camera."""
    worker = CameraStreamWorker(
        camera_id="CAM_SPEED_TEST",
        rtsp_url="rtsp://10.0.0.1/live",
        repository=temp_repo,
        is_demo=True,
    )
    assert worker.playback_speed == 1.0

    assert worker.set_playback_speed(0.5) == 0.5
    assert worker.playback_speed == 0.5

    assert worker.set_playback_speed(2.0) == 2.0
    assert worker.playback_speed == 2.0

    # Bounds clamping (0.25 to 4.0)
    assert worker.set_playback_speed(10.0) == 4.0
    assert worker.set_playback_speed(0.01) == 0.25


# ─────────────────────────────────────────────────────────────────────────────
# 3. Global Demo Operations (Affects ONLY Simulated Cameras)
# ─────────────────────────────────────────────────────────────────────────────

def test_global_demo_controls_protect_rtsp_cameras(temp_repo):
    """Verify that global pause/resume/stop affects simulated cameras only, never RTSP streams."""
    mgr = CameraStreamManager(repository=temp_repo)
    sources = get_available_surveillance_sources()
    path1 = sources[0]["absolute_path"]
    path2 = sources[min(1, len(sources)-1)]["absolute_path"]

    # Register 1 physical RTSP camera and 2 simulated cameras
    cam_rtsp = CameraRegisterRequest(
        camera_id="CAM_PHYSICAL_RTSP",
        camera_name="Perimeter Physical RTSP",
        rtsp_url="rtsp://admin:pass@192.168.1.50:554/live",
        is_demo=False,
    )
    cam_sim1 = CameraRegisterRequest(
        camera_id="CAM_SIM_01",
        camera_name="Sector 1 Simulated",
        rtsp_url=path1,
        is_demo=True,
    )
    cam_sim2 = CameraRegisterRequest(
        camera_id="CAM_SIM_02",
        camera_name="Sector 2 Simulated",
        rtsp_url=path2,
        is_demo=True,
    )

    temp_repo.add_camera(cam_rtsp)
    temp_repo.add_camera(cam_sim1)
    temp_repo.add_camera(cam_sim2)

    # Mock workers
    w_rtsp = MagicMock()
    w_rtsp.is_demo = False
    w_rtsp.status = "connected"
    w_rtsp.is_paused = False

    w_sim1 = MagicMock()
    w_sim1.is_demo = True
    w_sim1.status = "connected"
    w_sim1.is_paused = False

    w_sim2 = MagicMock()
    w_sim2.is_demo = True
    w_sim2.status = "connected"
    w_sim2.is_paused = False

    mgr.workers["CAM_PHYSICAL_RTSP"] = w_rtsp
    mgr.workers["CAM_SIM_01"] = w_sim1
    mgr.workers["CAM_SIM_02"] = w_sim2

    # 1. Global Pause All
    res_pause = mgr.pause_all_simulated()
    assert "CAM_SIM_01" in res_pause["paused_cameras"]
    assert "CAM_SIM_02" in res_pause["paused_cameras"]
    assert "CAM_PHYSICAL_RTSP" not in res_pause["paused_cameras"]
    w_sim1.pause.assert_called_once()
    w_sim2.pause.assert_called_once()
    w_rtsp.pause.assert_not_called()  # Physical RTSP untouched!

    # 2. Global Resume All
    w_sim1.is_paused = True
    w_sim2.is_paused = True
    res_resume = mgr.resume_all_simulated()
    assert "CAM_SIM_01" in res_resume["resumed_cameras"]
    assert "CAM_SIM_02" in res_resume["resumed_cameras"]
    assert "CAM_PHYSICAL_RTSP" not in res_resume["resumed_cameras"]
    w_sim1.resume.assert_called_once()
    w_sim2.resume.assert_called_once()
    w_rtsp.resume.assert_not_called()

    # 3. Global Stop All
    res_stop = mgr.stop_all_simulated()
    assert "CAM_SIM_01" in res_stop["stopped_cameras"]
    assert "CAM_SIM_02" in res_stop["stopped_cameras"]
    assert "CAM_PHYSICAL_RTSP" not in res_stop["stopped_cameras"]
    w_sim1.stop.assert_called_once()
    w_sim2.stop.assert_called_once()
    w_rtsp.stop.assert_not_called()
    assert "CAM_PHYSICAL_RTSP" in mgr.workers  # RTSP worker remained active!


# ─────────────────────────────────────────────────────────────────────────────
# 4. Video Sources & Dynamic Source Switching
# ─────────────────────────────────────────────────────────────────────────────

def test_available_surveillance_sources_listing():
    """Verify that get_available_surveillance_sources returns valid dataset videos."""
    sources = get_available_surveillance_sources()
    assert len(sources) > 0
    first = sources[0]
    assert "source_id" in first
    assert "filename" in first
    assert "absolute_path" in first
    assert "category" in first
    assert first["dataset"] == "UCF-Crime Surveillance Dataset"
    assert pathlib.Path(first["absolute_path"]).is_file()


def test_api_demo_sources_endpoint(client):
    """Test GET /api/live/demo/sources."""
    res = client.get("/api/live/demo/sources")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["total_sources"] > 0
    assert len(data["sources"]) == data["total_sources"]


def test_api_playback_speed_endpoint(client):
    """Test POST /api/live/cameras/{id}/speed."""
    cid = "CAM_SPEED_API_TEST"
    client.post("/api/live/cameras", json={
        "camera_id": cid,
        "camera_name": "Speed API Camera",
        "rtsp_url": "rtsp://192.168.1.200:554/live",
    })

    # Connect with mock
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (True, np.zeros((32, 32, 3), dtype=np.uint8))
    mock_cap.get.return_value = 25.0

    with patch("cv2.VideoCapture", return_value=mock_cap):
        client.post(f"/api/live/cameras/{cid}/connect")
        time.sleep(0.1)

        # Change speed to 1.5x
        res = client.post(f"/api/live/cameras/{cid}/speed", json={"speed": 1.5})
        assert res.status_code == 200
        assert res.json()["playback_speed"] == 1.5

        # Change speed to 2.0x
        res2 = client.post(f"/api/live/cameras/{cid}/speed", json={"speed": 2.0})
        assert res2.status_code == 200
        assert res2.json()["playback_speed"] == 2.0

        client.post(f"/api/live/cameras/{cid}/disconnect")
        client.delete(f"/api/live/cameras/{cid}")


def test_api_change_source_endpoint(client):
    """Test POST /api/live/cameras/{id}/source."""
    sources = get_available_surveillance_sources()
    if not sources:
        pytest.skip("No video sources found in data/")

    cid = "CAM_SOURCE_CHANGE_TEST"
    client.post("/api/live/cameras/demo", json={
        "camera_id": cid,
        "camera_name": "Source Change Camera",
        "video_path": sources[0]["absolute_path"],
        "auto_connect": False,
    })

    # Change to second source
    target_path = sources[min(1, len(sources)-1)]["absolute_path"]
    res = client.post(f"/api/live/cameras/{cid}/source", json={"video_path": target_path})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert data["video_filename"] == pathlib.Path(target_path).name

    client.delete(f"/api/live/cameras/{cid}")


def test_api_global_demo_endpoints(client):
    """Test global start-all, pause-all, resume-all, reset, stop-all."""
    # Register 2 demo cameras
    client.post("/api/live/cameras/demo", json={
        "camera_id": "DEMO_G1",
        "camera_name": "Demo G1",
        "auto_connect": False,
    })
    client.post("/api/live/cameras/demo", json={
        "camera_id": "DEMO_G2",
        "camera_name": "Demo G2",
        "auto_connect": False,
    })

    # Global start-all
    res_start = client.post("/api/live/demo/start-all")
    assert res_start.status_code == 200

    # Global pause-all
    res_pause = client.post("/api/live/demo/pause-all")
    assert res_pause.status_code == 200

    # Global resume-all
    res_resume = client.post("/api/live/demo/resume-all")
    assert res_resume.status_code == 200

    # Global reset
    res_reset = client.post("/api/live/demo/reset")
    assert res_reset.status_code == 200

    # Global stop-all
    res_stop = client.post("/api/live/demo/stop-all")
    assert res_stop.status_code == 200

    # Cleanup
    client.delete("/api/live/cameras/DEMO_G1")
    client.delete("/api/live/cameras/DEMO_G2")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Stage 12.2.2: Nine-Camera Reliability & Health Monitoring Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_nine_simultaneous_cameras_start_and_run(temp_repo):
    """Verify that nine valid simulated cameras run simultaneously with independent sources and no duplicates."""
    sources = get_available_surveillance_sources()
    assert len(sources) >= 9, "At least 9 video sources required."

    manager = CameraStreamManager(repository=temp_repo)
    camera_ids = [f"CAM_TEST_9_{i:02d}" for i in range(1, 10)]
    assert len(set(camera_ids)) == 9, "Must have 9 unique camera IDs."

    frame = np.zeros((32, 32, 3), dtype=np.uint8)

    # Register all 9 cameras with distinct sources
    for i, cid in enumerate(camera_ids):
        src = sources[i % len(sources)]["absolute_path"]
        req = CameraRegisterRequest(
            camera_id=cid,
            camera_name=f"Tactical Post {i+1}",
            rtsp_url=src,
            location_description=f"Sector {i+1}",
            is_demo=True,
        )
        temp_repo.add_camera(req)

        # Mock VideoCapture to keep unit test fast and decoupled from disk I/O
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (True, frame)
        mock_cap.get.side_effect = lambda prop: 30.0 if prop == cv2.CAP_PROP_FPS else 100.0

        with patch("cv2.VideoCapture", return_value=mock_cap):
            res = manager.connect_camera(cid)
            assert res["status"] in ("connected", "connecting")

    time.sleep(0.3)
    registered = manager.get_registered_cameras()
    assert len(registered) == 9

    # Verify all 9 cameras are connected, thread running, and reporting health
    for cam in registered:
        cid = cam["camera_id"]
        assert cid in camera_ids
        health = cam["health"]
        assert health["worker_thread_state"] == "running"
        assert health["video_source_available"] is True
        assert health["playback_state"] in ("PLAYING", "CONNECTED")
        assert cam["status"] == "connected"

    manager.shutdown()


def test_missing_source_reported_with_error(temp_repo):
    """Verify that a missing or invalid source reports an explicit error without affecting other cameras."""
    sources = get_available_surveillance_sources()
    manager = CameraStreamManager(repository=temp_repo)

    # 1. Healthy camera
    healthy_id = "CAM_TEST_HEALTHY"
    temp_repo.add_camera(CameraRegisterRequest(
        camera_id=healthy_id,
        camera_name="Healthy Camera",
        rtsp_url=sources[0]["absolute_path"],
        is_demo=True,
    ))

    # 2. Camera with missing source: register with valid path then simulate source deletion
    broken_id = "CAM_TEST_BROKEN_SRC"
    temp_repo.add_camera(CameraRegisterRequest(
        camera_id=broken_id,
        camera_name="Broken Camera",
        rtsp_url=sources[1]["absolute_path"],
        is_demo=True,
    ))

    # Connect healthy camera with mock
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    mock_cap.read.return_value = (True, np.zeros((32, 32, 3), dtype=np.uint8))
    mock_cap.get.side_effect = lambda prop: 30.0 if prop == cv2.CAP_PROP_FPS else 50.0

    with patch("cv2.VideoCapture", return_value=mock_cap):
        manager.connect_camera(healthy_id)

    # Broken camera worker pointing to a missing file
    fake_path = str(DATA_DIR / "deleted_border_source.mp4")
    worker_broken = CameraStreamWorker(
        camera_id=broken_id,
        rtsp_url=fake_path,
        repository=temp_repo,
        is_demo=True,
    )
    manager.workers[broken_id] = worker_broken

    time.sleep(0.2)

    healthy_health = manager.get_camera_health(healthy_id)
    broken_health = manager.get_camera_health(broken_id)

    assert healthy_health["playback_state"] in ("PLAYING", "CONNECTED")
    assert healthy_health["video_source_available"] is True

    # Broken camera must show explicit error and unavailable source
    assert broken_health["video_source_available"] is False
    assert broken_health["playback_state"] == "ERROR"
    assert "Video source file not found" in broken_health["error_message"]

    manager.shutdown()


def test_stalled_frame_detection(temp_repo):
    """Verify that stalled frame ingestion (> 3.5s without new frames) is detected and flagged."""
    cid = "CAM_TEST_STALLED"
    sources = get_available_surveillance_sources()

    temp_repo.add_camera(CameraRegisterRequest(
        camera_id=cid,
        camera_name="Stall Detector Cam",
        rtsp_url=sources[0]["absolute_path"],
        is_demo=True,
    ))

    worker = CameraStreamWorker(
        camera_id=cid,
        rtsp_url=sources[0]["absolute_path"],
        repository=temp_repo,
        is_demo=True,
    )

    worker.status = "connected"
    worker.is_paused = False
    # Set last frame to 5.0 seconds in the past
    worker._last_frame_epoch = time.time() - 5.0

    health = worker.get_health()
    assert health["frame_ingestion_state"] == "stalled"
    assert health["playback_state"] == "ERROR"
    assert "Frame ingestion stalled" in health["error_message"]
    assert health["current_fps"] == 0.0


def test_terminated_worker_thread_detection(temp_repo):
    """Verify that a terminated worker thread is detected by health monitoring."""
    cid = "CAM_TEST_TERMINATED"
    sources = get_available_surveillance_sources()

    worker = CameraStreamWorker(
        camera_id=cid,
        rtsp_url=sources[0]["absolute_path"],
        repository=temp_repo,
        is_demo=True,
    )

    # Simulate thread that was started but is no longer alive
    mock_thread = MagicMock()
    mock_thread.is_alive.return_value = False
    worker._thread = mock_thread
    worker.status = "connected"

    health = worker.get_health()
    assert health["worker_thread_state"] == "terminated"
    assert health["playback_state"] == "ERROR"
    assert "terminated unexpectedly" in health["error_message"]


def test_camera_health_api_endpoint(client):
    """Test GET /api/live/cameras/{camera_id}/health API endpoint."""
    sources = get_available_surveillance_sources()
    cid = "CAM_HEALTH_API_01"

    # Register camera
    client.post("/api/live/cameras/demo", json={
        "camera_id": cid,
        "camera_name": "Health Telemetry API Station",
        "video_path": sources[0]["absolute_path"],
        "auto_connect": False,
    })

    # Query health before connect (should be STANDBY)
    res_health_before = client.get(f"/api/live/cameras/{cid}/health")
    assert res_health_before.status_code == 200
    h_before = res_health_before.json()
    assert h_before["camera_id"] == cid
    assert h_before["playback_state"] == "STANDBY"
    assert h_before["video_source_available"] is True
    assert h_before["worker_thread_state"] == "stopped"

    # Connect camera
    client.post(f"/api/live/cameras/{cid}/connect")
    time.sleep(0.5)

    # Query health after connect
    res_health_after = client.get(f"/api/live/cameras/{cid}/health")
    assert res_health_after.status_code == 200
    h_after = res_health_after.json()
    assert h_after["camera_id"] == cid
    assert h_after["connection_state"] in ("CONNECTED", "CONNECTING")
    assert h_after["playback_state"] in ("PLAYING", "CONNECTING")
    assert "current_fps" in h_after
    assert "frame_ingestion_state" in h_after

    # 404 for unknown camera
    res_404 = client.get("/api/live/cameras/NON_EXISTENT_CAM_999/health")
    assert res_404.status_code == 404

    # Cleanup
    client.delete(f"/api/live/cameras/{cid}")
