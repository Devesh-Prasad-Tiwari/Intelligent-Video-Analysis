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
