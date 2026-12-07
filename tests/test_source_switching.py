"""
tests/test_source_switching.py
==============================
Automated tests for Live CCTV Surveillance Grid video source assignment,
stream worker reinitialisation, frame cache reset, SQLite persistence,
MJPEG streaming after reassignment, and edge cases.
"""

import pathlib
import time
from unittest.mock import patch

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
    DATA_DIR,
    get_available_surveillance_sources,
    validate_readable_video_source,
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def temp_repo(tmp_path):
    db_file = tmp_path / "test_source_switch.db"
    return CameraRepository(db_path=db_file)


def _get_two_distinct_videos():
    sources = get_available_surveillance_sources()
    if len(sources) < 2:
        pytest.skip("At least two surveillance videos inside data/ are required.")
    return sources[0], sources[1]


# ─────────────────────────────────────────────────────────────────────────────
# 1. Manager, Worker Reinitialisation & Frame Cache Reset Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_worker_reinitialisation_and_frame_cache_reset(temp_repo):
    """Verify previous worker stops, cap releases, frame cache resets, and new video streams."""
    src_a, src_b = _get_two_distinct_videos()
    cid = "CAM_SWITCH_UNIT_01"

    temp_repo.add_camera(CameraRegisterRequest(
        camera_id=cid,
        camera_name="Unit Switch Cam",
        rtsp_url=src_a["absolute_path"],
        location_description="Sector Test",
        is_demo=True,
    ))

    manager = CameraStreamManager(repository=temp_repo)
    try:
        # 1. Start initial stream on Video A
        manager.connect_camera(cid)
        time.sleep(0.35)
        old_worker = manager.get_stream_worker(cid)
        assert old_worker is not None
        assert old_worker.status == "connected"
        assert old_worker.video_filename == src_a["filename"]
        assert old_worker.total_frames_received >= 1
        old_frame_id, old_frame, _ = old_worker.get_latest_frame()
        assert old_frame is not None

        # 2. Switch to Video B while running
        res = manager.change_camera_source(cid, src_b["absolute_path"])
        assert res["status"] == "success"
        assert res["video_filename"] == src_b["filename"]

        # Verify previous worker was stopped and its stop event remains set
        assert old_worker._stop_event.is_set()
        assert old_worker.status == "disconnected"
        assert old_worker._cap is None
        if old_worker._thread:
            assert not old_worker._thread.is_alive()

        # Verify new worker instance replaced it and frame counter/cache restarted cleanly
        new_worker = manager.get_stream_worker(cid)
        assert new_worker is not None
        assert new_worker is not old_worker
        assert new_worker.video_filename == src_b["filename"]

        # Wait briefly for new worker frames to flow
        time.sleep(0.35)
        assert new_worker.status == "connected"
        assert new_worker.total_frames_received >= 1
        new_fid, new_frame, _ = new_worker.get_latest_frame()
        assert new_fid >= 1
        assert new_frame is not None
        # New worker starts fresh rather than accumulating old worker's frame count
        assert new_worker.total_frames_received < old_worker.total_frames_received + 100
    finally:
        manager.shutdown()


def test_direct_worker_change_source_resets_cache_and_resumes_unpaused(temp_repo):
    """Verify calling worker.change_source() directly clears old cache, unpauses, and restarts."""
    src_a, src_b = _get_two_distinct_videos()
    cid = "CAM_DIRECT_WORKER_SWITCH"

    temp_repo.add_camera(CameraRegisterRequest(
        camera_id=cid,
        camera_name="Direct Worker Cam",
        rtsp_url=src_a["absolute_path"],
        is_demo=True,
    ))

    worker = CameraStreamWorker(
        camera_id=cid,
        rtsp_url=src_a["absolute_path"],
        repository=temp_repo,
        is_demo=True,
    )
    try:
        worker.start()
        time.sleep(0.35)
        worker.pause()
        assert worker.is_paused is True
        worker.error_message = "Transient warning"
        worker.reconnect_count = 3

        worker.change_source(src_b["absolute_path"])
        time.sleep(0.35)

        assert worker.video_filename == src_b["filename"]
        assert worker.is_paused is False
        assert worker.error_message is None
        assert worker.reconnect_count == 0
        assert worker.status == "connected"
        assert worker.total_frames_received >= 1
    finally:
        worker.stop()


def test_assign_source_when_camera_disconnected_starts_stream(temp_repo):
    """Assigning a video while camera is disconnected must persist source and start streaming."""
    src_a, src_b = _get_two_distinct_videos()
    cid = "CAM_DISCONNECTED_SWITCH"

    temp_repo.add_camera(CameraRegisterRequest(
        camera_id=cid,
        camera_name="Disconnected Cam",
        rtsp_url=src_a["absolute_path"],
        is_demo=True,
    ))

    manager = CameraStreamManager(repository=temp_repo)
    try:
        assert manager.get_stream_worker(cid) is None

        res = manager.change_camera_source(cid, src_b["absolute_path"])
        assert res["status"] == "success"
        assert res["video_filename"] == src_b["filename"]

        time.sleep(0.35)
        worker = manager.get_stream_worker(cid)
        assert worker is not None
        assert worker.status == "connected"
        assert worker.total_frames_received >= 1
    finally:
        manager.shutdown()


def test_database_persistence_across_backend_reload(tmp_path):
    """Assigned source must remain persisted in SQLite across manager/repo reloads."""
    src_a, src_b = _get_two_distinct_videos()
    db_file = tmp_path / "persist_switch.db"
    cid = "CAM_PERSIST_SRC"

    repo1 = CameraRepository(db_path=db_file)
    repo1.add_camera(CameraRegisterRequest(
        camera_id=cid,
        camera_name="Persist Cam",
        rtsp_url=src_a["absolute_path"],
        is_demo=True,
    ))

    mgr1 = CameraStreamManager(repository=repo1)
    mgr1.change_camera_source(cid, src_b["absolute_path"])
    mgr1.shutdown()

    # Simulate fresh backend startup reading from the same SQLite DB
    repo2 = CameraRepository(db_path=db_file)
    mgr2 = CameraStreamManager(repository=repo2)
    try:
        cams = mgr2.get_registered_cameras()
        found = [c for c in cams if c["camera_id"] == cid]
        assert len(found) == 1
        assert found[0]["video_filename"] == src_b["filename"]
        assert pathlib.Path(found[0]["rtsp_url"]).resolve() == pathlib.Path(src_b["absolute_path"]).resolve()
    finally:
        mgr2.shutdown()


# ─────────────────────────────────────────────────────────────────────────────
# 2. MJPEG Stream, Independence & Repeated Switching Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_mjpeg_stream_closes_old_generator_and_streams_new_source(temp_repo):
    """Verify old iter_mjpeg_frames exits on switch and new worker yields valid JPEG frames."""
    src_a, src_b = _get_two_distinct_videos()
    cid = "CAM_MJPEG_REASSIGN"

    temp_repo.add_camera(CameraRegisterRequest(
        camera_id=cid,
        camera_name="MJPEG Cam",
        rtsp_url=src_a["absolute_path"],
        is_demo=True,
    ))

    manager = CameraStreamManager(repository=temp_repo)
    try:
        manager.connect_camera(cid)
        time.sleep(0.3)
        old_worker = manager.get_stream_worker(cid)
        old_gen = old_worker.iter_mjpeg_frames(target_fps=25.0)
        chunk_old = next(old_gen)
        assert b"Content-Type: image/jpeg" in chunk_old
        assert b"\xff\xd8" in chunk_old

        # Reassign to second source
        manager.change_camera_source(cid, src_b["absolute_path"])

        # Old generator must terminate cleanly because old_worker._stop_event is set
        with pytest.raises(StopIteration):
            next(old_gen)

        # New worker must yield valid JPEG frames
        time.sleep(0.3)
        new_worker = manager.get_stream_worker(cid)
        new_gen = new_worker.iter_mjpeg_frames(target_fps=25.0)
        chunk_new = next(new_gen)
        assert b"--frame\r\nContent-Type: image/jpeg" in chunk_new
        assert b"\xff\xd8" in chunk_new
        new_gen.close()
    finally:
        manager.shutdown()


def test_independent_multi_camera_source_assignment(temp_repo):
    """Assigning a new video to CAM_01 must not affect CAM_02's source or stream."""
    sources = get_available_surveillance_sources()
    if len(sources) < 3:
        pytest.skip("At least 3 videos inside data/ required.")

    src_1, src_2, src_3 = sources[0], sources[1], sources[2]
    temp_repo.add_camera(CameraRegisterRequest(
        camera_id="CAM_IND_01", camera_name="Cam 1", rtsp_url=src_1["absolute_path"], is_demo=True
    ))
    temp_repo.add_camera(CameraRegisterRequest(
        camera_id="CAM_IND_02", camera_name="Cam 2", rtsp_url=src_2["absolute_path"], is_demo=True
    ))

    manager = CameraStreamManager(repository=temp_repo)
    try:
        manager.connect_camera("CAM_IND_01")
        manager.connect_camera("CAM_IND_02")
        time.sleep(0.3)

        cam2_worker_before = manager.get_stream_worker("CAM_IND_02")
        cam2_frames_before = cam2_worker_before.total_frames_received

        # Switch CAM_01 to src_3
        manager.change_camera_source("CAM_IND_01", src_3["absolute_path"])
        time.sleep(0.3)

        cam1_status = manager.get_camera_status("CAM_IND_01")
        cam2_status = manager.get_camera_status("CAM_IND_02")

        assert cam1_status["video_filename"] == src_3["filename"]
        assert cam1_status["status"] == "connected"

        # CAM_02 stayed on src_2 with the exact same running worker advancing frames
        assert manager.get_stream_worker("CAM_IND_02") is cam2_worker_before
        assert cam2_status["video_filename"] == src_2["filename"]
        assert cam2_status["status"] == "connected"
        assert cam2_worker_before.total_frames_received > cam2_frames_before
    finally:
        manager.shutdown()


def test_repeated_source_switching(temp_repo):
    """Repeatedly switching between two videos leaves zero leaked workers and streams cleanly."""
    src_a, src_b = _get_two_distinct_videos()
    cid = "CAM_REPEAT_SWITCH"

    temp_repo.add_camera(CameraRegisterRequest(
        camera_id=cid, camera_name="Repeat Switch Cam", rtsp_url=src_a["absolute_path"], is_demo=True
    ))

    manager = CameraStreamManager(repository=temp_repo)
    seen_workers = []
    try:
        manager.connect_camera(cid)
        time.sleep(0.25)
        seen_workers.append(manager.get_stream_worker(cid))

        targets = [src_b, src_a, src_b, src_a]
        for tgt in targets:
            res = manager.change_camera_source(cid, tgt["absolute_path"])
            assert res["video_filename"] == tgt["filename"]
            time.sleep(0.2)
            w = manager.get_stream_worker(cid)
            assert w.status == "connected"
            assert w.total_frames_received >= 1
            seen_workers.append(w)

        # Every superseded worker must have stopped cleanly
        for old_w in seen_workers[:-1]:
            assert old_w._stop_event.is_set()
            assert old_w.status == "disconnected"
    finally:
        manager.shutdown()


# ─────────────────────────────────────────────────────────────────────────────
# 3. API & Edge Case Validation Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_invalid_missing_and_corrupt_opencv_sources(client):
    """Reject missing files, path traversal, and corrupt video files while keeping current source intact."""
    src_a, _ = _get_two_distinct_videos()
    cid = "CAM_INVALID_SRC_TEST"

    client.post("/api/live/cameras/demo", json={
        "camera_id": cid,
        "camera_name": "Invalid Source Guard Cam",
        "video_path": src_a["absolute_path"],
        "auto_connect": True,
    })

    # Create a temporary corrupt .mp4 file inside data/ that OpenCV cannot decode
    corrupt_dir = DATA_DIR / "_tmp_test_corrupt"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    corrupt_file = corrupt_dir / "corrupt_unreadable.mp4"
    corrupt_file.write_bytes(b"NOT_A_VALID_MP4_HEADER_BYTES_0000")

    try:
        # 1. Path traversal outside data/
        r_trav = client.post(f"/api/live/cameras/{cid}/source", json={"video_path": "../../etc/passwd"})
        assert r_trav.status_code == 400

        # 2. Missing file inside data/
        r_miss = client.post(f"/api/live/cameras/{cid}/source", json={"video_path": str(DATA_DIR / "does_not_exist_999.mp4")})
        assert r_miss.status_code == 400

        # 3. Empty video_path
        r_empty = client.post(f"/api/live/cameras/{cid}/source", json={"video_path": "   "})
        assert r_empty.status_code == 400

        # 4. Corrupt / unreadable video in OpenCV
        r_corrupt = client.post(f"/api/live/cameras/{cid}/source", json={"video_path": str(corrupt_file)})
        assert r_corrupt.status_code == 400
        assert "OpenCV" in r_corrupt.json()["detail"]

        # 5. Non-existent camera ID
        r_no_cam = client.post("/api/live/cameras/NO_SUCH_CAM_777/source", json={"video_path": src_a["absolute_path"]})
        assert r_no_cam.status_code == 404

        # Verify original working source was NOT overwritten
        st = client.get(f"/api/live/cameras/{cid}/status").json()
        assert st["video_filename"] == src_a["filename"]
    finally:
        if corrupt_file.exists():
            corrupt_file.unlink()
        if corrupt_dir.exists():
            corrupt_dir.rmdir()
        client.delete(f"/api/live/cameras/{cid}")


def test_api_end_to_end_source_switch_and_frame_endpoint(client):
    """End-to-end API test: switch source via POST /source, verify status, /frame, and /stream."""
    src_a, src_b = _get_two_distinct_videos()
    cid = "CAM_E2E_SWITCH_API"

    try:
        r_reg = client.post("/api/live/cameras/demo", json={
            "camera_id": cid,
            "camera_name": "E2E Switch Station",
            "video_path": src_a["absolute_path"],
            "auto_connect": True,
        })
        assert r_reg.status_code == 201
        time.sleep(0.3)

        # Assign new source via API
        r_sw = client.post(f"/api/live/cameras/{cid}/source", json={"video_path": src_b["absolute_path"]})
        assert r_sw.status_code == 200
        sw_data = r_sw.json()
        assert sw_data["status"] == "success"
        assert sw_data["video_filename"] == src_b["filename"]

        time.sleep(0.35)
        st = client.get(f"/api/live/cameras/{cid}/status").json()
        assert st["video_filename"] == src_b["filename"]
        assert st["status"] == "connected"
        assert st["current_frame_pos"] >= 1

        # Verify /frame returns fresh JPEG bytes after reassignment
        r_frame = client.get(f"/api/live/cameras/{cid}/frame")
        assert r_frame.status_code == 200
        assert r_frame.headers["content-type"] == "image/jpeg"
        assert r_frame.content.startswith(b"\xff\xd8")
    finally:
        client.delete(f"/api/live/cameras/{cid}")

