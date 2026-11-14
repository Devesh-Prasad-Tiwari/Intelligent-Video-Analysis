"""
tests/test_motion_detector.py
=============================
Unit and integration tests for real-time motion detection engine (Stage 12.3.1):
  1. Static frames produce NO_MOTION
  2. Moving synthetic object produces MOTION_DETECTED
  3. Motion percentage is calculated accurately
  4. Morphological opening removes small noise
  5. Minimum contour area excludes small regions
  6. Independent state across multiple cameras
  7. Missing (None) frames handled safely
  8. Invalid/empty frame input handled safely
  9. Camera disconnection handled gracefully
  10. Worker start/stop lifecycle and thread termination
  11. Non-blocking latest-frame access
  12. Motion mask and annotated JPEG preview generation
  13. REST API endpoints (/api/live/analytics/...)
"""

import numpy as np
import pytest
import time
from fastapi.testclient import TestClient

from api.main import app, motion_analytics_manager
from api.motion_detector import MotionDetector, CameraAnalyticsWorker, MotionAnalyticsManager
from api.camera_manager import camera_stream_manager


@pytest.fixture
def client():
    return TestClient(app)


def test_static_frames_produce_no_motion():
    """Verify identical consecutive frames produce zero motion and NO_MOTION state."""
    detector = MotionDetector(analysis_width=320, analysis_height=240, diff_threshold=25)
    static_frame = np.full((240, 320, 3), 100, dtype=np.uint8)

    # Frame 1: baseline initialization
    res1 = detector.process_frame(static_frame, frame_seq=1, camera_id="CAM_TEST")
    assert res1["motion_detected"] is False
    assert res1["motion_state"] == "NO_MOTION"
    assert res1["motion_pixel_count"] == 0

    # Frame 2: identical static frame
    res2 = detector.process_frame(static_frame, frame_seq=2, camera_id="CAM_TEST")
    assert res2["motion_detected"] is False
    assert res2["motion_state"] == "NO_MOTION"
    assert res2["motion_pixel_count"] == 0
    assert res2["motion_percentage"] == 0.0
    assert res2["motion_contour_count"] == 0
    assert res2["largest_motion_region"] is None


def test_moving_object_produces_motion():
    """Verify a moving high-contrast object between frames is detected as MOTION_DETECTED."""
    detector = MotionDetector(
        analysis_width=320,
        analysis_height=240,
        diff_threshold=25,
        min_contour_area=150.0,
        motion_percentage_threshold=0.3,
    )

    # Frame 1: black background
    f1 = np.zeros((240, 320, 3), dtype=np.uint8)
    detector.process_frame(f1, frame_seq=1, camera_id="CAM_TEST")

    # Frame 2: white rectangle (50x50 = 2500 pixels, area > 150 px)
    f2 = np.zeros((240, 320, 3), dtype=np.uint8)
    f2[60:110, 80:130] = 255  # 50x50 white square
    res2 = detector.process_frame(f2, frame_seq=2, camera_id="CAM_TEST")

    assert res2["motion_detected"] is True
    assert res2["motion_state"] == "MOTION_DETECTED"
    assert res2["motion_pixel_count"] >= 2000
    assert res2["motion_percentage"] > 2.0
    assert res2["motion_contour_count"] >= 1
    assert res2["largest_motion_region"] is not None
    x, y, w, h = res2["largest_motion_region"]
    assert 70 <= x <= 90
    assert 50 <= y <= 70
    assert 40 <= w <= 60
    assert 40 <= h <= 60


def test_motion_percentage_calculation():
    """Verify exact calculation of motion percentage (motion_pixels / total_pixels * 100)."""
    width, height = 320, 240
    total_pixels = width * height  # 76800
    detector = MotionDetector(analysis_width=width, analysis_height=height, diff_threshold=25)

    f1 = np.zeros((height, width, 3), dtype=np.uint8)
    detector.process_frame(f1, frame_seq=1)

    # Add a rectangle of known size: 40 x 80 = 3200 pixels
    f2 = np.zeros((height, width, 3), dtype=np.uint8)
    f2[50:90, 50:130] = 255
    res = detector.process_frame(f2, frame_seq=2)

    expected_pct = round((res["motion_pixel_count"] / total_pixels) * 100.0, 2)
    assert res["motion_percentage"] == expected_pct
    assert res["motion_percentage"] > 3.5


def test_morphological_noise_filtering():
    """Verify that isolated 2x2 noise pixels are eliminated by morphological opening."""
    detector = MotionDetector(
        analysis_width=320,
        analysis_height=240,
        diff_threshold=25,
        morph_kernel_size=(3, 3),
        min_contour_area=150.0,
    )

    f1 = np.zeros((240, 320, 3), dtype=np.uint8)
    detector.process_frame(f1, frame_seq=1)

    # Frame 2 with scattered isolated noise spots (2x2 px)
    f2 = np.zeros((240, 320, 3), dtype=np.uint8)
    f2[10:12, 10:12] = 255
    f2[50:52, 100:102] = 255
    f2[180:182, 250:252] = 255

    res = detector.process_frame(f2, frame_seq=2)
    # Morphological opening should eliminate isolated 2x2 spots
    assert res["motion_pixel_count"] == 0
    assert res["motion_contour_count"] == 0
    assert res["motion_detected"] is False


def test_minimum_contour_area_filtering():
    """Verify that small regions below min_contour_area do not trigger contour count."""
    detector = MotionDetector(
        analysis_width=320,
        analysis_height=240,
        diff_threshold=25,
        min_contour_area=200.0,
        motion_percentage_threshold=0.5,
    )

    f1 = np.zeros((240, 320, 3), dtype=np.uint8)
    detector.process_frame(f1, frame_seq=1)

    # Add small blob: 10x10 = 100 pixels (< 200 min_contour_area)
    f2 = np.zeros((240, 320, 3), dtype=np.uint8)
    f2[50:60, 50:60] = 255
    res = detector.process_frame(f2, frame_seq=2)

    # Area is under 200, so valid contour count is 0
    assert res["motion_contour_count"] == 0
    assert res["motion_detected"] is False


def test_independent_camera_states():
    """Verify two detectors maintain completely independent frame baselines."""
    det_a = MotionDetector(analysis_width=320, analysis_height=240)
    det_b = MotionDetector(analysis_width=320, analysis_height=240)

    f_black = np.zeros((240, 320, 3), dtype=np.uint8)
    f_white_box = np.zeros((240, 320, 3), dtype=np.uint8)
    f_white_box[50:100, 50:100] = 255

    det_a.process_frame(f_black, frame_seq=1, camera_id="CAM_A")
    det_b.process_frame(f_black, frame_seq=1, camera_id="CAM_B")

    # Camera A has motion; Camera B remains static
    res_a = det_a.process_frame(f_white_box, frame_seq=2, camera_id="CAM_A")
    res_b = det_b.process_frame(f_black, frame_seq=2, camera_id="CAM_B")

    assert res_a["motion_detected"] is True
    assert res_a["camera_id"] == "CAM_A"
    assert res_b["motion_detected"] is False
    assert res_b["camera_id"] == "CAM_B"


def test_missing_and_invalid_frames():
    """Verify None or invalid frames are handled safely without unhandled exceptions."""
    detector = MotionDetector()

    # None frame
    res_none = detector.process_frame(None, frame_seq=1, camera_id="CAM_FAIL")
    assert res_none["motion_detected"] is False
    assert res_none["status"] == "ERROR"
    assert "Invalid" in res_none["error_message"]

    # Empty array
    empty = np.array([])
    res_empty = detector.process_frame(empty, frame_seq=2, camera_id="CAM_FAIL")
    assert res_empty["motion_detected"] is False
    assert res_empty["status"] == "ERROR"


def test_preview_generation():
    """Verify generation of JPEG preview artifacts (annotated and mask)."""
    detector = MotionDetector(analysis_width=320, analysis_height=240)
    f1 = np.zeros((240, 320, 3), dtype=np.uint8)
    detector.process_frame(f1, frame_seq=1)

    f2 = np.zeros((240, 320, 3), dtype=np.uint8)
    f2[40:90, 40:90] = 255
    detector.process_frame(f2, frame_seq=2)

    # Test annotated preview
    annotated_jpg = detector.get_preview_jpeg("annotated")
    assert annotated_jpg is not None
    assert annotated_jpg.startswith(b"\xff\xd8")  # JPEG header

    # Test mask preview
    mask_jpg = detector.get_preview_jpeg("mask")
    assert mask_jpg is not None
    assert mask_jpg.startswith(b"\xff\xd8")


def test_analytics_worker_lifecycle():
    """Verify CameraAnalyticsWorker start, frame processing, and clean stop."""
    class MockWorker:
        def __init__(self):
            self.status = "connected"
            self.frame_id = 0
            self.frame = np.full((240, 320, 3), 128, dtype=np.uint8)

        def get_latest_frame(self, copy=True):
            self.frame_id += 1
            # Alternate values to simulate slight motion
            f = self.frame.copy()
            if self.frame_id % 2 == 0:
                f[30:80, 30:80] = 255
            return self.frame_id, f, time.time()

    class MockManager:
        def __init__(self):
            self.mock_worker = MockWorker()

        def get_worker(self, cid):
            return self.mock_worker

    mgr = MockManager()
    worker = CameraAnalyticsWorker(camera_id="CAM_MOCK", camera_manager=mgr, target_fps=10.0)

    worker.start()
    assert worker.is_alive() is True
    time.sleep(0.4)

    stats = worker.get_latest_stats()
    assert stats["camera_id"] == "CAM_MOCK"
    assert stats["status"] == "ACTIVE"
    assert worker.total_frames_analyzed >= 1

    worker.stop()
    assert worker.is_alive() is False


def test_api_analytics_endpoints(client):
    """Verify REST API analytics endpoints: status, start, camera analytics, preview, stop."""
    # 1. Global status
    res = client.get("/api/live/analytics/status")
    assert res.status_code == 200
    data = res.json()
    assert "is_running" in data
    assert "active_cameras" in data
    assert "average_analysis_fps" in data

    # 2. Camera analytics on known or non-existent camera
    res_bad = client.get("/api/live/cameras/NON_EXISTENT_CAM/analytics")
    assert res_bad.status_code == 404

    # 3. Preview on non-existent camera
    res_prev_bad = client.get("/api/live/cameras/NON_EXISTENT_CAM/analytics/preview")
    assert res_prev_bad.status_code == 404

    # 4. Start analytics
    res_start = client.post("/api/live/analytics/start", json={})
    assert res_start.status_code == 200
    assert "active_cameras" in res_start.json()

    # 5. Stop analytics
    res_stop = client.post("/api/live/analytics/stop")
    assert res_stop.status_code == 200
    assert res_stop.json()["status"] == "stopped"


def test_api_temporal_analytics_endpoints(client):
    """Verify Stage 12.3.2 REST API endpoints: motion-energy, history, summary, system-summary, reset."""
    # Ensure at least 1 camera exists for testing
    cams_res = client.get("/api/live/cameras")
    assert cams_res.status_code == 200
    cams = cams_res.json().get("cameras", [])

    if not cams:
        # Register a demo camera for testing
        client.post("/api/live/cameras/demo", json={
            "camera_id": "CAM_ENERGY_TEST",
            "camera_name": "Energy Test Cam",
            "location_description": "Test Sector",
            "auto_connect": False,
        })
        cid = "CAM_ENERGY_TEST"
    else:
        cid = cams[0]["camera_id"]

    # 1. GET motion-energy
    res_energy = client.get(f"/api/live/cameras/{cid}/motion-energy")
    assert res_energy.status_code == 200
    data_e = res_energy.json()
    assert data_e["camera_id"] == cid
    assert "motion_percentage" in data_e
    assert "motion_energy" in data_e
    assert "motion_intensity" in data_e
    assert "motion_contour_count" in data_e
    assert "region_density" in data_e

    # 2. GET activity-history
    res_hist = client.get(f"/api/live/cameras/{cid}/activity-history?window=30")
    assert res_hist.status_code == 200
    data_h = res_hist.json()
    assert data_h["camera_id"] == cid
    assert data_h["window_seconds"] == 30
    assert isinstance(data_h["samples"], list)

    # 3. GET activity-summary
    res_sum = client.get(f"/api/live/cameras/{cid}/activity-summary")
    assert res_sum.status_code == 200
    data_s = res_sum.json()
    assert data_s["camera_id"] == cid
    assert "moving_averages" in data_s
    assert "activity_trend" in data_s
    assert "continuous_motion_duration" in data_s
    assert "variability" in data_s

    # 4. GET system-summary
    res_sys = client.get("/api/live/analytics/system-summary")
    assert res_sys.status_code == 200
    data_sys = res_sys.json()
    assert "total_analyzed_cameras" in data_sys
    assert "average_system_motion_energy" in data_sys
    assert "active_motion_camera_count" in data_sys
    assert "total_motion_regions" in data_sys

    # 5. POST history/reset for specific camera
    res_reset_cam = client.post("/api/live/analytics/history/reset", json={"camera_id": cid})
    assert res_reset_cam.status_code == 200
    assert cid in res_reset_cam.json()["reset_cameras"]

    # 6. POST history/reset for all cameras
    res_reset_all = client.post("/api/live/analytics/history/reset", json={})
    assert res_reset_all.status_code == 200
    assert res_reset_all.json()["status"] == "reset"


def test_api_baseline_and_anomaly_endpoints(client):
    """Verify Stage 12.3.3 adaptive baseline, anomaly scoring, and event endpoints."""
    cams = client.get("/api/live/cameras").json().get("cameras", [])
    if not cams:
        reg_res = client.post("/api/live/cameras/demo", json={
            "camera_id": "CAM_ANO_TEST",
            "camera_name": "Anomaly Test Cam",
            "auto_connect": False,
        })
        cid = "CAM_ANO_TEST"
    else:
        cid = cams[0]["camera_id"]

    # 1. GET /api/live/cameras/{cid}/baseline
    res_base = client.get(f"/api/live/cameras/{cid}/baseline")
    assert res_base.status_code == 200
    b_data = res_base.json()
    assert b_data["camera_id"] == cid
    assert "learning_status" in b_data
    assert "confidence" in b_data
    assert "ema_energy" in b_data
    assert "median_energy" in b_data
    assert "mad" in b_data
    assert "normal_range_min" in b_data
    assert "normal_range_max" in b_data

    # 2. GET /api/live/cameras/{cid}/anomaly
    res_ano = client.get(f"/api/live/cameras/{cid}/anomaly")
    assert res_ano.status_code == 200
    a_data = res_ano.json()
    assert a_data["camera_id"] == cid
    assert "robust_z_score" in a_data
    assert "anomaly_level" in a_data
    assert "temporal_state" in a_data
    assert "explanation" in a_data

    # 3. GET /api/live/cameras/{cid}/anomaly/history
    res_ano_hist = client.get(f"/api/live/cameras/{cid}/anomaly/history?limit=10")
    assert res_ano_hist.status_code == 200
    h_data = res_ano_hist.json()
    assert h_data["camera_id"] == cid
    assert isinstance(h_data["history"], list)

    # 4. GET /api/live/analytics/anomalies
    res_active = client.get("/api/live/analytics/anomalies")
    assert res_active.status_code == 200
    assert "events" in res_active.json()

    # 5. GET /api/live/analytics/anomalies/summary
    res_sum = client.get("/api/live/analytics/anomalies/summary")
    assert res_sum.status_code == 200
    s_data = res_sum.json()
    assert "total_analyzed_cameras" in s_data
    assert "normal_cameras_count" in s_data
    assert "deviating_cameras_count" in s_data
    assert "active_anomaly_events_count" in s_data

    # 6. POST /api/live/cameras/{cid}/baseline/reset
    res_reset_cam = client.post(f"/api/live/cameras/{cid}/baseline/reset")
    assert res_reset_cam.status_code == 200
    assert res_reset_cam.json()["status"] == "ok"

    # 7. POST /api/live/analytics/baselines/reset
    res_reset_all = client.post("/api/live/analytics/baselines/reset", json={"simulated_only": True})
    assert res_reset_all.status_code == 200
    assert res_reset_all.json()["status"] == "ok"

    # 8. POST /api/live/analytics/anomalies/{event_id}/acknowledge (404 on bad id)
    res_ack_404 = client.post("/api/live/analytics/anomalies/fake_event_id/acknowledge")
    assert res_ack_404.status_code == 404

