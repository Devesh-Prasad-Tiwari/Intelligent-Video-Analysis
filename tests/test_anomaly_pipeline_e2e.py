"""
tests/test_anomaly_pipeline_e2e.py
==================================
Controlled validation and end-to-end regression tests for the live
statistical motion anomaly detection pipeline:
  CameraStreamWorker -> MotionDetector -> MotionBaselineManager ->
  MotionAnomalyDetector -> AnomalyEventManager (SQLite) -> API -> UI payload.

Note: Tests validate quantitative motion energy and statistical Z-score
deviations against learned baselines — NOT semantic activity classification.
"""

import pathlib
import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app, motion_analytics_manager
from api.camera_manager import CameraRepository, CameraStreamManager, CameraRegisterRequest
from api.motion_detector import MotionAnalyticsManager
from api.anomaly_events import AnomalyEventManager


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _make_synthetic_video(path: pathlib.Path, frames: list[np.ndarray], fps: float = 10.0) -> None:
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h))
    assert writer.isOpened()
    for f in frames:
        writer.write(f)
    writer.release()


def test_controlled_synthetic_motion_burst_vs_normal_baseline(tmp_path):
    """
    Controlled validation using deterministic synthetic video frames:
      - Normal low-variance phase (15s -> 75 samples at 5 FPS) builds READY baseline.
      - High-motion burst (>= 4 consecutive frames) triggers SUSTAINED_DEVIATION & SQLite event.
      - Pure normal/calm phase generates zero anomaly events.
    """
    db_file = tmp_path / "controlled_anom.db"
    repo = CameraRepository(db_path=db_file)
    cm = CameraStreamManager(repository=repo)
    mam = MotionAnalyticsManager(cm, default_analysis_fps=5.0)
    mam.event_manager = AnomalyEventManager(db_path=str(db_file))

    from api.motion_detector import MotionDetector
    from api.motion_baseline import MotionBaselineManager
    from api.motion_anomaly import MotionAnomalyManager

    det = MotionDetector()
    bm = MotionBaselineManager(min_ready_samples=60)
    am = MotionAnomalyManager(min_sustained_samples=3, min_recovery_samples=3)
    em = AnomalyEventManager(db_path=str(db_file))

    rng = np.random.default_rng(42)

    # 1. Normal steady low-motion footage (80 frames) -> ZERO anomaly events
    normal_events = 0
    for idx in range(80):
        frame = np.full((240, 320, 3), 40, dtype=np.uint8)
        # Subtle moving square (small ~3% energy jitter)
        x = 20 + (idx % 4) * 3
        cv2.rectangle(frame, (x, 100), (x + 16, 116), (90, 90, 90), -1)
        stats = det.process_frame(frame, frame_seq=idx, camera_id="CAM_SYNTH_NORM", analysis_fps=5.0)
        bd = bm.update_baseline("CAM_SYNTH_NORM", stats["motion_energy"], epoch=idx * 0.2)
        ad = am.evaluate_anomaly("CAM_SYNTH_NORM", stats["motion_energy"], bd, epoch=idx * 0.2)
        ev = em.process_assessment("CAM_SYNTH_NORM", "Synth Norm", ad)
        if ev:
            normal_events += 1

    assert normal_events == 0
    assert bm.get_baseline("CAM_SYNTH_NORM")["learning_status"] == "READY"
    base_med_before = bm.get_baseline("CAM_SYNTH_NORM")["median_energy"]
    base_mad_before = bm.get_baseline("CAM_SYNTH_NORM")["mad"]

    # 2. Inject sustained substantial motion interval (6 consecutive high-energy frames)
    created_event = None
    for step_i in range(6):
        idx = 80 + step_i
        frame = np.full((240, 320, 3), 40, dtype=np.uint8)
        # Large bright high-contrast moving region alternating quadrants
        x1 = 20 if step_i % 2 == 0 else 150
        cv2.rectangle(frame, (x1, 20), (x1 + 140, 210), (245, 245, 245), -1)
        noise_patch = rng.integers(0, 255, (60, 60, 3), dtype=np.uint8)
        frame[160:220, 240:300] = noise_patch

        stats = det.process_frame(frame, frame_seq=idx, camera_id="CAM_SYNTH_NORM", analysis_fps=5.0)
        assert stats["motion_detected"] is True
        assert stats["motion_energy"] > 30.0

        pre_bl = bm.get_baseline("CAM_SYNTH_NORM")
        pre_mad = max(float(pre_bl["mad"]), 0.001)
        pre_z = 0.6745 * (stats["motion_energy"] - pre_bl["median_energy"]) / pre_mad
        bd = bm.update_baseline("CAM_SYNTH_NORM", stats["motion_energy"], is_outlier=(pre_z >= 2.5), epoch=idx * 0.2)
        ad = am.evaluate_anomaly("CAM_SYNTH_NORM", stats["motion_energy"], bd, epoch=idx * 0.2)
        ev = em.process_assessment("CAM_SYNTH_NORM", "Synth Norm", ad)

        if step_i < 2:
            assert ad["temporal_state"] == "TRANSIENT_DEVIATION"
            assert ev is None
        else:
            assert ad["temporal_state"] == "SUSTAINED_DEVIATION"
            assert ev is not None
            created_event = ev

    assert created_event is not None
    assert created_event["event_status"] == "ACTIVE"
    assert created_event["max_anomaly_score"] > 4.5

    # Baseline median & MAD must remain protected from outlier poisoning
    assert bm.get_baseline("CAM_SYNTH_NORM")["median_energy"] == base_med_before
    assert bm.get_baseline("CAM_SYNTH_NORM")["mad"] == base_mad_before

    # Verify SQLite persistence survives reload
    time.sleep(0.15)
    em_reloaded = AnomalyEventManager(db_path=str(db_file))
    recents = em_reloaded.get_recent_events(limit=10)
    assert any(e["event_id"] == created_event["event_id"] for e in recents)


def test_negative_energy_drop_does_not_trigger_false_motion_alert():
    """Verify activity dropping to zero (stillness) does not raise false HIGH_DEVIATION alarms."""
    from api.motion_anomaly import AnomalyLevel, MotionAnomalyDetector

    det = MotionAnomalyDetector(camera_id="CAM_STILL_CHECK", min_sustained_samples=3)
    ready_baseline = {
        "learning_status": "READY",
        "confidence": 1.0,
        "median_energy": 11.1,
        "mad": 1.4,
        "std_energy": 1.8,
        "ema_energy": 11.0,
    }
    for _ in range(5):
        res = det.evaluate(current_energy=0.0, baseline_stats=ready_baseline)
        assert res["robust_z_score"] < 0
        assert res["anomaly_level"] == AnomalyLevel.NORMAL.value
        assert res["temporal_state"] == "NORMAL"


def test_real_clip_abuse009_detection_and_api_event_exposure(client):
    """
    End-to-end verification using Abuse009_x264.mp4:
      - Ensures analytics attaches automatically when camera connects / source switches.
      - Ensures GET /api/live/analytics/anomalies exposes both ACTIVE and recently RECOVERED events.
    """
    abuse_vid = pathlib.Path("data/raw/Anomaly-Videos-Part-1/Anomaly-Videos-Part-1/Abuse/Abuse009_x264.mp4")
    if not abuse_vid.exists():
        pytest.skip("Abuse009_x264.mp4 not available in data/raw")

    cid = "CAM_ABUSE009_E2E"
    try:
        r_reg = client.post("/api/live/cameras/demo", json={
            "camera_id": cid,
            "camera_name": "E2E Abuse009 Test Cam",
            "video_path": str(abuse_vid.resolve()),
            "auto_connect": True,
        })
        assert r_reg.status_code == 201

        # Verify analytics automatically attached without clicking manual Start Analytics
        time.sleep(0.3)
        st = client.get("/api/live/analytics/status").json()
        assert st["is_running"] is True
        assert st["active_cameras"] >= 1

        # Also test manual ensure endpoint idempotency
        r_ensure = client.post("/api/live/analytics/ensure")
        assert r_ensure.status_code == 200
        assert cid in r_ensure.json()["monitored_cameras"]

        # Verify GET /api/live/analytics/anomalies returns events including recently recovered ones
        fake_evt_res = motion_analytics_manager.event_manager.process_assessment(
            cid,
            "E2E Abuse009 Test Cam",
            {
                "temporal_state": "SUSTAINED_DEVIATION",
                "anomaly_level": "HIGH_DEVIATION",
                "robust_z_score": 6.4,
                "current_motion_energy": 45.0,
                "baseline_median": 9.3,
                "baseline_mad": 3.0,
                "baseline_average": 9.5,
                "epoch": time.time(),
                "timestamp": "2026-12-05T19:00:00",
                "explanation": "Controlled E2E verification event",
            },
        )
        assert fake_evt_res is not None
        eid = fake_evt_res["event_id"]

        # Transition event to RECOVERED (simulating short burst ending before poll)
        motion_analytics_manager.event_manager.process_assessment(
            cid,
            "E2E Abuse009 Test Cam",
            {
                "temporal_state": "RECOVERED",
                "anomaly_level": "NORMAL",
                "robust_z_score": 0.4,
                "current_motion_energy": 9.8,
                "baseline_median": 9.3,
                "baseline_mad": 3.0,
                "baseline_average": 9.5,
                "epoch": time.time(),
                "timestamp": "2026-12-05T19:00:01",
                "explanation": "Recovered after burst",
            },
        )

        # GET /api/live/analytics/anomalies MUST still include this recent RECOVERED event by default
        r_anom = client.get("/api/live/analytics/anomalies?limit=50")
        assert r_anom.status_code == 200
        ids = [e["event_id"] for e in r_anom.json()["events"]]
        assert eid in ids

        # Acknowledge via API
        r_ack = client.post(f"/api/live/analytics/anomalies/{eid}/acknowledge")
        assert r_ack.status_code == 200
    finally:
        client.delete(f"/api/live/cameras/{cid}")

