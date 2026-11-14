"""
tests/test_motion_anomaly.py
============================
Unit tests for Motion Anomaly Scoring Engine and Temporal Validation (Stage 12.3.3).
"""

import pytest

from api.motion_anomaly import (
    AnomalyLevel,
    MotionAnomalyDetector,
    MotionAnomalyManager,
    TemporalState,
)


def test_robust_z_score_calculation():
    detector = MotionAnomalyDetector(camera_id="CAM_Z")
    baseline = {
        "learning_status": "READY",
        "confidence": 1.0,
        "median_energy": 10.0,
        "mad": 2.0,
        "std_energy": 2.5,
        "ema_energy": 10.0,
    }

    # X = 10.0 -> Robust Z = 0.6745 * (10 - 10) / 2.0 = 0.0 -> NORMAL
    res0 = detector.evaluate(current_energy=10.0, baseline_stats=baseline)
    assert res0["robust_z_score"] == 0.0
    assert res0["anomaly_level"] == AnomalyLevel.NORMAL.value

    # X = 16.0 -> Deviation = +6.0
    # Robust Z = 0.6745 * 6.0 / 2.0 = 2.02 -> LOW_DEVIATION
    res_low = detector.evaluate(current_energy=16.0, baseline_stats=baseline)
    assert pytest.approx(res_low["robust_z_score"], 0.05) == 2.02
    assert res_low["anomaly_level"] == AnomalyLevel.LOW_DEVIATION.value

    # X = 20.0 -> Deviation = +10.0
    # Robust Z = 0.6745 * 10.0 / 2.0 = 3.37 -> MODERATE_DEVIATION
    res_mod = detector.evaluate(current_energy=20.0, baseline_stats=baseline)
    assert pytest.approx(res_mod["robust_z_score"], 0.05) == 3.37
    assert res_mod["anomaly_level"] == AnomalyLevel.MODERATE_DEVIATION.value

    # X = 25.0 -> Deviation = +15.0
    # Robust Z = 0.6745 * 15.0 / 2.0 = 5.06 -> HIGH_DEVIATION
    res_high = detector.evaluate(current_energy=25.0, baseline_stats=baseline)
    assert pytest.approx(res_high["robust_z_score"], 0.05) == 5.06
    assert res_high["anomaly_level"] == AnomalyLevel.HIGH_DEVIATION.value


def test_zero_mad_safe_fallback():
    detector = MotionAnomalyDetector(camera_id="CAM_ZERO_MAD")

    # Baseline with MAD = 0, but std = 2.0
    baseline_std = {
        "learning_status": "READY",
        "confidence": 1.0,
        "median_energy": 5.0,
        "mad": 0.0,
        "std_energy": 2.0,
        "ema_energy": 5.0,
    }
    # Fallback to (X - ema) / std = (9.0 - 5.0) / 2.0 = 2.0
    res_std = detector.evaluate(current_energy=9.0, baseline_stats=baseline_std)
    assert pytest.approx(res_std["robust_z_score"], 0.05) == 2.0
    assert res_std["anomaly_level"] == AnomalyLevel.LOW_DEVIATION.value

    # Baseline with MAD = 0 and std = 0 (completely static)
    baseline_static = {
        "learning_status": "READY",
        "confidence": 1.0,
        "median_energy": 0.0,
        "mad": 0.0,
        "std_energy": 0.0,
        "ema_energy": 0.0,
    }
    # Fallback to (X - 0.0) / 0.5 = 2.0 / 0.5 = 4.0
    res_static = detector.evaluate(current_energy=2.0, baseline_stats=baseline_static)
    assert pytest.approx(res_static["robust_z_score"], 0.05) == 4.0
    assert res_static["anomaly_level"] == AnomalyLevel.MODERATE_DEVIATION.value


def test_uncalibrated_baseline_reports_normal():
    detector = MotionAnomalyDetector(camera_id="CAM_INIT")
    baseline_init = {
        "learning_status": "INITIALIZING",
        "confidence": 0.1,
        "median_energy": 5.0,
        "mad": 1.0,
        "std_energy": 1.0,
        "ema_energy": 5.0,
    }

    # Even with a large spike, an initializing baseline must classify as NORMAL
    res = detector.evaluate(current_energy=60.0, baseline_stats=baseline_init)
    assert res["anomaly_level"] == AnomalyLevel.NORMAL.value
    assert "calibrating" in res["explanation"].lower()


def test_temporal_validation_hysteresis_and_persistence():
    detector = MotionAnomalyDetector(
        camera_id="CAM_TEMP",
        min_sustained_samples=3,
        min_recovery_samples=3,
    )
    baseline = {
        "learning_status": "READY",
        "confidence": 1.0,
        "median_energy": 10.0,
        "mad": 2.0,
        "std_energy": 2.0,
        "ema_energy": 10.0,
    }

    # Sample 1 anomalous -> TRANSIENT
    res1 = detector.evaluate(25.0, baseline)
    assert res1["anomaly_level"] == AnomalyLevel.HIGH_DEVIATION.value
    assert res1["temporal_state"] == TemporalState.TRANSIENT_DEVIATION.value

    # Sample 2 anomalous -> Still TRANSIENT
    res2 = detector.evaluate(25.0, baseline)
    assert res2["temporal_state"] == TemporalState.TRANSIENT_DEVIATION.value

    # Sample 3 anomalous (>= 3) -> Transitions to SUSTAINED_DEVIATION
    res3 = detector.evaluate(25.0, baseline)
    assert res3["temporal_state"] == TemporalState.SUSTAINED_DEVIATION.value

    # Sample 4 still anomalous -> Stays SUSTAINED
    res4 = detector.evaluate(25.0, baseline)
    assert res4["temporal_state"] == TemporalState.SUSTAINED_DEVIATION.value

    # Recovery Phase:
    # 1 normal sample -> Stays SUSTAINED (requires 3 normal samples for hysteresis)
    res_rec1 = detector.evaluate(10.0, baseline)
    assert res_rec1["anomaly_level"] == AnomalyLevel.NORMAL.value
    assert res_rec1["temporal_state"] == TemporalState.SUSTAINED_DEVIATION.value

    # 2nd normal sample -> Still SUSTAINED
    res_rec2 = detector.evaluate(10.0, baseline)
    assert res_rec2["temporal_state"] == TemporalState.SUSTAINED_DEVIATION.value

    # 3rd normal sample -> RECOVERED!
    res_rec3 = detector.evaluate(10.0, baseline)
    assert res_rec3["temporal_state"] == TemporalState.RECOVERED.value


def test_anomaly_manager_orchestration():
    mgr = MotionAnomalyManager()
    baseline = {
        "learning_status": "READY",
        "confidence": 1.0,
        "median_energy": 10.0,
        "mad": 2.0,
        "std_energy": 2.0,
        "ema_energy": 10.0,
    }

    res_cam1 = mgr.evaluate_anomaly("CAM_01", 10.0, baseline, camera_name="Sector 1")
    res_cam2 = mgr.evaluate_anomaly("CAM_02", 28.0, baseline, camera_name="Sector 2")

    assert res_cam1["anomaly_level"] == AnomalyLevel.NORMAL.value
    assert res_cam2["anomaly_level"] == AnomalyLevel.HIGH_DEVIATION.value

    hist = mgr.get_history("CAM_02", limit=10)
    assert len(hist) == 1
    assert hist[0]["camera_id"] == "CAM_02"
