"""
tests/test_roi_anomaly.py
=========================
Unit tests for Stage 12.3.8: ROI-Aware Anomaly Detection & Temporal Persistence.
Verifies:
1. Statistical deviation classifications based on Robust Z-score thresholds.
2. Temporal persistence: transient vs sustained deviations (no single-frame alarms).
3. Recovery detection: sustained deviation correctly transitions to RECOVERED.
4. Scientific integrity: raw energy, operational weighted score, and statistical Z-score separation.
5. High-priority region restraint: sensitivity scales operational score without inflating statistical confidence.
6. Excluded zone handling: labeled EXCLUDED_SUPPRESSED and prevented from triggering alarms.
7. Operator-readable analytical explanations.
"""

import pytest

from api.roi_anomaly import (
    ROIAnomalyDetector,
    ROIAnomalyLevel,
    ROIAnomalyManager,
    ROITemporalState,
)
from api.roi_baseline import ROIBaselineLearningStatus
from api.roi_manager import RegionType


@pytest.fixture
def ready_baseline():
    """Mock a ready baseline around energy = 10.0, MAD = 2.0."""
    return {
        "learning_status": ROIBaselineLearningStatus.READY.value,
        "rolling_median": 10.0,
        "mad": 2.0,
        "observations": 50,
        "roi_version": 1,
    }


def test_roi_anomaly_level_classifications(ready_baseline):
    """Verify NORMAL, LOW, MODERATE, HIGH deviation classifications from Robust Z-scores."""
    det = ROIAnomalyDetector(camera_id="CAM_01", roi_id="roi_1")

    # 1. Normal: Energy = 12.0 (Z ~= (12-10)/(1.4826*2) = 0.67 < 2.0)
    r_norm = det.evaluate(raw_energy=12.0, baseline_stats=ready_baseline)
    assert r_norm["anomaly_level"] == ROIAnomalyLevel.NORMAL.value
    assert abs(r_norm["robust_z_score"]) < 2.0

    # 2. Low Deviation: Energy = 18.0 (Z ~= 8.0/2.965 ~= 2.70 -> 2.0 <= Z < 3.0)
    r_low = det.evaluate(raw_energy=18.0, baseline_stats=ready_baseline)
    assert r_low["anomaly_level"] == ROIAnomalyLevel.LOW_DEVIATION.value

    # 3. Moderate Deviation: Energy = 21.0 (Z ~= 11.0/2.965 ~= 3.71 -> 3.0 <= Z < 4.5)
    r_mod = det.evaluate(raw_energy=21.0, baseline_stats=ready_baseline)
    assert r_mod["anomaly_level"] == ROIAnomalyLevel.MODERATE_DEVIATION.value

    # 4. High Deviation: Energy = 30.0 (Z ~= 20.0/2.965 ~= 6.74 -> Z >= 4.5)
    r_high = det.evaluate(raw_energy=30.0, baseline_stats=ready_baseline)
    assert r_high["anomaly_level"] == ROIAnomalyLevel.HIGH_DEVIATION.value


def test_roi_anomaly_temporal_persistence(ready_baseline):
    """Verify single transient frame does not trigger event; sustained deviation required."""
    det = ROIAnomalyDetector(camera_id="CAM_01", roi_id="roi_2", min_sustained_samples=3)

    # Frame 1: High energy spike (Transient)
    f1 = det.evaluate(raw_energy=50.0, baseline_stats=ready_baseline)
    assert f1["temporal_state"] == ROITemporalState.TRANSIENT_DEVIATION.value
    assert f1["is_sustained_anomaly"] is False
    assert f1["consecutive_anomalous_samples"] == 1

    # Frame 2: Still high (Transient)
    f2 = det.evaluate(raw_energy=52.0, baseline_stats=ready_baseline)
    assert f2["temporal_state"] == ROITemporalState.TRANSIENT_DEVIATION.value
    assert f2["is_sustained_anomaly"] is False
    assert f2["consecutive_anomalous_samples"] == 2

    # Frame 3: Sustained! (>= 3 consecutive samples)
    f3 = det.evaluate(raw_energy=49.0, baseline_stats=ready_baseline)
    assert f3["temporal_state"] == ROITemporalState.SUSTAINED_DEVIATION.value
    assert f3["is_sustained_anomaly"] is True
    assert f3["consecutive_anomalous_samples"] == 3
    assert f3["sustained_duration_sec"] >= 0.0


def test_roi_anomaly_recovery_kinetics(ready_baseline):
    """Verify return to normal activity transitions to RECOVERED state."""
    det = ROIAnomalyDetector(camera_id="CAM_01", roi_id="roi_3", min_sustained_samples=2, min_recovery_samples=3)

    # Trigger sustained deviation (2 frames)
    det.evaluate(raw_energy=60.0, baseline_stats=ready_baseline)
    f2 = det.evaluate(raw_energy=60.0, baseline_stats=ready_baseline)
    assert f2["is_sustained_anomaly"] is True

    # Return to normal: Frame 1 & 2 of normal (recovering)
    r1 = det.evaluate(raw_energy=10.0, baseline_stats=ready_baseline)
    assert r1["temporal_state"] == ROITemporalState.SUSTAINED_DEVIATION.value  # still waiting for min recovery

    r2 = det.evaluate(raw_energy=10.0, baseline_stats=ready_baseline)
    assert r2["temporal_state"] == ROITemporalState.SUSTAINED_DEVIATION.value

    # Frame 3 of normal (reaches min_recovery_samples=3 -> RECOVERED)
    r3 = det.evaluate(raw_energy=10.0, baseline_stats=ready_baseline)
    assert r3["temporal_state"] == ROITemporalState.RECOVERED.value
    assert r3["is_sustained_anomaly"] is False


def test_scientific_integrity_operational_vs_statistical_separation(ready_baseline):
    """Verify sensitivity multiplier scales operational score, but does NOT artificially inflate Z-score."""
    det = ROIAnomalyDetector(camera_id="CAM_01", roi_id="roi_4", sensitivity=2.0)

    # Raw energy = 20.0, Sensitivity = 2.0
    res = det.evaluate(raw_energy=20.0, baseline_stats=ready_baseline)

    # Statistical Z-score is derived strictly from raw energy (20 - 10) / (1.4826*2) ~= 3.37
    assert 3.3 <= res["robust_z_score"] <= 3.5
    assert res["raw_energy"] == 20.0
    # Operational score is scaled (20.0 * 2.0 = 40.0)
    assert res["operational_score"] == 40.0


def test_high_priority_region_restraint(ready_baseline):
    """Verify HIGH_PRIORITY region is flagged for attention but not falsely branded confirmed incident."""
    det = ROIAnomalyDetector(
        camera_id="CAM_01",
        roi_id="roi_high_1",
        region_type=RegionType.HIGH_PRIORITY.value,
        sensitivity=1.5,
    )

    res = det.evaluate(raw_energy=25.0, baseline_stats=ready_baseline)
    assert res["region_type"] == RegionType.HIGH_PRIORITY.value
    assert "High-Priority" in res["explanation"]
    # Operational score scaled (25 * 1.5 = 37.5)
    assert res["operational_score"] == 37.5


def test_excluded_zone_suppression_in_anomaly_engine(ready_baseline):
    """Verify activity inside an EXCLUDED zone evaluates to EXCLUDED_SUPPRESSED and never sets is_sustained_anomaly."""
    det = ROIAnomalyDetector(
        camera_id="CAM_02",
        roi_id="roi_exc_anom",
        region_type=RegionType.EXCLUDED.value,
    )

    for _ in range(5):
        res = det.evaluate(raw_energy=95.0, baseline_stats=ready_baseline)

    assert res["anomaly_level"] == ROIAnomalyLevel.EXCLUDED_SUPPRESSED.value
    assert res["is_sustained_anomaly"] is False
    assert "suppressed" in res["explanation"].lower()


def test_insufficient_data_handling():
    """Verify baseline in LEARNING or INIT status produces INSUFFICIENT_DATA anomaly level."""
    det = ROIAnomalyDetector(camera_id="CAM_01", roi_id="roi_init")
    unready_baseline = {
        "learning_status": ROIBaselineLearningStatus.LEARNING.value,
        "rolling_median": 5.0,
        "mad": 1.0,
        "observations": 8,
        "roi_version": 1,
    }

    res = det.evaluate(raw_energy=50.0, baseline_stats=unready_baseline)
    assert res["anomaly_level"] == ROIAnomalyLevel.INSUFFICIENT_DATA.value
    assert res["is_sustained_anomaly"] is False
    assert "insufficient history" in res["explanation"].lower()

