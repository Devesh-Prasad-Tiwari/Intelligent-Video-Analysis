"""
Tests for Baseline Recovery Analysis in api/environmental_robustness.py (Stage 12.3.6)
Verifies:
- Baseline adaptation duration and deviation metrics
- Recovery time to normal classification
- BaselineRecoveryResult serialization
- Adaptation kinetics under lighting perturbations
"""

import pytest

from api.environmental_robustness import (
    BaselineRecoveryAnalyzer,
    BaselineRecoveryResult,
)


def test_baseline_recovery_result_serialization():
    """Verify BaselineRecoveryResult serializes cleanly to dict."""
    res = BaselineRecoveryResult(
        scenario_type="SUDDEN_ILLUMINATION_CHANGE",
        baseline_adaptation_duration_sec=2.4,
        maximum_baseline_deviation=18.5,
        total_anomalies_generated=3,
        persistent_false_anomalies=0,
        time_to_normal_classification_sec=0.24,
        pre_perturbation_baseline=5.0,
        peak_perturbation_baseline=23.5,
        post_recovery_baseline=5.2,
    )
    d = res.to_dict()
    assert d["scenario_type"] == "SUDDEN_ILLUMINATION_CHANGE"
    assert d["baseline_adaptation_duration_sec"] == 2.4
    assert d["maximum_baseline_deviation"] == 18.5
    assert d["persistent_false_anomalies"] == 0
    assert d["time_to_normal_classification_sec"] == 0.24


def test_baseline_recovery_analyzer_method():
    """Verify BaselineRecoveryAnalyzer.analyze_recovery method constructs valid result."""
    result = BaselineRecoveryAnalyzer.analyze_recovery(
        scenario_type="CAMERA_VIBRATION",
        pre_baseline=10.0,
        peak_baseline=35.0,
        post_baseline=10.5,
        adaptation_duration_sec=3.0,
        max_deviation=25.0,
        anomalies_count=4,
        false_anomalies=1,
        recovery_time_sec=0.5,
    )
    assert isinstance(result, BaselineRecoveryResult)
    assert result.scenario_type == "CAMERA_VIBRATION"
    assert result.maximum_baseline_deviation == 25.0
    assert result.time_to_normal_classification_sec == 0.5

