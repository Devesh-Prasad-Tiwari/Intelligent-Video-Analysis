"""
Tests for EnvironmentalRobustnessEngine in api/environmental_robustness.py (Stage 12.3.6)
Verifies:
- Suite execution across all 10 scenarios
- Metrics computation (FMR, FAR, latency, recovery)
- Division-by-zero resilience
- SQLite history persistence and retrieval
- Mandatory synthetic disclaimer presence
"""

import pytest
from unittest.mock import MagicMock

from api.environmental_robustness import EnvironmentalRobustnessEngine
from api.environmental_scenarios import EnvironmentalScenarioConfig, EnvironmentalScenarioType


@pytest.fixture
def robustness_engine():
    mock_cam_manager = MagicMock()
    mock_cam_manager.list_cameras.return_value = [{"camera_id": f"CAM_{i:02d}"} for i in range(1, 10)]
    return EnvironmentalRobustnessEngine(camera_manager=mock_cam_manager, db_path=":memory:")


def test_robustness_suite_execution_and_pass_rate(robustness_engine):
    """Verify full 10-scenario suite execution passes and returns expected fields."""
    report = robustness_engine.run_robustness_suite(intensity=0.5, seed=42)

    assert report["is_synthetic"] is True
    assert "scientific_disclaimer" in report
    assert "real-world meteorological" in report["scientific_disclaimer"].lower()
    assert report["total_scenarios"] == 10
    assert report["passed_scenarios"] == 10
    assert report["failed_scenarios"] == 0
    assert report["suite_robustness_score"] > 80.0
    assert report["average_processing_latency_ms"] < 60.0
    assert len(report["scenario_results"]) == 10


def test_sqlite_persistence_and_history(robustness_engine):
    """Verify robustness evaluation runs are correctly persisted to SQLite."""
    rep1 = robustness_engine.run_robustness_suite(intensity=0.4, seed=1)
    rep2 = robustness_engine.run_robustness_suite(intensity=0.6, seed=2)

    latest = robustness_engine.get_latest_results()
    assert latest is not None
    assert latest["run_id"] == rep2["run_id"]

    history = robustness_engine.get_history(limit=5)
    assert len(history) == 2
    assert history[0]["run_id"] == rep2["run_id"]
    assert history[1]["run_id"] == rep1["run_id"]


def test_division_by_zero_safety(robustness_engine):
    """Verify evaluate_scenario gracefully handles zero-duration or edge cases."""
    cfg = EnvironmentalScenarioConfig(
        scenario_type=EnvironmentalScenarioType.LOW_LIGHT_CONDITIONS,
        name="Zero Duration Test",
        description="Edge case test",
        category="illumination",
        duration_frames=10,
        perturbation_start=2,
        perturbation_duration=0,  # 0 duration
        intensity=0.5,
        seed=999,
    )
    res = robustness_engine.evaluate_scenario(cfg)
    assert res["status"] in ("PASSED", "FAILED")
    assert isinstance(res["false_motion_rate"], float)
    assert isinstance(res["false_anomaly_rate"], float)
    assert isinstance(res["average_latency_ms"], float)

