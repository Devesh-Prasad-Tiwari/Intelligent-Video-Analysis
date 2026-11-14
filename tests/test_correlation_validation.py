"""
tests/test_correlation_validation.py
Stage 12.3.5: Controlled Synthetic Validation Framework Unit Tests
"""

import os
import tempfile
import pytest

from api.correlation_validation import (
    ControlledValidationFramework,
    CorrelationCalibrationConfig,
    ValidationScenario,
)


@pytest.fixture
def temp_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    try:
        os.remove(path)
    except OSError:
        pass


@pytest.fixture
def framework(temp_db):
    return ControlledValidationFramework(db_path=temp_db)


def test_predefined_scenarios_count(framework):
    scenarios = framework.get_predefined_scenarios()
    assert len(scenarios) == 8
    expected_ids = {
        "SCENARIO_1_VALID_SEQUENTIAL",
        "SCENARIO_2_SIMULTANEOUS_ACTIVITY",
        "SCENARIO_3_DELAYED_ACTIVITY",
        "SCENARIO_4_ISOLATED_ACTIVITY",
        "SCENARIO_5_REPEATED_ACTIVITY",
        "SCENARIO_6_REVERSE_SEQUENCE",
        "SCENARIO_7_UNRELATED_ACTIVITY",
        "SCENARIO_8_INCOMPLETE_SEQUENCE",
    }
    actual_ids = {sc.scenario_id for sc in scenarios}
    assert actual_ids == expected_ids


def test_full_validation_suite_all_pass(framework):
    report = framework.run_validation_suite()
    assert report["is_synthetic"] is True
    assert report["total_scenarios"] == 8
    assert report["passed_scenarios"] == 8
    assert report["failed_scenarios"] == 0

    metrics = report["metrics"]
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 1.0
    assert metrics["false_positive_rate"] == 0.0
    assert metrics["sequence_completion_rate"] == 1.0
    assert metrics["average_detection_delay_sec"] > 0

    cm = report["confusion_matrix"]
    assert cm["tp"] == 1
    assert cm["fp"] == 0
    assert cm["tn"] == 7
    assert cm["fn"] == 0

    sc_results = report["scenario_results"]
    assert len(sc_results) == 8

    # Check Scenario 1 is True Positive
    sc1 = next(r for r in sc_results if r["scenario_id"] == "SCENARIO_1_VALID_SEQUENTIAL")
    assert sc1["passed"] is True
    assert sc1["status"] == "PASSED"
    assert sc1["classification"] == "TP"

    # Check Scenarios 2-8 are True Negatives
    for sc_id in [
        "SCENARIO_2_SIMULTANEOUS_ACTIVITY",
        "SCENARIO_3_DELAYED_ACTIVITY",
        "SCENARIO_4_ISOLATED_ACTIVITY",
        "SCENARIO_5_REPEATED_ACTIVITY",
        "SCENARIO_6_REVERSE_SEQUENCE",
        "SCENARIO_7_UNRELATED_ACTIVITY",
        "SCENARIO_8_INCOMPLETE_SEQUENCE",
    ]:
        sc_res = next(r for r in sc_results if r["scenario_id"] == sc_id)
        assert sc_res["passed"] is True
        assert sc_res["status"] == "PASSED"
        assert sc_res["classification"] == "TN"


def test_validation_persistence_and_retrieval(framework):
    report = framework.run_validation_suite()
    run_id = report["run_id"]

    # Test get_latest_results
    latest = framework.get_latest_results()
    assert latest is not None
    assert latest["run_id"] == run_id
    assert len(latest["scenario_results"]) == 8

    # Test get_history
    history = framework.get_history(limit=5)
    assert len(history) >= 1
    assert history[0]["run_id"] == run_id
    assert history[0]["total_scenarios"] == 8
    assert history[0]["passed_scenarios"] == 8


def test_safe_metrics_zero_denominators():
    m = ControlledValidationFramework._compute_metrics(
        tp=0, fp=0, tn=0, fn=0, delays=[], completed_seqs=0, total_valid_seqs=0
    )
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0
    assert m["f1_score"] == 0.0
    assert m["false_positive_rate"] == 0.0
    assert m["average_detection_delay_sec"] == 0.0
    assert m["sequence_completion_rate"] == 0.0
    assert m["precision_details"]["denominator"] == 0
    assert m["recall_details"]["denominator"] == 0
    assert m["fpr_details"]["denominator"] == 0
