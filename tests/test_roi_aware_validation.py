"""
tests/test_roi_aware_validation.py
==================================
Unit tests for ROIAwareValidationSuite (Stage 12.3.8).
Verifies that all 10 synthetic evaluation scenarios run deterministically,
pass successfully, and satisfy operational validation criteria:
- Total scenarios: 10
- Passed scenarios: 10
- Precision >= 0.95
- Recall >= 0.95
- Excluded suppression rate >= 0.95
- Latency and recovery benchmark metrics
- SQLite persistence of validation run summary
"""

import os
import sqlite3
import tempfile
import pytest

from api.roi_aware_validation import ROIAwareValidationSuite, ROISyntheticScenarioID


@pytest.fixture
def temp_val_suite():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        temp_db = tf.name
    suite = ROIAwareValidationSuite(db_path=temp_db)
    yield suite, temp_db
    if os.path.exists(temp_db):
        try:
            os.remove(temp_db)
        except Exception:
            pass


def test_roi_synthetic_validation_all_scenarios_pass(temp_val_suite):
    """Verify that all 10 synthetic validation scenarios pass deterministically."""
    suite, db_path = temp_val_suite
    results = suite.run_suite(seed=42)

    assert results["total_scenarios"] == 10
    assert results["passed_scenarios"] == 10
    assert results["failed_scenarios"] == 0
    assert len(results["scenarios"]) == 10

    # Verify scenario IDs
    expected_ids = {s.value for s in ROISyntheticScenarioID}
    actual_ids = {r["scenario_id"] for r in results["scenarios"]}
    assert expected_ids == actual_ids

    # Each scenario must have status PASS
    for sc in results["scenarios"]:
        assert sc["status"] == "PASS", f"Scenario {sc['scenario_id']} failed: {sc.get('details')}"
        assert "latency_ms" in sc
        assert sc["latency_ms"] >= 0.0

    # Aggregate metrics
    assert results["suite_precision"] >= 0.95
    assert results["suite_recall"] >= 0.95
    assert results["excluded_suppression_rate"] >= 0.95
    assert results["avg_detection_latency_ms"] < 100.0

    # SQLite persistence verification
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute("SELECT * FROM roi_validation_runs WHERE run_id = ?", (results["run_id"],))
        row = cur.fetchone()
        assert row is not None
        assert row["total_scenarios"] == 10
        assert row["passed_scenarios"] == 10
        assert row["suite_precision"] >= 0.95


def test_roi_validation_determinism(temp_val_suite):
    """Verify that identical random seeds produce identical results."""
    suite, _ = temp_val_suite
    res1 = suite.run_suite(seed=123)
    res2 = suite.run_suite(seed=123)

    assert res1["suite_precision"] == res2["suite_precision"]
    assert res1["suite_recall"] == res2["suite_recall"]
    assert res1["excluded_suppression_rate"] == res2["excluded_suppression_rate"]

