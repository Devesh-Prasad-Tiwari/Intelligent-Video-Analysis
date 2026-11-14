"""
tests/test_correlation_calibration.py
Stage 12.3.5: Correlation Calibration Configuration and Manager Unit Tests
"""

import os
import tempfile
import pytest

from api.correlation_validation import (
    CorrelationCalibrationConfig,
    CorrelationCalibrationManager,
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
def calib_manager(temp_db):
    return CorrelationCalibrationManager(db_path=temp_db)


def test_default_calibration_config():
    cfg = CorrelationCalibrationConfig()
    assert cfg.temporal_matching_window == 30.0
    assert cfg.expected_min_travel_time == 2.0
    assert cfg.expected_max_travel_time == 30.0
    assert cfg.correlation_confidence_threshold == 50.0
    assert cfg.min_sequence_length == 2
    assert cfg.sequence_expiration_timeout == 60.0
    assert cfg.duplicate_suppression_window == 30.0


def test_manager_boundary_validation(calib_manager):
    # Valid custom config update
    updated = calib_manager.update_config(
        {
            "temporal_matching_window": 45.0,
            "expected_min_travel_time": 5.0,
            "expected_max_travel_time": 60.0,
            "correlation_confidence_threshold": 65.0,
            "min_sequence_length": 3,
            "sequence_expiration_timeout": 120.0,
            "duplicate_suppression_window": 15.0,
        },
        updated_by="Engineer",
    )
    assert updated.temporal_matching_window == 45.0
    assert updated.expected_max_travel_time == 60.0
    assert updated.updated_by == "Engineer"

    # Invalid temporal_matching_window (< 5.0)
    with pytest.raises(ValueError):
        calib_manager.update_config({"temporal_matching_window": 2.0})

    # Invalid min_travel_time >= max_travel_time
    with pytest.raises(ValueError):
        calib_manager.update_config({"expected_min_travel_time": 50.0, "expected_max_travel_time": 20.0})

    # Invalid confidence threshold (> 100.0)
    with pytest.raises(ValueError):
        calib_manager.update_config({"correlation_confidence_threshold": 105.0})

    # Invalid min_sequence_length (< 1)
    with pytest.raises(ValueError):
        calib_manager.update_config({"min_sequence_length": 0})


def test_manager_persistence_and_update(calib_manager):
    initial = calib_manager.get_config()
    assert initial.temporal_matching_window == 30.0

    updated = calib_manager.update_config(
        {
            "temporal_matching_window": 40.0,
            "correlation_confidence_threshold": 55.0,
        },
        updated_by="Senior Analyst",
    )
    assert updated.temporal_matching_window == 40.0
    assert updated.correlation_confidence_threshold == 55.0
    assert updated.updated_by == "Senior Analyst"

    # Reload from DB via fresh manager instance
    reloaded_manager = CorrelationCalibrationManager(db_path=calib_manager.db_path)
    reloaded_cfg = reloaded_manager.get_config()
    assert reloaded_cfg.temporal_matching_window == 40.0
    assert reloaded_cfg.correlation_confidence_threshold == 55.0
    assert reloaded_cfg.updated_by == "Senior Analyst"


def test_manager_reset_to_default(calib_manager):
    calib_manager.update_config({"temporal_matching_window": 50.0})
    reset_cfg = calib_manager.reset_to_default(updated_by="Admin")
    assert reset_cfg.temporal_matching_window == 30.0
    assert reset_cfg.expected_min_travel_time == 2.0
    assert reset_cfg.updated_by == "Admin"


def test_manager_history_tracking(calib_manager):
    calib_manager.update_config({"temporal_matching_window": 35.0}, updated_by="User A")
    calib_manager.update_config({"temporal_matching_window": 42.0}, updated_by="User B")
    history = calib_manager.get_history(limit=5)
    assert len(history) >= 2
    assert history[0]["updated_by"] == "User B"
    assert history[1]["updated_by"] == "User A"
