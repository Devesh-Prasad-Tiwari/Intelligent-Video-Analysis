"""
tests/test_correlation_diagnostics.py
Stage 12.3.5: Correlation Diagnostic Engine Unit Tests
"""

import time
import pytest

from api.correlation_validation import CorrelationDiagnosticEngine, DiagnosticLabel
from api.camera_topology import CameraTopologyManager


@pytest.fixture
def diag_engine():
    topo = CameraTopologyManager(db_path=":memory:")
    # Set up a directed relationship CAM_01 -> CAM_02
    topo.add_relationship(
        source_camera_id="CAM_01",
        target_camera_id="CAM_02",
        relationship_type="ADJACENT_SECTOR",
        min_travel_time_sec=2.0,
        max_travel_time_sec=30.0,
        confidence=0.85,
    )
    return CorrelationDiagnosticEngine(topology_manager=topo)


def test_diagnose_insufficient_evidence(diag_engine):
    # Missing activity in both
    diag = diag_engine.diagnose_pairwise("CAM_01", "CAM_02", {}, {})
    assert diag["diagnostic_label"] == DiagnosticLabel.INSUFFICIENT_EVIDENCE
    assert diag["code"] == DiagnosticLabel.INSUFFICIENT_EVIDENCE
    assert diag["is_acceptable"] is False


def test_diagnose_simultaneous_activity(diag_engine):
    # Two cameras firing at virtually the same timestamp (dt < 2.0s)
    now = time.time()
    src_state = {"last_epoch": now, "motion_energy": 60.0, "robust_z": 3.0}
    tgt_state = {"last_epoch": now + 0.5, "motion_energy": 55.0, "robust_z": 2.8}
    diag = diag_engine.diagnose_pairwise("CAM_01", "CAM_02", src_state, tgt_state)
    assert diag["diagnostic_label"] == DiagnosticLabel.SIMULTANEOUS_ACTIVITY
    assert diag["code"] == DiagnosticLabel.SIMULTANEOUS_ACTIVITY
    assert diag["is_acceptable"] is False
    assert "simultaneous" in diag["reason"].lower()


def test_diagnose_temporal_mismatch(diag_engine):
    # Second camera fires after max travel time + matching window (dt > 60.0s)
    now = time.time()
    src_state = {"last_epoch": now, "motion_energy": 60.0, "robust_z": 3.0}
    tgt_state = {"last_epoch": now + 65.0, "motion_energy": 55.0, "robust_z": 2.8}
    diag = diag_engine.diagnose_pairwise("CAM_01", "CAM_02", src_state, tgt_state, matching_window_seconds=30.0)
    assert diag["diagnostic_label"] == DiagnosticLabel.TEMPORAL_MISMATCH
    assert diag["code"] == DiagnosticLabel.TEMPORAL_MISMATCH
    assert diag["is_acceptable"] is False
    assert "window" in diag["reason"].lower() or "travel" in diag["reason"].lower() or "exceeded" in diag["reason"].lower()


def test_diagnose_weak_topology(diag_engine):
    # Between cameras that have no relationship
    now = time.time()
    src_state = {"last_epoch": now, "motion_energy": 50.0, "robust_z": 2.5}
    tgt_state = {"last_epoch": now + 10.0, "motion_energy": 50.0, "robust_z": 2.5}
    diag = diag_engine.diagnose_pairwise("CAM_01", "CAM_99", src_state, tgt_state)
    assert diag["diagnostic_label"] == DiagnosticLabel.WEAK_TOPOLOGY_RELATIONSHIP
    assert diag["code"] == DiagnosticLabel.WEAK_TOPOLOGY_RELATIONSHIP
    assert diag["is_acceptable"] is False


def test_diagnose_energy_mismatch(diag_engine):
    # Motion energy disparity > 70% relative delta
    now = time.time()
    src_state = {"last_epoch": now, "motion_energy": 85.0, "robust_z": 3.5}
    tgt_state = {"last_epoch": now + 10.0, "motion_energy": 12.0, "robust_z": 2.1}
    diag = diag_engine.diagnose_pairwise("CAM_01", "CAM_02", src_state, tgt_state)
    assert diag["diagnostic_label"] == DiagnosticLabel.ENERGY_MISMATCH
    assert diag["code"] == DiagnosticLabel.ENERGY_MISMATCH
    assert diag["is_acceptable"] is False


def test_diagnose_normal_correlation(diag_engine):
    # Proper sequential activity matching topology window and energy profile
    now = time.time()
    src_state = {"last_epoch": now, "motion_energy": 60.0, "robust_z": 3.0}
    tgt_state = {"last_epoch": now + 12.0, "motion_energy": 55.0, "robust_z": 2.8}
    diag = diag_engine.diagnose_pairwise("CAM_01", "CAM_02", src_state, tgt_state)
    assert diag["diagnostic_label"] == DiagnosticLabel.NORMAL_CORRELATION
    assert diag["code"] == DiagnosticLabel.NORMAL_CORRELATION
    assert diag["is_acceptable"] is True
