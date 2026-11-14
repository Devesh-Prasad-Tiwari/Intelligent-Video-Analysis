"""
Tests for CameraHealthClassifier and EnvironmentalDiagnosticsEngine in api/environmental_robustness.py (Stage 12.3.6)
Verifies:
- Standardized camera health classification: HEALTHY, DEGRADED, STALLED, RECONNECTING, DISCONNECTED
- Handling of edge cases: 0 FPS, missing frames, thread stopped
- Environmental condition diagnostics (lighting disturbance, vibration, low light, frame delay)
"""

import pytest

from api.environmental_robustness import (
    CameraHealthClassifier,
    CameraHealthState,
    EnvironmentalDiagnosticsEngine,
    EnvironmentalDiagnosticCode,
)


def test_camera_health_classification_states():
    """Verify all 5 standardized camera health states are correctly classified."""
    # 1. HEALTHY: active ingestion at nominal fps
    healthy_h = {
        "camera_id": "CAM_01",
        "connection_state": "CONNECTED",
        "worker_thread_state": "running",
        "frame_ingestion_state": "active",
        "current_fps": 25.0,
    }
    c_healthy = CameraHealthClassifier.classify_worker_health(healthy_h)
    assert c_healthy["health_state"] == CameraHealthState.HEALTHY.value
    assert c_healthy["is_usable"] is True

    # 2. DEGRADED: low fps or waiting first frame
    degraded_h = {
        "camera_id": "CAM_02",
        "connection_state": "CONNECTED",
        "worker_thread_state": "running",
        "frame_ingestion_state": "active",
        "current_fps": 4.5,
    }
    c_degraded = CameraHealthClassifier.classify_worker_health(degraded_h)
    assert c_degraded["health_state"] == CameraHealthState.DEGRADED.value
    assert c_degraded["is_usable"] is True

    # 3. STALLED: frame ingestion stalled
    stalled_h = {
        "camera_id": "CAM_03",
        "connection_state": "CONNECTED",
        "worker_thread_state": "running",
        "frame_ingestion_state": "stalled",
        "current_fps": 0.0,
    }
    c_stalled = CameraHealthClassifier.classify_worker_health(stalled_h)
    assert c_stalled["health_state"] == CameraHealthState.STALLED.value
    assert c_stalled["is_usable"] is False

    # 4. RECONNECTING: connecting status
    reconn_h = {
        "camera_id": "CAM_04",
        "connection_state": "CONNECTING",
        "worker_thread_state": "running",
        "frame_ingestion_state": "connecting",
        "current_fps": 0.0,
    }
    c_reconn = CameraHealthClassifier.classify_worker_health(reconn_h)
    assert c_reconn["health_state"] == CameraHealthState.RECONNECTING.value
    assert c_reconn["is_usable"] is False

    # 5. DISCONNECTED: disconnected or stopped
    disconn_h = {
        "camera_id": "CAM_05",
        "connection_state": "DISCONNECTED",
        "worker_thread_state": "stopped",
        "frame_ingestion_state": "idle",
        "current_fps": 0.0,
    }
    c_disconn = CameraHealthClassifier.classify_worker_health(disconn_h)
    assert c_disconn["health_state"] == CameraHealthState.DISCONNECTED.value
    assert c_disconn["is_usable"] is False


def test_environmental_diagnostics_lighting_disturbance():
    """Verify diagnostic detection of global sudden illumination change."""
    diag = EnvironmentalDiagnosticsEngine.diagnose_frame_conditions(
        motion_energy=75.0,
        contours_count=1,
        bounding_boxes=[(0, 0, 310, 235)],
        mean_intensity=210.0,
    )
    assert diag["code"] == EnvironmentalDiagnosticCode.POSSIBLE_LIGHTING_DISTURBANCE
    assert diag["severity"] == "HIGH"


def test_environmental_diagnostics_feed_interruption():
    """Verify diagnostic detection of frame ingestion delay."""
    diag = EnvironmentalDiagnosticsEngine.diagnose_frame_conditions(
        motion_energy=0.0,
        contours_count=0,
        bounding_boxes=[],
        time_since_last_frame=4.5,
    )
    assert diag["code"] == EnvironmentalDiagnosticCode.FEED_INTERRUPTION
    assert diag["severity"] == "HIGH"


def test_environmental_diagnostics_low_light():
    """Verify diagnostic detection of low light conditions."""
    diag = EnvironmentalDiagnosticsEngine.diagnose_frame_conditions(
        motion_energy=3.0,
        contours_count=0,
        bounding_boxes=[],
        mean_intensity=15.0,
    )
    assert diag["code"] == EnvironmentalDiagnosticCode.LOW_LIGHT_DEGRADATION
    assert diag["severity"] == "LOW"


def test_environmental_diagnostics_normal_operation():
    """Verify normal operating conditions when metrics are within nominal ranges."""
    diag = EnvironmentalDiagnosticsEngine.diagnose_frame_conditions(
        motion_energy=2.0,
        contours_count=0,
        bounding_boxes=[],
        mean_intensity=120.0,
        time_since_last_frame=0.04,
    )
    assert diag["code"] == EnvironmentalDiagnosticCode.NORMAL_OPERATION
    assert diag["severity"] == "NONE"

