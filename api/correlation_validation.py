"""
api/correlation_validation.py
=============================
Stage 12.3.5 — Correlation Validation, Calibration & Operational Reliability.

Provides:
  1. CorrelationCalibrationManager:
     Thread-safe configuration manager for correlation engine parameters
     (temporal matching window, travel time envelopes, confidence threshold,
     expiration timeout, duplicate suppression) with SQLite persistence.
  2. CorrelationDiagnosticEngine:
     Identifies potential sources of false correlation (SIMULTANEOUS_ACTIVITY,
     TEMPORAL_MISMATCH, WEAK_TOPOLOGY_RELATIONSHIP, ENERGY_MISMATCH,
     INCOMPLETE_SEQUENCE, DUPLICATE_SEQUENCE, INSUFFICIENT_EVIDENCE).
  3. ControlledValidationFramework:
     Evaluates correlation behavior against 8 synthetic validation scenarios
     and computes rigorous mathematical metrics (TP, FP, TN, FN, Precision,
     Recall, F1, FPR, Delay, Completion Rate).

Scientific & Operational Mandate:
  Synthetic validation metrics measure algorithm reliability against controlled
  synthetic benchmark scenarios. Synthetic performance is NEVER presented as
  real-world surveillance accuracy. Temporal correlation does NOT establish
  physical object identity or tracking without calibrated sensor fusion.
"""

import collections
import dataclasses
import datetime
import json
import logging
import os
import sqlite3
import tempfile
import threading
import time
import uuid
from typing import Any, Deque, Dict, List, Optional, Tuple

from api.camera_topology import CameraTopologyManager, CameraRelationship, RelationshipType
from api.cross_camera_correlation import (
    CrossCameraCorrelationEngine,
    CorrelationEventManager,
    SequenceStatus,
    CorrelationScoreBreakdown,
)

log = logging.getLogger("sih26187.correlation_validation")


# ─────────────────────────────────────────────────────────────────────────────
# Phase 4: Correlation Calibration Configuration
# ─────────────────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class CorrelationCalibrationConfig:
    """Configurable operational parameters for the cross-camera correlation engine."""
    temporal_matching_window: float = 30.0        # Grace period window (s) for linear decay
    expected_min_travel_time: float = 2.0         # Default minimum physical transit time (s)
    expected_max_travel_time: float = 30.0        # Default maximum expected transit time (s)
    correlation_confidence_threshold: float = 50.0 # Minimum score required for validated sequence
    min_sequence_length: int = 2                  # Minimum camera hops for a sequence
    sequence_expiration_timeout: float = 60.0     # Inactivity timeout (s) before candidate expiration
    duplicate_suppression_window: float = 30.0    # Deduplication suppression window (s)
    updated_at: str = dataclasses.field(default_factory=lambda: datetime.datetime.now().isoformat())
    updated_by: str = "System"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "temporal_matching_window": round(float(self.temporal_matching_window), 1),
            "expected_min_travel_time": round(float(self.expected_min_travel_time), 1),
            "expected_max_travel_time": round(float(self.expected_max_travel_time), 1),
            "correlation_confidence_threshold": round(float(self.correlation_confidence_threshold), 1),
            "min_sequence_length": int(self.min_sequence_length),
            "sequence_expiration_timeout": round(float(self.sequence_expiration_timeout), 1),
            "duplicate_suppression_window": round(float(self.duplicate_suppression_window), 1),
            "updated_at": self.updated_at,
            "updated_by": self.updated_by,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "CorrelationCalibrationConfig":
        return cls(
            temporal_matching_window=float(data.get("temporal_matching_window", 30.0)),
            expected_min_travel_time=float(data.get("expected_min_travel_time", 2.0)),
            expected_max_travel_time=float(data.get("expected_max_travel_time", 30.0)),
            correlation_confidence_threshold=float(data.get("correlation_confidence_threshold", 50.0)),
            min_sequence_length=int(data.get("min_sequence_length", 2)),
            sequence_expiration_timeout=float(data.get("sequence_expiration_timeout", 60.0)),
            duplicate_suppression_window=float(data.get("duplicate_suppression_window", 30.0)),
            updated_at=data.get("updated_at", datetime.datetime.now().isoformat()),
            updated_by=data.get("updated_by", "System"),
        )


class CorrelationCalibrationManager:
    """Manages thread-safe persistence and validation of correlation calibration parameters."""

    def __init__(self, db_path: str = "data/reviews.db"):
        self.db_path = db_path
        self._config = CorrelationCalibrationConfig()
        self._lock = threading.Lock()
        self._init_db()
        self._load_from_db()

    def _init_db(self) -> None:
        try:
            with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS correlation_calibration (
                        config_id TEXT PRIMARY KEY,
                        temporal_matching_window REAL NOT NULL,
                        expected_min_travel_time REAL NOT NULL,
                        expected_max_travel_time REAL NOT NULL,
                        correlation_confidence_threshold REAL NOT NULL,
                        min_sequence_length INTEGER NOT NULL,
                        sequence_expiration_timeout REAL NOT NULL,
                        duplicate_suppression_window REAL NOT NULL,
                        updated_at TEXT NOT NULL,
                        updated_by TEXT NOT NULL
                    )
                """)
                conn.commit()
        except Exception as e:
            log.warning(f"Error initializing correlation_calibration table: {e}")

    def _load_from_db(self) -> None:
        try:
            with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                conn.row_factory = sqlite3.Row
                cur = conn.cursor()
                cur.execute("SELECT * FROM correlation_calibration WHERE config_id = 'default'")
                row = cur.fetchone()
                if row:
                    self._config = CorrelationCalibrationConfig(
                        temporal_matching_window=float(row["temporal_matching_window"]),
                        expected_min_travel_time=float(row["expected_min_travel_time"]),
                        expected_max_travel_time=float(row["expected_max_travel_time"]),
                        correlation_confidence_threshold=float(row["correlation_confidence_threshold"]),
                        min_sequence_length=int(row["min_sequence_length"]),
                        sequence_expiration_timeout=float(row["sequence_expiration_timeout"]),
                        duplicate_suppression_window=float(row["duplicate_suppression_window"]),
                        updated_at=row["updated_at"],
                        updated_by=row["updated_by"],
                    )
        except Exception as e:
            log.warning(f"Failed to load calibration config from DB: {e}")

    def _persist(self, cfg: CorrelationCalibrationConfig) -> None:
        try:
            with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS correlation_calibration_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        temporal_matching_window REAL NOT NULL,
                        expected_min_travel_time REAL NOT NULL,
                        expected_max_travel_time REAL NOT NULL,
                        correlation_confidence_threshold REAL NOT NULL,
                        min_sequence_length INTEGER NOT NULL,
                        sequence_expiration_timeout REAL NOT NULL,
                        duplicate_suppression_window REAL NOT NULL,
                        updated_at TEXT NOT NULL,
                        updated_by TEXT NOT NULL
                    )
                """)
                conn.execute("""
                    INSERT OR REPLACE INTO correlation_calibration (
                        config_id, temporal_matching_window, expected_min_travel_time,
                        expected_max_travel_time, correlation_confidence_threshold,
                        min_sequence_length, sequence_expiration_timeout,
                        duplicate_suppression_window, updated_at, updated_by
                    ) VALUES ('default', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    cfg.temporal_matching_window,
                    cfg.expected_min_travel_time,
                    cfg.expected_max_travel_time,
                    cfg.correlation_confidence_threshold,
                    cfg.min_sequence_length,
                    cfg.sequence_expiration_timeout,
                    cfg.duplicate_suppression_window,
                    cfg.updated_at,
                    cfg.updated_by,
                ))
                conn.execute("""
                    INSERT INTO correlation_calibration_history (
                        temporal_matching_window, expected_min_travel_time,
                        expected_max_travel_time, correlation_confidence_threshold,
                        min_sequence_length, sequence_expiration_timeout,
                        duplicate_suppression_window, updated_at, updated_by
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    cfg.temporal_matching_window,
                    cfg.expected_min_travel_time,
                    cfg.expected_max_travel_time,
                    cfg.correlation_confidence_threshold,
                    cfg.min_sequence_length,
                    cfg.sequence_expiration_timeout,
                    cfg.duplicate_suppression_window,
                    cfg.updated_at,
                    cfg.updated_by,
                ))
                conn.commit()
        except Exception as ex:
            log.error(f"Failed to persist calibration config: {ex}")

    def get_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        with self._lock:
            try:
                with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                    conn.row_factory = sqlite3.Row
                    cur = conn.cursor()
                    cur.execute("""
                        SELECT * FROM correlation_calibration_history
                        ORDER BY id DESC LIMIT ?
                    """, (limit,))
                    rows = cur.fetchall()
                    return [
                        {
                            "id": r["id"],
                            "temporal_matching_window": r["temporal_matching_window"],
                            "expected_min_travel_time": r["expected_min_travel_time"],
                            "expected_max_travel_time": r["expected_max_travel_time"],
                            "correlation_confidence_threshold": r["correlation_confidence_threshold"],
                            "min_sequence_length": r["min_sequence_length"],
                            "sequence_expiration_timeout": r["sequence_expiration_timeout"],
                            "duplicate_suppression_window": r["duplicate_suppression_window"],
                            "updated_at": r["updated_at"],
                            "updated_by": r["updated_by"],
                        }
                        for r in rows
                    ]
            except Exception as e:
                log.warning(f"Failed to fetch calibration history: {e}")
                return []

    def get_config(self) -> CorrelationCalibrationConfig:
        with self._lock:
            return dataclasses.replace(self._config)

    def update_config(self, updates: Dict[str, Any], updated_by: str = "Operator") -> CorrelationCalibrationConfig:
        with self._lock:
            # Validate inputs
            t_win = float(updates.get("temporal_matching_window", self._config.temporal_matching_window))
            min_t = float(updates.get("expected_min_travel_time", self._config.expected_min_travel_time))
            max_t = float(updates.get("expected_max_travel_time", self._config.expected_max_travel_time))
            thresh = float(updates.get("correlation_confidence_threshold", self._config.correlation_confidence_threshold))
            min_len = int(updates.get("min_sequence_length", self._config.min_sequence_length))
            exp_tout = float(updates.get("sequence_expiration_timeout", self._config.sequence_expiration_timeout))
            dup_win = float(updates.get("duplicate_suppression_window", self._config.duplicate_suppression_window))

            if not (5.0 <= t_win <= 120.0):
                raise ValueError("temporal_matching_window must be between 5.0 and 120.0 seconds.")
            if not (0.0 <= min_t <= 300.0):
                raise ValueError("expected_min_travel_time must be between 0.0 and 300.0 seconds.")
            if not (5.0 <= max_t <= 600.0):
                raise ValueError("expected_max_travel_time must be between 5.0 and 600.0 seconds.")
            if max_t <= min_t:
                raise ValueError("expected_max_travel_time must be strictly greater than expected_min_travel_time.")
            if not (10.0 <= thresh <= 100.0):
                raise ValueError("correlation_confidence_threshold must be between 10.0 and 100.0.")
            if not (1 <= min_len <= 10):
                raise ValueError("min_sequence_length must be between 1 and 10.")
            if not (10.0 <= exp_tout <= 600.0):
                raise ValueError("sequence_expiration_timeout must be between 10.0 and 600.0 seconds.")
            if not (5.0 <= dup_win <= 300.0):
                raise ValueError("duplicate_suppression_window must be between 5.0 and 300.0 seconds.")

            self._config = CorrelationCalibrationConfig(
                temporal_matching_window=t_win,
                expected_min_travel_time=min_t,
                expected_max_travel_time=max_t,
                correlation_confidence_threshold=thresh,
                min_sequence_length=min_len,
                sequence_expiration_timeout=exp_tout,
                duplicate_suppression_window=dup_win,
                updated_at=datetime.datetime.now().isoformat(),
                updated_by=updated_by,
            )
            cfg_copy = dataclasses.replace(self._config)

        self._persist(cfg_copy)
        return cfg_copy

    def reset_to_default(self, updated_by: str = "Operator") -> CorrelationCalibrationConfig:
        with self._lock:
            self._config = CorrelationCalibrationConfig(
                updated_at=datetime.datetime.now().isoformat(),
                updated_by=updated_by,
            )
            cfg_copy = dataclasses.replace(self._config)
        self._persist(cfg_copy)
        return cfg_copy


# ─────────────────────────────────────────────────────────────────────────────
# Phase 5: False Correlation Analysis & Diagnostics
# ─────────────────────────────────────────────────────────────────────────────

class DiagnosticLabel:
    SIMULTANEOUS_ACTIVITY = "SIMULTANEOUS_ACTIVITY"       # Movement at roughly same second across cameras
    TEMPORAL_MISMATCH = "TEMPORAL_MISMATCH"               # Arrival outside configured travel time window
    WEAK_TOPOLOGY_RELATIONSHIP = "WEAK_TOPOLOGY_RELATIONSHIP" # Cameras unlinked or low confidence link
    ENERGY_MISMATCH = "ENERGY_MISMATCH"                   # Disparate movement intensities (>70% delta)
    INCOMPLETE_SEQUENCE = "INCOMPLETE_SEQUENCE"           # Trajectory initiated but stalled without successor
    DUPLICATE_SEQUENCE = "DUPLICATE_SEQUENCE"             # Rapid repeated burst within deduplication window
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"       # Energy or Z-score below statistical validity threshold
    NORMAL_CORRELATION = "NORMAL_CORRELATION"             # Activity satisfies valid sequence handover


class CorrelationDiagnosticEngine:
    """Evaluates potential sources of false correlation and produces operator diagnostic explanations."""

    def __init__(self, topology_manager: CameraTopologyManager):
        self.topology_manager = topology_manager

    def diagnose_pairwise(
        self,
        source_id: str,
        target_id: str,
        source_state: Dict[str, Any],
        target_state: Dict[str, Any],
        matching_window_seconds: float = 30.0,
    ) -> Dict[str, Any]:
        """
        Diagnose relationship between two camera activity observations.
        Returns diagnostic label, severity, explanation, and recommendation.
        """
        src_energy = float(source_state.get("motion_energy", 0.0))
        tgt_energy = float(target_state.get("motion_energy", 0.0))
        src_z = abs(float(source_state.get("robust_z", 0.0)))
        tgt_z = abs(float(target_state.get("robust_z", 0.0)))

        # 1. Insufficient Evidence check
        if (src_energy < 4.0 and src_z < 1.8) or (tgt_energy < 4.0 and tgt_z < 1.8):
            label = DiagnosticLabel.INSUFFICIENT_EVIDENCE
            exp = f"Motion energy ({src_energy:.1f}, {tgt_energy:.1f}) or Robust Z ({src_z:.1f}, {tgt_z:.1f}) below statistical detection threshold."
            rec = "Treat as background sensor noise; disregard for cross-camera handover."
            return {
                "diagnostic_label": label,
                "code": label,
                "confidence_impact": "HIGH",
                "explanation": exp,
                "reason": exp,
                "recommendation": rec,
                "hypothesis": rec,
                "is_acceptable": False,
            }

        edge = self.topology_manager.get_edge(source_id, target_id)

        # 2. Weak/Missing Topology Relationship
        if not edge or not edge.is_enabled:
            label = DiagnosticLabel.WEAK_TOPOLOGY_RELATIONSHIP
            exp = f"Cameras '{source_id}' and '{target_id}' have no direct or enabled topology relationship."
            rec = "Configure a calibrated sector link if physical transit between these cameras is possible."
            return {
                "diagnostic_label": label,
                "code": label,
                "confidence_impact": "HIGH",
                "explanation": exp,
                "reason": exp,
                "recommendation": rec,
                "hypothesis": rec,
                "is_acceptable": False,
            }

        min_t = edge.min_travel_time_sec
        max_t = edge.max_travel_time_sec

        t_src = source_state.get("onset_epoch", source_state.get("last_epoch", 0.0))
        t_tgt = target_state.get("onset_epoch", target_state.get("last_epoch", 0.0))
        delta_t = t_tgt - t_src

        # 3. Simultaneous Activity Check
        if delta_t < min_t and delta_t >= 0.0:
            label = DiagnosticLabel.SIMULTANEOUS_ACTIVITY
            exp = f"Elapsed transit time ({delta_t:.1f}s) is below minimum physical travel time ({min_t:.1f}s). Simultaneous activity observed."
            rec = "Likely independent environmental triggers (e.g. wind burst, lighting change) or parallel movement."
            return {
                "diagnostic_label": label,
                "code": label,
                "confidence_impact": "MODERATE",
                "explanation": exp,
                "reason": exp,
                "recommendation": rec,
                "hypothesis": rec,
                "is_acceptable": False,
            }

        # 4. Temporal Mismatch Check
        if delta_t > (max_t + matching_window_seconds):
            label = DiagnosticLabel.TEMPORAL_MISMATCH
            exp = f"Elapsed transit time ({delta_t:.1f}s) exceeded maximum allowed window ({max_t + matching_window_seconds:.1f}s)."
            rec = "Sequence window expired; arrival is temporally disconnected from upstream activity."
            return {
                "diagnostic_label": label,
                "code": label,
                "confidence_impact": "HIGH",
                "explanation": exp,
                "reason": exp,
                "recommendation": rec,
                "hypothesis": rec,
                "is_acceptable": False,
            }

        # 5. Energy Mismatch Check
        max_e = max(src_energy, tgt_energy, 10.0)
        rel_diff = abs(src_energy - tgt_energy) / max_e
        if rel_diff > 0.70:
            label = DiagnosticLabel.ENERGY_MISMATCH
            exp = f"Disparate motion intensities observed ({src_energy:.1f} vs {tgt_energy:.1f}, {rel_diff*100:.0f}% relative delta)."
            rec = "Verify whether target activity represents an unrelated secondary movement in sector."
            return {
                "diagnostic_label": label,
                "code": label,
                "confidence_impact": "MODERATE",
                "explanation": exp,
                "reason": exp,
                "recommendation": rec,
                "hypothesis": rec,
                "is_acceptable": False,
            }

        # Normal correlation
        label = DiagnosticLabel.NORMAL_CORRELATION
        exp = f"Activity on '{source_id}' and '{target_id}' satisfies temporal transit window [{min_t:.1f}s, {max_t:.1f}s] with consistent energy profile."
        rec = "Valid activity sequence candidate across monitored sector topology."
        return {
            "diagnostic_label": label,
            "code": label,
            "confidence_impact": "NONE",
            "explanation": exp,
            "reason": exp,
            "recommendation": rec,
            "hypothesis": rec,
            "is_acceptable": True,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 & 3: Controlled Validation Framework & Measurable Metrics
# ─────────────────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class ValidationScenario:
    """Predefined synthetic validation scenario with explicit expected outcome."""
    scenario_id: str
    name: str
    description: str
    category: str  # 'POSITIVE' (expects sequence detection) or 'NEGATIVE' (expects rejection/expiration)
    expected_status: str
    expected_detection: bool
    diagnostic_category: str
    camera_sequence: List[str]
    time_deltas: List[float] # Delta seconds between hops
    motion_energies: List[float] # Motion energies for each camera
    robust_z_scores: List[float] # Robust Z scores for each camera


class ControlledValidationFramework:
    """
    Executes controlled synthetic validation scenarios against isolated correlation engines,
    calculates exact mathematical metrics (TP, FP, TN, FN, Precision, Recall, F1, FPR),
    and records validation history in SQLite.
    """

    def __init__(self, db_path: str = "data/reviews.db"):
        self.db_path = db_path
        self._history: Deque[Dict[str, Any]] = collections.deque(maxlen=50)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        try:
            with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS correlation_validation_history (
                        run_id TEXT PRIMARY KEY,
                        run_timestamp TEXT NOT NULL,
                        total_scenarios INTEGER NOT NULL,
                        passed_scenarios INTEGER NOT NULL,
                        failed_scenarios INTEGER NOT NULL,
                        tp INTEGER NOT NULL,
                        fp INTEGER NOT NULL,
                        tn INTEGER NOT NULL,
                        fn INTEGER NOT NULL,
                        precision REAL NOT NULL,
                        recall REAL NOT NULL,
                        f1_score REAL NOT NULL,
                        false_positive_rate REAL NOT NULL,
                        sequence_detection_rate REAL NOT NULL,
                        average_detection_delay_sec REAL NOT NULL,
                        sequence_completion_rate REAL NOT NULL,
                        scenario_results_json TEXT NOT NULL
                    )
                """)
                conn.commit()
        except Exception as e:
            log.warning(f"Error initializing correlation_validation_history: {e}")

    def get_predefined_scenarios(self) -> List[ValidationScenario]:
        """Define the 8 mandatory controlled synthetic validation scenarios."""
        return [
            # 1. Valid Sequential Activity
            ValidationScenario(
                scenario_id="SCENARIO_1_VALID_SEQUENTIAL",
                name="Valid Sequential Activity (CAM_01 ➔ CAM_02 ➔ CAM_03)",
                description="Movement occurs sequentially across adjacent sectors within expected transit time windows (10s between hops).",
                category="POSITIVE",
                expected_status=SequenceStatus.COMPLETED_SEQUENCE.value,
                expected_detection=True,
                diagnostic_category=DiagnosticLabel.NORMAL_CORRELATION,
                camera_sequence=["CAM_01", "CAM_02", "CAM_03"],
                time_deltas=[0.0, 10.0, 20.0],
                motion_energies=[25.0, 26.0, 24.0],
                robust_z_scores=[2.5, 2.6, 2.4],
            ),
            # 2. Simultaneous Activity
            ValidationScenario(
                scenario_id="SCENARIO_2_SIMULTANEOUS_ACTIVITY",
                name="Simultaneous Activity (CAM_01 & CAM_02)",
                description="Multiple cameras activate simultaneously (<0.5s delta), violating minimum physical transit time constraints.",
                category="NEGATIVE",
                expected_status=SequenceStatus.INCOMPLETE_SEQUENCE.value,
                expected_detection=False,
                diagnostic_category=DiagnosticLabel.SIMULTANEOUS_ACTIVITY,
                camera_sequence=["CAM_01", "CAM_02"],
                time_deltas=[0.0, 0.4],
                motion_energies=[20.0, 22.0],
                robust_z_scores=[2.2, 2.4],
            ),
            # 3. Delayed Activity
            ValidationScenario(
                scenario_id="SCENARIO_3_DELAYED_ACTIVITY",
                name="Delayed Activity Outside Transit Window",
                description="Activity on target camera occurs 85s after source, exceeding the maximum transit window and tolerance.",
                category="NEGATIVE",
                expected_status=SequenceStatus.EXPIRED_SEQUENCE.value,
                expected_detection=False,
                diagnostic_category=DiagnosticLabel.TEMPORAL_MISMATCH,
                camera_sequence=["CAM_01", "CAM_02"],
                time_deltas=[0.0, 85.0],
                motion_energies=[25.0, 25.0],
                robust_z_scores=[2.5, 2.5],
            ),
            # 4. Isolated Activity
            ValidationScenario(
                scenario_id="SCENARIO_4_ISOLATED_ACTIVITY",
                name="Isolated Single-Camera Movement",
                description="Movement detected exclusively on CAM_01 without subsequent activation across any adjacent sector.",
                category="NEGATIVE",
                expected_status=SequenceStatus.EXPIRED_SEQUENCE.value,
                expected_detection=False,
                diagnostic_category=DiagnosticLabel.INCOMPLETE_SEQUENCE,
                camera_sequence=["CAM_01"],
                time_deltas=[0.0],
                motion_energies=[30.0],
                robust_z_scores=[3.1],
            ),
            # 5. Repeated Activity
            ValidationScenario(
                scenario_id="SCENARIO_5_REPEATED_ACTIVITY",
                name="Repeated Burst on Single Camera",
                description="Multiple repeated motion bursts on CAM_01 within 30s. Deduplication suppression should prevent duplicate candidate sequence generation.",
                category="NEGATIVE",
                expected_status=SequenceStatus.EXPIRED_SEQUENCE.value,
                expected_detection=False,
                diagnostic_category=DiagnosticLabel.DUPLICATE_SEQUENCE,
                camera_sequence=["CAM_01", "CAM_01"],
                time_deltas=[0.0, 6.0],
                motion_energies=[28.0, 30.0],
                robust_z_scores=[2.9, 3.2],
            ),
            # 6. Reverse Sequence
            ValidationScenario(
                scenario_id="SCENARIO_6_REVERSE_SEQUENCE",
                name="Reverse Traversal Against Directed Topology",
                description="Activity occurs in reverse order (CAM_03 ➔ CAM_02 ➔ CAM_01) along unidirectional perimeter edges.",
                category="NEGATIVE",
                expected_status=SequenceStatus.EXPIRED_SEQUENCE.value,
                expected_detection=False,
                diagnostic_category=DiagnosticLabel.WEAK_TOPOLOGY_RELATIONSHIP,
                camera_sequence=["CAM_03", "CAM_02", "CAM_01"],
                time_deltas=[0.0, 10.0, 20.0],
                motion_energies=[25.0, 25.0, 25.0],
                robust_z_scores=[2.5, 2.5, 2.5],
            ),
            # 7. Unrelated Activity
            ValidationScenario(
                scenario_id="SCENARIO_7_UNRELATED_ACTIVITY",
                name="Unrelated Activity Across Disconnected Sectors",
                description="CAM_01 and disconnected CAM_08 activate with large time disparity (150s) with no spatial link.",
                category="NEGATIVE",
                expected_status=SequenceStatus.EXPIRED_SEQUENCE.value,
                expected_detection=False,
                diagnostic_category=DiagnosticLabel.WEAK_TOPOLOGY_RELATIONSHIP,
                camera_sequence=["CAM_01", "CAM_08"],
                time_deltas=[0.0, 150.0],
                motion_energies=[20.0, 22.0],
                robust_z_scores=[2.1, 2.2],
            ),
            # 8. Incomplete Sequence
            ValidationScenario(
                scenario_id="SCENARIO_8_INCOMPLETE_SEQUENCE",
                name="Incomplete Handover Waiting for Successor",
                description="Activity begins on CAM_01 but successor CAM_02 never activates before the monitoring timeout.",
                category="NEGATIVE",
                expected_status=SequenceStatus.EXPIRED_SEQUENCE.value,
                expected_detection=False,
                diagnostic_category=DiagnosticLabel.INCOMPLETE_SEQUENCE,
                camera_sequence=["CAM_01"],
                time_deltas=[0.0],
                motion_energies=[18.0],
                robust_z_scores=[2.0],
            ),
        ]

    def run_validation_suite(
        self,
        calibration_config: Optional[CorrelationCalibrationConfig] = None,
    ) -> Dict[str, Any]:
        """
        Execute all 8 synthetic validation scenarios in an isolated in-memory environment,
        calculate complete classification metrics, and record historical telemetry.
        """
        cfg = calibration_config or CorrelationCalibrationConfig()
        scenarios = self.get_predefined_scenarios()

        scenario_results: List[Dict[str, Any]] = []
        tp = 0
        fp = 0
        tn = 0
        fn = 0
        detection_delays: List[float] = []
        completed_count = 0
        total_positive = 0

        run_id = f"VAL_RUN_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6].upper()}"
        start_time_iso = datetime.datetime.now().isoformat()

        # Run each scenario in an isolated topology and correlation engine instance
        for sc in scenarios:
            with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
                temp_db = tf.name
            try:
                # Setup isolated test database and engine
                topo_mgr = CameraTopologyManager(db_path=temp_db)
                evt_mgr = CorrelationEventManager(db_path=temp_db)
                diag_engine = CorrelationDiagnosticEngine(topology_manager=topo_mgr)
                engine = CrossCameraCorrelationEngine(
                    topology_manager=topo_mgr,
                    event_manager=evt_mgr,
                    matching_window_seconds=cfg.temporal_matching_window,
                )

                # Ensure default unidirectional edges exist: CAM_01 -> CAM_02 -> CAM_03 -> CAM_04
                topo_mgr.add_relationship("CAM_01", "CAM_02", min_travel_time_sec=2.0, max_travel_time_sec=30.0, confidence=0.90)
                topo_mgr.add_relationship("CAM_02", "CAM_03", min_travel_time_sec=2.0, max_travel_time_sec=30.0, confidence=0.90)
                topo_mgr.add_relationship("CAM_03", "CAM_04", min_travel_time_sec=2.0, max_travel_time_sec=30.0, confidence=0.90)

                # Special case for simultaneous scenario: configure edge with min_travel_time = 5.0
                if sc.scenario_id == "SCENARIO_2_SIMULTANEOUS_ACTIVITY":
                    topo_mgr.add_relationship("CAM_01", "CAM_02", min_travel_time_sec=5.0, max_travel_time_sec=30.0, confidence=0.90)

                t0 = 1000.0  # Synthetic base epoch
                seq_detected = False
                final_status = "NONE"
                detection_delay = 0.0
                diag_result = None

                # Execute simulation steps
                for i, cam in enumerate(sc.camera_sequence):
                    dt = sc.time_deltas[i]
                    sim_epoch = t0 + dt
                    e_val = sc.motion_energies[i]
                    z_val = sc.robust_z_scores[i]

                    # Update camera telemetry
                    engine.update_camera_activity(
                        camera_id=cam,
                        motion_energy=e_val,
                        intensity="Moderate",
                        trend="INCREASING",
                        duration=5.0,
                        robust_z=z_val,
                        anomaly_level="LOW_DEVIATION",
                        temporal_state="SUSTAINED_DEVIATION",
                        epoch=sim_epoch,
                    )

                    # Check pairwise diagnostic on hop
                    if i > 0:
                        prev_cam = sc.camera_sequence[i - 1]
                        prev_state = engine._camera_activity_state.get(prev_cam, {})
                        curr_state = engine._camera_activity_state.get(cam, {})
                        diag_result = diag_engine.diagnose_pairwise(
                            prev_cam, cam, prev_state, curr_state,
                            matching_window_seconds=cfg.temporal_matching_window
                        )

                    # Evaluate engine at current time
                    evts = engine.evaluate_correlations(now_epoch=sim_epoch)

                # Advance time to allow expiration if expected
                if sc.expected_status == SequenceStatus.EXPIRED_SEQUENCE.value:
                    exp_epoch = t0 + max(sc.time_deltas, default=0.0) + cfg.sequence_expiration_timeout + 35.0
                    evts_after = engine.evaluate_correlations(now_epoch=exp_epoch)

                # Gather final events
                all_events = evt_mgr.list_events()

                # Find matching sequence
                matching_evt = None
                if all_events:
                    # Prefer completed or longest sequence
                    matching_evt = next((e for e in all_events if e["sequence_status"] == SequenceStatus.COMPLETED_SEQUENCE.value), all_events[0])
                    final_status = matching_evt["sequence_status"]
                    score = matching_evt.get("correlation_score", 0.0)
                    if len(matching_evt.get("camera_sequence", [])) >= cfg.min_sequence_length and score >= cfg.correlation_confidence_threshold:
                        if matching_evt["sequence_status"] in (SequenceStatus.COMPLETED_SEQUENCE.value, SequenceStatus.POSSIBLE_SEQUENCE.value):
                            seq_detected = True
                            detection_delay = matching_evt.get("duration_seconds", 10.0)

                # Compare actual vs expected
                passed = (seq_detected == sc.expected_detection)
                if sc.category == "POSITIVE":
                    total_positive += 1
                    if seq_detected:
                        tp += 1
                        detection_delays.append(detection_delay)
                        if final_status == SequenceStatus.COMPLETED_SEQUENCE.value:
                            completed_count += 1
                    else:
                        fn += 1
                else:
                    if seq_detected:
                        fp += 1
                    else:
                        tn += 1

                classification = "TP" if (sc.category == "POSITIVE" and seq_detected) else \
                                 "FN" if (sc.category == "POSITIVE" and not seq_detected) else \
                                 "FP" if (sc.category == "NEGATIVE" and seq_detected) else "TN"

                scenario_results.append({
                    "scenario_id": sc.scenario_id,
                    "name": sc.name,
                    "description": sc.description,
                    "category": sc.category,
                    "expected_detection": sc.expected_detection,
                    "actual_detection": seq_detected,
                    "expected_status": sc.expected_status,
                    "actual_status": final_status,
                    "expected_outcome": "CORRELATED_SEQUENCE" if sc.expected_detection else "NO_CORRELATION",
                    "actual_outcome": "CORRELATED_SEQUENCE" if seq_detected else "NO_CORRELATION",
                    "status": "PASSED" if passed else "FAILED",
                    "classification": classification,
                    "passed": passed,
                    "detection_delay_sec": round(detection_delay, 1),
                    "detection_delay_seconds": round(detection_delay, 1),
                    "diagnostic_label": diag_result["diagnostic_label"] if diag_result else sc.diagnostic_category,
                    "diagnostic_explanation": diag_result["explanation"] if diag_result else "Scenario validated cleanly.",
                })
            finally:
                if os.path.exists(temp_db):
                    try:
                        os.remove(temp_db)
                    except Exception:
                        pass


        # Calculate metrics with safe division handling
        metrics = self._compute_metrics(
            tp=tp, fp=fp, tn=tn, fn=fn,
            delays=detection_delays,
            completed_seqs=completed_count,
            total_valid_seqs=total_positive,
        )

        total_scenarios = len(scenarios)
        passed_scenarios = sum(1 for r in scenario_results if r["passed"])
        failed_scenarios = total_scenarios - passed_scenarios

        summary = {
            "run_id": run_id,
            "timestamp": start_time_iso,
            "is_synthetic": True,
            "scientific_disclaimer": "Synthetic validation measures algorithm correctness against controlled reference scenarios. It does NOT represent real-world surveillance accuracy.",
            "total_scenarios": total_scenarios,
            "passed_scenarios": passed_scenarios,
            "failed_scenarios": failed_scenarios,
            "confusion_matrix": {
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
            },
            "metrics": metrics,
            "scenario_results": scenario_results,
        }

        with self._lock:
            self._history.appendleft(summary)

        self._persist_run(summary)
        return summary

    @staticmethod
    def _compute_metrics(
        tp: int, fp: int, tn: int, fn: int,
        delays: Optional[List[float]] = None,
        completed_seqs: int = 0,
        total_valid_seqs: int = 0,
    ) -> Dict[str, Any]:
        delays = delays or []
        denom_precision = tp + fp
        precision = round(float(tp) / float(denom_precision), 4) if denom_precision > 0 else 0.0

        denom_recall = tp + fn
        recall = round(float(tp) / float(denom_recall), 4) if denom_recall > 0 else 0.0

        f1_num = 2.0 * precision * recall
        f1_denom = precision + recall
        f1_score = round(f1_num / f1_denom, 4) if f1_denom > 0 else 0.0

        denom_fpr = fp + tn
        fpr = round(float(fp) / float(denom_fpr), 4) if denom_fpr > 0 else 0.0

        seq_detection_rate = round(float(tp) / float(total_valid_seqs), 4) if total_valid_seqs > 0 else 0.0
        avg_delay = round(sum(delays) / len(delays), 1) if delays else 0.0
        completion_rate = round(float(completed_seqs) / float(total_valid_seqs), 4) if total_valid_seqs > 0 else 0.0

        return {
            "precision": precision,
            "precision_details": {"tp": tp, "fp": fp, "denominator": denom_precision},
            "recall": recall,
            "recall_details": {"tp": tp, "fn": fn, "denominator": denom_recall},
            "f1_score": f1_score,
            "false_positive_rate": fpr,
            "fpr_details": {"fp": fp, "tn": tn, "denominator": denom_fpr},
            "sequence_detection_rate": seq_detection_rate,
            "average_detection_delay_sec": avg_delay,
            "sequence_completion_rate": completion_rate,
        }

    def _persist_run(self, summary: Dict[str, Any]) -> None:
        try:
            cm = summary["confusion_matrix"]
            m = summary["metrics"]
            with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO correlation_validation_history (
                        run_id, run_timestamp, total_scenarios, passed_scenarios,
                        failed_scenarios, tp, fp, tn, fn, precision, recall,
                        f1_score, false_positive_rate, sequence_detection_rate,
                        average_detection_delay_sec, sequence_completion_rate,
                        scenario_results_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    summary["run_id"],
                    summary["timestamp"],
                    summary["total_scenarios"],
                    summary["passed_scenarios"],
                    summary["failed_scenarios"],
                    cm["tp"], cm["fp"], cm["tn"], cm["fn"],
                    m["precision"], m["recall"], m["f1_score"],
                    m["false_positive_rate"], m["sequence_detection_rate"],
                    m["average_detection_delay_sec"], m["sequence_completion_rate"],
                    json.dumps(summary["scenario_results"]),
                ))
                conn.commit()
        except Exception as e:
            log.error(f"Failed to persist validation run to DB: {e}")

    def get_latest_results(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._history:
                return self._history[0]
        # Fallback to query latest from DB
        try:
            with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                conn.row_factory = sqlite3.Row
                cur = conn.cursor()
                cur.execute("SELECT * FROM correlation_validation_history ORDER BY run_timestamp DESC LIMIT 1")
                row = cur.fetchone()
                if row:
                    scenarios = json.loads(row["scenario_results_json"])
                    for s in scenarios:
                        if "status" not in s:
                            s["status"] = "PASSED" if s.get("passed", True) else "FAILED"
                        if "classification" not in s:
                            s["classification"] = "TP" if s.get("category") == "POSITIVE" else "TN"
                        if "expected_outcome" not in s:
                            s["expected_outcome"] = "CORRELATED_SEQUENCE" if s.get("expected_detection") else "NO_CORRELATION"
                        if "actual_outcome" not in s:
                            s["actual_outcome"] = "CORRELATED_SEQUENCE" if s.get("actual_detection") else "NO_CORRELATION"
                    return {
                        "run_id": row["run_id"],
                        "timestamp": row["run_timestamp"],
                        "is_synthetic": True,
                        "total_scenarios": row["total_scenarios"],
                        "passed_scenarios": row["passed_scenarios"],
                        "failed_scenarios": row["failed_scenarios"],
                        "confusion_matrix": {
                            "tp": row["tp"],
                            "fp": row["fp"],
                            "tn": row["tn"],
                            "fn": row["fn"],
                        },
                        "metrics": {
                            "precision": row["precision"],
                            "recall": row["recall"],
                            "f1_score": row["f1_score"],
                            "false_positive_rate": row["false_positive_rate"],
                            "sequence_detection_rate": row["sequence_detection_rate"],
                            "average_detection_delay_sec": row["average_detection_delay_sec"],
                            "sequence_completion_rate": row["sequence_completion_rate"],
                        },
                        "scenario_results": scenarios,
                    }
        except Exception:
            pass
        return None

    def get_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        history_list = []
        try:
            with sqlite3.connect(self.db_path, timeout=5.0) as conn:
                conn.row_factory = sqlite3.Row
                cur = conn.cursor()
                cur.execute("SELECT * FROM correlation_validation_history ORDER BY run_timestamp DESC LIMIT ?", (limit,))
                for row in cur.fetchall():
                    history_list.append({
                        "run_id": row["run_id"],
                        "timestamp": row["run_timestamp"],
                        "total_scenarios": row["total_scenarios"],
                        "passed_scenarios": row["passed_scenarios"],
                        "failed_scenarios": row["failed_scenarios"],
                        "f1_score": row["f1_score"],
                        "precision": row["precision"],
                        "recall": row["recall"],
                    })
        except Exception:
            pass

        if not history_list:
            with self._lock:
                for item in list(self._history)[:limit]:
                    history_list.append({
                        "run_id": item["run_id"],
                        "timestamp": item["timestamp"],
                        "total_scenarios": item["total_scenarios"],
                        "passed_scenarios": item["passed_scenarios"],
                        "failed_scenarios": item["failed_scenarios"],
                        "f1_score": item["metrics"]["f1_score"],
                        "precision": item["metrics"]["precision"],
                        "recall": item["metrics"]["recall"],
                    })
        return history_list

