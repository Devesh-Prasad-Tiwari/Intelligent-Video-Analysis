"""
api/environmental_robustness.py
===============================
Stage 12.3.6: Environmental Robustness Evaluation Engine & Diagnostics

Evaluates the multi-stage analytics pipeline under controlled environmental conditions:
  - Video Frames -> Motion Detection -> Motion Energy -> Temporal Activity ->
    Adaptive Baseline -> Anomaly Detection -> Cross-Camera Correlation

Key Capabilities:
  1. EnvironmentalDiagnosticsEngine: Evaluates frame telemetry and provides operator
     diagnostic indicators (POSSIBLE_LIGHTING_DISTURBANCE, CAMERA_VIBRATION, etc.).
  2. CameraHealthClassifier: Standardizes camera health states (HEALTHY, DEGRADED, STALLED,
     RECONNECTING, DISCONNECTED).
  3. BaselineRecoveryAnalyzer: Measures baseline adaptation duration, maximum deviation,
     and recovery time back to normal range.
  4. EnvironmentalRobustnessEngine: Benchmarks all 10 environmental scenarios in an isolated
     pipeline environment, measuring false positives, recovery times, and latencies.
  5. SQLite Persistence: Stores robustness evaluation runs and scenario results.
"""

from __future__ import annotations

import collections
import dataclasses
import datetime
import enum
import json
import logging
import math
import os
import sqlite3
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from api.environmental_scenarios import (
    EnvironmentalScenarioConfig,
    EnvironmentalScenarioGenerator,
    EnvironmentalScenarioType,
    get_default_scenario_configs,
)
from api.motion_energy import MotionEnergyCalculator
from api.motion_baseline import CameraBaselineTracker
from api.motion_anomaly import MotionAnomalyDetector, AnomalyLevel, TemporalState
from api.anomaly_events import AnomalyEventManager

log = logging.getLogger("sih26187.environmental_robustness")


# ─────────────────────────────────────────────────────────────────────────────
# Phase 6: Environmental Diagnostic Indicators
# ─────────────────────────────────────────────────────────────────────────────

class EnvironmentalDiagnosticCode(str):
    POSSIBLE_LIGHTING_DISTURBANCE = "POSSIBLE_LIGHTING_DISTURBANCE"
    POSSIBLE_CAMERA_VIBRATION = "POSSIBLE_CAMERA_VIBRATION"
    BACKGROUND_MOTION = "BACKGROUND_MOTION"
    LOW_LIGHT_DEGRADATION = "LOW_LIGHT_DEGRADATION"
    FRAME_DELIVERY_DELAY = "FRAME_DELIVERY_DELAY"
    FEED_INTERRUPTION = "FEED_INTERRUPTION"
    EXCESSIVE_MOTION_NOISE = "EXCESSIVE_MOTION_NOISE"
    BASELINE_ADAPTATION = "BASELINE_ADAPTATION"
    NORMAL_OPERATION = "NORMAL_OPERATION"


class EnvironmentalDiagnosticsEngine:
    """
    Evaluates frame telemetry, contours, luminance, and temporal energy metrics
    to produce operator diagnostic indicators.
    NOTE: These are diagnostic indicators to assist human operators, NOT definitive
    meteorological or environmental classifications.
    """

    @classmethod
    def diagnose_frame(
        cls,
        frame: np.ndarray,
        motion_result: Dict[str, Any],
        energy_result: Dict[str, Any],
        time_since_last_frame_sec: float = 0.04,
        is_frame_frozen: bool = False,
        ema_deviation: float = 0.0,
    ) -> Dict[str, Any]:
        """Evaluates single-frame telemetry and returns diagnostic explanation."""
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if len(frame.shape) == 3 else frame

        mean_luminance = float(np.mean(gray))
        lum_std = float(np.std(gray))

        coverage = float(energy_result.get("spatial_coverage", 0.0))
        contours_count = int(motion_result.get("contours_count", 0))
        bounding_boxes = motion_result.get("bounding_boxes", [])
        motion_energy = float(energy_result.get("motion_energy", 0.0))

        # 1. Feed Interruption / Delay
        if is_frame_frozen or time_since_last_frame_sec > 3.5:
            return {
                "code": EnvironmentalDiagnosticCode.FEED_INTERRUPTION,
                "label": "Feed Interruption Detected",
                "severity": "HIGH",
                "explanation": f"Stream delivery stalled: no new frame data received for {time_since_last_frame_sec:.1f}s.",
                "recommendation": "Check RTSP network link or camera power supply.",
            }

        if time_since_last_frame_sec > 1.5:
            return {
                "code": EnvironmentalDiagnosticCode.FRAME_DELIVERY_DELAY,
                "label": "Frame Delivery Delay",
                "severity": "MODERATE",
                "explanation": f"Frame ingestion latency elevated ({time_since_last_frame_sec:.2f}s delivery delta).",
                "recommendation": "Inspect network bandwidth or RTSP buffer configuration.",
            }

        # 2. Lighting Disturbance (Sudden widespread spatial coverage)
        if coverage > 55.0 and contours_count <= 4:
            return {
                "code": EnvironmentalDiagnosticCode.POSSIBLE_LIGHTING_DISTURBANCE,
                "label": "Possible Lighting Disturbance",
                "severity": "MODERATE",
                "explanation": f"Widespread global luminance shift ({coverage:.1f}% spatial coverage across whole frame).",
                "recommendation": "Check for cloud shadows, spotlight activation, or dusk/dawn transition.",
            }

        # 3. Low-Light Noise Degradation
        if mean_luminance < 40.0 and lum_std < 18.0 and motion_energy > 5.0 and contours_count > 15:
            return {
                "code": EnvironmentalDiagnosticCode.LOW_LIGHT_DEGRADATION,
                "label": "Low-Light Noise Degradation",
                "severity": "MODERATE",
                "explanation": f"Low scene luminance ({mean_luminance:.1f}) with high sensor grain generating false motion contours.",
                "recommendation": "Activate infrared illuminator or adjust camera night mode gain.",
            }

        # 4. Excessive Motion Noise / Precipitation Streaks
        if contours_count > 35 and coverage < 25.0:
            return {
                "code": EnvironmentalDiagnosticCode.EXCESSIVE_MOTION_NOISE,
                "label": "Excessive Motion Noise",
                "severity": "LOW",
                "explanation": f"High count of tiny dispersed contours ({contours_count} micro-regions).",
                "recommendation": "Likely rain, insect swarm, or atmospheric disturbance near lens.",
            }

        # 5. Camera Vibration (Multiple elongated horizontal/vertical edge contours)
        if contours_count >= 8 and motion_energy > 20.0:
            # Check contour aspect ratios for structural vibration along edges
            vibrating_edges = 0
            for box in bounding_boxes:
                bw, bh = box[2], box[3]
                aspect = max(bw, bh) / max(1, min(bw, bh))
                if aspect > 4.0:
                    vibrating_edges += 1
            if vibrating_edges >= 3:
                return {
                    "code": EnvironmentalDiagnosticCode.POSSIBLE_CAMERA_VIBRATION,
                    "label": "Possible Camera Vibration",
                    "severity": "MODERATE",
                    "explanation": f"Contour geometry aligns with structural lines ({vibrating_edges} high-aspect edge shifts).",
                    "recommendation": "Inspect camera pole mounting rigidity and wind dampeners.",
                }

        # 6. Baseline Adaptation in Progress
        if abs(ema_deviation) > 15.0:
            return {
                "code": EnvironmentalDiagnosticCode.BASELINE_ADAPTATION,
                "label": "Baseline Adapting to Environmental Shift",
                "severity": "LOW",
                "explanation": f"Statistical baseline is actively learning new ambient motion level (delta={ema_deviation:.1f}).",
                "recommendation": "Allow 15-30 seconds for baseline tracker to stabilize.",
            }

        # 7. Normal Operation
        return {
            "code": EnvironmentalDiagnosticCode.NORMAL_OPERATION,
            "label": "Normal Operating Conditions",
            "severity": "NONE",
            "explanation": "Frame metrics within calibrated operational boundaries.",
            "recommendation": "No environmental compensation required.",
        }

    @classmethod
    def diagnose_frame_conditions(
        cls,
        motion_energy: float = 0.0,
        contours_count: int = 0,
        bounding_boxes: Optional[List[Any]] = None,
        spatial_coverage: float = 0.0,
        mean_intensity: Optional[float] = None,
        ema_deviation: float = 0.0,
        time_since_last_frame: Optional[float] = None,
        is_frame_frozen: bool = False,
    ) -> Dict[str, Any]:
        """Convenience telemetry-based diagnostic evaluator when raw frame is optional."""
        boxes = bounding_boxes or []
        time_since = float(time_since_last_frame) if time_since_last_frame is not None else 0.04

        # 1. Feed Interruption / Delay
        if is_frame_frozen or time_since > 3.5:
            return {
                "code": EnvironmentalDiagnosticCode.FEED_INTERRUPTION,
                "label": "Feed Interruption Detected",
                "severity": "HIGH",
                "explanation": f"Stream delivery stalled: no new frame data received for {time_since:.1f}s.",
                "recommendation": "Check RTSP network link or camera power supply.",
            }

        if time_since > 1.5:
            return {
                "code": EnvironmentalDiagnosticCode.FRAME_DELIVERY_DELAY,
                "label": "Frame Delivery Delay",
                "severity": "MODERATE",
                "explanation": f"Frame ingestion latency elevated ({time_since:.2f}s delivery delta).",
                "recommendation": "Inspect network bandwidth or RTSP buffer configuration.",
            }

        # 2. Lighting Disturbance
        if (spatial_coverage > 55.0 and contours_count <= 4) or (mean_intensity is not None and mean_intensity > 200.0 and motion_energy > 50.0):
            return {
                "code": EnvironmentalDiagnosticCode.POSSIBLE_LIGHTING_DISTURBANCE,
                "label": "Possible Lighting Disturbance",
                "severity": "HIGH" if (mean_intensity and mean_intensity > 200.0) else "MODERATE",
                "explanation": "Widespread global luminance shift detected across monitored sector.",
                "recommendation": "Check for cloud shadows, spotlight activation, or dusk/dawn transition.",
            }

        # 3. Low-Light Noise Degradation
        if mean_intensity is not None and mean_intensity < 25.0:
            return {
                "code": EnvironmentalDiagnosticCode.LOW_LIGHT_DEGRADATION,
                "label": "Low-Light Noise Degradation",
                "severity": "LOW",
                "explanation": f"Low scene luminance ({mean_intensity:.1f}) with high sensor grain generating false motion contours.",
                "recommendation": "Activate infrared illuminator or adjust camera night mode gain.",
            }

        # 4. Excessive Motion Noise
        if contours_count > 35 and spatial_coverage < 25.0:
            return {
                "code": EnvironmentalDiagnosticCode.EXCESSIVE_MOTION_NOISE,
                "label": "Excessive Motion Noise",
                "severity": "LOW",
                "explanation": f"High count of tiny dispersed contours ({contours_count} micro-regions).",
                "recommendation": "Likely rain, insect swarm, or atmospheric disturbance near lens.",
            }

        # 5. Camera Vibration
        if contours_count >= 8 and motion_energy > 20.0:
            vibrating_edges = 0
            for box in boxes:
                if len(box) >= 4:
                    bw, bh = box[2], box[3]
                    aspect = max(bw, bh) / max(1, min(bw, bh))
                    if aspect > 4.0:
                        vibrating_edges += 1
            if vibrating_edges >= 3:
                return {
                    "code": EnvironmentalDiagnosticCode.POSSIBLE_CAMERA_VIBRATION,
                    "label": "Possible Camera Vibration",
                    "severity": "MODERATE",
                    "explanation": f"Contour geometry aligns with structural lines ({vibrating_edges} high-aspect edge shifts).",
                    "recommendation": "Inspect camera pole mounting rigidity and wind dampeners.",
                }

        # 6. Baseline Adaptation in Progress
        if abs(ema_deviation) > 15.0:
            return {
                "code": EnvironmentalDiagnosticCode.BASELINE_ADAPTATION,
                "label": "Baseline Adapting to Environmental Shift",
                "severity": "LOW",
                "explanation": f"Statistical baseline is actively learning new ambient motion level (delta={ema_deviation:.1f}).",
                "recommendation": "Allow 15-30 seconds for baseline tracker to stabilize.",
            }

        # 7. Normal Operation
        return {
            "code": EnvironmentalDiagnosticCode.NORMAL_OPERATION,
            "label": "Normal Operating Conditions",
            "severity": "NONE",
            "explanation": "Frame metrics within calibrated operational boundaries.",
            "recommendation": "No environmental compensation required.",
        }


# ─────────────────────────────────────────────────────────────────────────────
# Phase 5: Standardized Camera Health States
# ─────────────────────────────────────────────────────────────────────────────

class CameraHealthState(str, enum.Enum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    STALLED = "STALLED"
    RECONNECTING = "RECONNECTING"
    DISCONNECTED = "DISCONNECTED"


class CameraHealthClassifier:
    """Classifies camera health into standardized operational states based on worker telemetry."""

    @classmethod
    def classify_worker_health(cls, health_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Maps worker health telemetry to standardized operational state:
        HEALTHY, DEGRADED, STALLED, RECONNECTING, DISCONNECTED.
        """
        conn_state = str(health_dict.get("connection_state", "DISCONNECTED")).upper()
        ingestion = str(health_dict.get("frame_ingestion_state", "idle")).lower()
        fps = float(health_dict.get("current_fps", 0.0))
        thread_state = str(health_dict.get("worker_thread_state", "stopped")).lower()

        if conn_state == "DISCONNECTED" or thread_state == "stopped":
            state = CameraHealthState.DISCONNECTED
            detail = "Camera disconnected or in standby."
            is_usable = False

        elif conn_state == "CONNECTING" or ingestion == "connecting":
            state = CameraHealthState.RECONNECTING
            detail = "Camera stream connecting or reconnecting."
            is_usable = False

        elif ingestion == "stalled" or thread_state == "terminated":
            state = CameraHealthState.STALLED
            detail = "Frame ingestion stalled; no frame packets received."
            is_usable = False

        elif fps < 10.0 or ingestion == "waiting_first_frame":
            state = CameraHealthState.DEGRADED
            detail = f"Low frame rate ({fps:.1f} fps) or delivery jitter."
            is_usable = True

        else:
            state = CameraHealthState.HEALTHY
            detail = f"Active frame streaming at {fps:.1f} fps."
            is_usable = True

        return {
            "camera_id": health_dict.get("camera_id", "UNKNOWN"),
            "health_state": state.value,
            "state": state.value,
            "is_usable": is_usable,
            "current_fps": fps,
            "ingestion_state": ingestion,
            "detail": detail,
            "last_evaluated": datetime.datetime.now().isoformat(),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Phase 4: Baseline Recovery Analyzer
# ─────────────────────────────────────────────────────────────────────────────

@dataclasses.dataclass
class BaselineRecoveryResult:
    """Summary of adaptive baseline performance during and after perturbation."""
    scenario_type: str
    baseline_adaptation_duration_sec: float
    maximum_baseline_deviation: float
    total_anomalies_generated: int
    persistent_false_anomalies: int
    time_to_normal_classification_sec: float
    pre_perturbation_baseline: float
    peak_perturbation_baseline: float
    post_recovery_baseline: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario_type": self.scenario_type,
            "baseline_adaptation_duration_sec": round(self.baseline_adaptation_duration_sec, 2),
            "maximum_baseline_deviation": round(self.maximum_baseline_deviation, 2),
            "total_anomalies_generated": int(self.total_anomalies_generated),
            "persistent_false_anomalies": int(self.persistent_false_anomalies),
            "time_to_normal_classification_sec": round(self.time_to_normal_classification_sec, 2),
            "pre_perturbation_baseline": round(self.pre_perturbation_baseline, 2),
            "peak_perturbation_baseline": round(self.peak_perturbation_baseline, 2),
            "post_recovery_baseline": round(self.post_recovery_baseline, 2),
        }


class BaselineRecoveryAnalyzer:
    """Evaluates adaptive baseline recovery kinetics and stability."""

    @classmethod
    def analyze_recovery(
        cls,
        scenario_type: str,
        pre_baseline: float,
        peak_baseline: float,
        post_baseline: float,
        adaptation_duration_sec: float,
        max_deviation: float,
        anomalies_count: int,
        false_anomalies: int,
        recovery_time_sec: float,
    ) -> BaselineRecoveryResult:
        return BaselineRecoveryResult(
            scenario_type=scenario_type,
            baseline_adaptation_duration_sec=adaptation_duration_sec,
            maximum_baseline_deviation=max_deviation,
            total_anomalies_generated=anomalies_count,
            persistent_false_anomalies=false_anomalies,
            time_to_normal_classification_sec=recovery_time_sec,
            pre_perturbation_baseline=pre_baseline,
            peak_perturbation_baseline=peak_baseline,
            post_recovery_baseline=post_baseline,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 & 3: Environmental Robustness Evaluation Engine
# ─────────────────────────────────────────────────────────────────────────────

class EnvironmentalRobustnessEngine:
    """
    Executes controlled environmental scenario evaluations on isolated pipeline instances,
    computes exact robustness metrics, evaluates baseline adaptation & recovery,
    and logs run history in SQLite.
    """

    def __init__(self, camera_manager: Any, db_path: str = "data/reviews.db"):
        self.camera_manager = camera_manager
        self.db_path = db_path
        self._mem_conn: Optional[sqlite3.Connection] = None
        self._history: Deque[Dict[str, Any]] = collections.deque(maxlen=30)
        self._lock = threading.Lock()
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        if self.db_path == ":memory:":
            if self._mem_conn is None:
                self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
            return self._mem_conn
        return sqlite3.connect(self.db_path, timeout=5.0)

    def _init_db(self) -> None:
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS environmental_robustness_runs (
                        run_id TEXT PRIMARY KEY,
                        run_timestamp TEXT NOT NULL,
                        total_scenarios INTEGER NOT NULL,
                        passed_scenarios INTEGER NOT NULL,
                        failed_scenarios INTEGER NOT NULL,
                        overall_false_motion_rate REAL NOT NULL,
                        overall_false_anomaly_rate REAL NOT NULL,
                        avg_baseline_recovery_sec REAL NOT NULL,
                        avg_processing_latency_ms REAL NOT NULL,
                        results_json TEXT NOT NULL
                    )
                """)
                conn.commit()
        except Exception as e:
            log.warning(f"Error initializing environmental_robustness_runs table: {e}")

    def evaluate_scenario(
        self,
        config: EnvironmentalScenarioConfig,
        base_frames: Optional[List[np.ndarray]] = None,
        fps: float = 25.0,
    ) -> Dict[str, Any]:
        """
        Runs an isolated end-to-end analytics pipeline on a single environmental scenario.
        Evaluates motion detection, energy calculation, baseline adaptation, and anomaly recovery.
        """
        t0 = time.time()
        num_frames = config.duration_frames

        # Generate base synthetic frames if not provided
        if base_frames is None or len(base_frames) < num_frames:
            base_frames = EnvironmentalScenarioGenerator.create_synthetic_surveillance_scene(
                width=640,
                height=360,
                num_frames=num_frames,
                add_true_target=config.has_injected_true_activity,
                seed=config.seed,
            )

        # Isolated pipeline components
        from api.motion_detector import MotionDetector
        detector = MotionDetector(diff_threshold=25, min_contour_area=150.0)
        baseline_tracker = CameraBaselineTracker(camera_id="ROBUSTNESS_CAM", alpha=0.08, min_ready_samples=15)
        anomaly_detector = MotionAnomalyDetector(camera_id="ROBUSTNESS_CAM", min_sustained_samples=3)

        frame_latencies_ms: List[float] = []
        motion_detections = 0
        false_motion_detections = 0
        anomalies_detected = 0
        false_anomalies = 0

        pre_baseline = 0.0
        peak_baseline = 0.0
        max_dev = 0.0
        recovery_start_frame = config.perturbation_start + config.perturbation_duration
        recovered_frame: Optional[int] = None
        last_frame = None

        tp = 0
        fp = 0
        tn = 0
        fn = 0

        for idx in range(min(num_frames, len(base_frames))):
            raw_f = base_frames[idx]
            t_f0 = time.time()

            # Apply perturbation
            perturbed_f, meta = EnvironmentalScenarioGenerator.perturb_frame(
                raw_f, idx, config, last_good_frame=last_frame
            )
            is_active_perturbation = meta.get("perturbation_active", False)
            last_frame = perturbed_f

            # 1. Motion Detection & Quantitative Energy (via MotionDetector.process_frame)
            m_res = detector.process_frame(perturbed_f, frame_seq=idx, camera_id="ROBUSTNESS_CAM", analysis_fps=fps)
            has_motion = bool(m_res.get("motion_detected", False))
            energy_val = float(m_res.get("motion_energy", 0.0))

            # Record baseline before perturbation starts
            if idx == config.perturbation_start - 1:
                pre_baseline = baseline_tracker.get_stats().get("ema_energy", 0.0)

            # 2. Adaptive Baseline update
            b_stats = baseline_tracker.update(energy_val)
            curr_ema = b_stats.get("ema_energy", 0.0)
            dev = abs(curr_ema - pre_baseline)
            if dev > max_dev:
                max_dev = dev
                peak_baseline = curr_ema

            # 3. Anomaly Detection evaluation
            a_res = anomaly_detector.evaluate(energy_val, b_stats)
            a_level = a_res.get("anomaly_level", AnomalyLevel.NORMAL.value)
            t_state = a_res.get("temporal_state", TemporalState.NORMAL.value)
            is_anomaly = (a_level in (AnomalyLevel.MODERATE_DEVIATION.value, AnomalyLevel.HIGH_DEVIATION.value) or t_state == TemporalState.SUSTAINED_DEVIATION.value)

            t_proc_ms = (time.time() - t_f0) * 1000.0
            frame_latencies_ms.append(t_proc_ms)

            # Ground truth classification
            has_true_activity = config.has_injected_true_activity
            if has_true_activity:
                # True positive when real intruder detected
                if has_motion:
                    tp += 1
                else:
                    fn += 1
            else:
                # In absence of true intruder: any detection during perturbation is False Positive
                if has_motion:
                    fp += 1
                    if is_active_perturbation:
                        false_motion_detections += 1
                else:
                    tn += 1

                if is_anomaly:
                    anomalies_detected += 1
                    if is_active_perturbation:
                        false_anomalies += 1

            if has_motion:
                motion_detections += 1

            # Check recovery after perturbation ceases
            if idx >= recovery_start_frame:
                if a_level == AnomalyLevel.NORMAL.value and not has_motion:
                    if recovered_frame is None:
                        recovered_frame = idx

        # Calculations
        post_baseline = baseline_tracker.get_stats().get("ema_energy", 0.0)
        adaptation_frames = max(1, config.perturbation_duration)
        adaptation_sec = adaptation_frames / fps

        if recovered_frame is not None:
            time_to_normal_sec = max(0.0, (recovered_frame - recovery_start_frame) / fps)
        else:
            time_to_normal_sec = max(0.0, (num_frames - recovery_start_frame) / fps)

        pert_frames = max(1, config.perturbation_duration)
        false_motion_rate = round(false_motion_detections / pert_frames, 4)
        false_anomaly_rate = round(false_anomalies / pert_frames, 4)
        avg_latency = round(float(np.mean(frame_latencies_ms)), 2) if frame_latencies_ms else 0.0

        # Classification metrics for scenarios with true injected activity
        precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else 0.0
        recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else 0.0
        f1_score = round(2.0 * precision * recall / (precision + recall), 4) if (precision + recall) > 0 else 0.0
        fpr = round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0

        # Pass criteria: scenario succeeds if pipeline remains operational,
        # recovers back to normal, and latency is within real-time bounds (< 60ms)
        passed = (avg_latency < 60.0 and time_to_normal_sec <= 4.0)

        return {
            "scenario_type": config.scenario_type.value,
            "name": config.name,
            "category": config.category,
            "passed": passed,
            "status": "PASSED" if passed else "FAILED",
            "evaluation_duration_sec": round(time.time() - t0, 3),
            "total_frames_evaluated": num_frames,
            "false_motion_detections": false_motion_detections,
            "false_motion_rate": false_motion_rate,
            "false_anomaly_events": false_anomalies,
            "false_anomaly_rate": false_anomaly_rate,
            "average_latency_ms": avg_latency,
            "baseline_recovery": {
                "adaptation_duration_sec": round(adaptation_sec, 2),
                "maximum_baseline_deviation": round(max_dev, 2),
                "recovery_time_sec": round(time_to_normal_sec, 2),
                "pre_perturbation_baseline": round(pre_baseline, 2),
                "peak_perturbation_baseline": round(peak_baseline, 2),
                "post_recovery_baseline": round(post_baseline, 2),
            },
            "metrics": {
                "has_ground_truth": config.has_injected_true_activity,
                "precision": precision,
                "recall": recall,
                "f1_score": f1_score,
                "false_positive_rate": fpr,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
            },
        }

    def run_robustness_suite(self, intensity: float = 1.0, seed: int = 42) -> Dict[str, Any]:
        """
        Executes all 10 environmental scenarios sequentially in an isolated environment.
        Persists report to SQLite and updates history deque.
        """
        run_id = f"ROB_RUN_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.urandom(3).hex().upper()}"
        start_iso = datetime.datetime.now().isoformat()
        t_start = time.time()

        configs = get_default_scenario_configs()
        results: List[Dict[str, Any]] = []

        # Generate shared base background sequence once for efficiency and consistency
        base_frames = EnvironmentalScenarioGenerator.create_synthetic_surveillance_scene(
            width=640, height=360, num_frames=80, add_true_target=False, seed=seed
        )

        for cfg in configs:
            cfg.intensity = intensity
            cfg.seed = seed
            res = self.evaluate_scenario(cfg, base_frames=base_frames)
            results.append(res)

        total_scenarios = len(results)
        passed_scenarios = sum(1 for r in results if r["passed"])
        failed_scenarios = total_scenarios - passed_scenarios

        overall_fmr = round(float(np.mean([r["false_motion_rate"] for r in results])), 4)
        overall_far = round(float(np.mean([r["false_anomaly_rate"] for r in results])), 4)
        avg_recovery = round(float(np.mean([r["baseline_recovery"]["recovery_time_sec"] for r in results])), 2)
        avg_latency = round(float(np.mean([r["average_latency_ms"] for r in results])), 2)

        # Composite robustness score (100 - weighted error penalties)
        robustness_score = round(max(0.0, min(100.0, 100.0 - (overall_fmr * 30.0 + overall_far * 40.0 + (failed_scenarios / max(1, total_scenarios)) * 30.0))), 1)

        summary = {
            "run_id": run_id,
            "timestamp": start_iso,
            "is_synthetic": True,
            "scientific_disclaimer": "Environmental robustness evaluations measure algorithm stability against synthetic frame perturbations. They do NOT represent real-world meteorological or operational surveillance accuracy.",
            "total_scenarios": total_scenarios,
            "passed_scenarios": passed_scenarios,
            "failed_scenarios": failed_scenarios,
            "suite_robustness_score": robustness_score,
            "robustness_score": robustness_score,
            "overall_false_motion_rate": overall_fmr,
            "overall_false_anomaly_rate": overall_far,
            "average_baseline_recovery_sec": avg_recovery,
            "average_processing_latency_ms": avg_latency,
            "execution_duration_sec": round(time.time() - t_start, 2),
            "scenario_results": results,
        }

        with self._lock:
            self._history.appendleft(summary)

        self._persist_run(summary)
        return summary

    def _persist_run(self, summary: Dict[str, Any]) -> None:
        try:
            with self._get_connection() as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO environmental_robustness_runs (
                        run_id, run_timestamp, total_scenarios, passed_scenarios,
                        failed_scenarios, overall_false_motion_rate, overall_false_anomaly_rate,
                        avg_baseline_recovery_sec, avg_processing_latency_ms, results_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    summary["run_id"],
                    summary["timestamp"],
                    summary["total_scenarios"],
                    summary["passed_scenarios"],
                    summary["failed_scenarios"],
                    summary["overall_false_motion_rate"],
                    summary["overall_false_anomaly_rate"],
                    summary["average_baseline_recovery_sec"],
                    summary["average_processing_latency_ms"],
                    json.dumps(summary["scenario_results"]),
                ))
                conn.commit()
        except Exception as e:
            log.warning(f"Failed to persist robustness run to SQLite: {e}")

    def get_latest_results(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._history:
                return self._history[0]
        # Query latest from DB
        try:
            with self._get_connection() as conn:
                conn.row_factory = sqlite3.Row
                cur = conn.cursor()
                cur.execute("SELECT * FROM environmental_robustness_runs ORDER BY run_timestamp DESC LIMIT 1")
                row = cur.fetchone()
                if row:
                    return {
                        "run_id": row["run_id"],
                        "timestamp": row["run_timestamp"],
                        "is_synthetic": True,
                        "scientific_disclaimer": "Environmental robustness evaluations measure algorithm stability against synthetic frame perturbations. They do NOT represent real-world meteorological or operational surveillance accuracy.",
                        "total_scenarios": row["total_scenarios"],
                        "passed_scenarios": row["passed_scenarios"],
                        "failed_scenarios": row["failed_scenarios"],
                        "overall_false_motion_rate": row["overall_false_motion_rate"],
                        "overall_false_anomaly_rate": row["overall_false_anomaly_rate"],
                        "average_baseline_recovery_sec": row["avg_baseline_recovery_sec"],
                        "average_processing_latency_ms": row["avg_processing_latency_ms"],
                        "scenario_results": json.loads(row["results_json"]),
                    }
        except Exception:
            pass
        return None

    def get_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        history_list = []
        try:
            with self._get_connection() as conn:
                conn.row_factory = sqlite3.Row
                cur = conn.cursor()
                cur.execute("""
                    SELECT run_id, run_timestamp, total_scenarios, passed_scenarios,
                           failed_scenarios, overall_false_motion_rate, overall_false_anomaly_rate,
                           avg_baseline_recovery_sec, avg_processing_latency_ms
                    FROM environmental_robustness_runs
                    ORDER BY run_timestamp DESC LIMIT ?
                """, (limit,))
                for row in cur.fetchall():
                    history_list.append({
                        "run_id": row["run_id"],
                        "timestamp": row["run_timestamp"],
                        "total_scenarios": row["total_scenarios"],
                        "passed_scenarios": row["passed_scenarios"],
                        "failed_scenarios": row["failed_scenarios"],
                        "overall_false_motion_rate": row["overall_false_motion_rate"],
                        "overall_false_anomaly_rate": row["overall_false_anomaly_rate"],
                        "average_baseline_recovery_sec": row["avg_baseline_recovery_sec"],
                        "average_processing_latency_ms": row["avg_processing_latency_ms"],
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
                        "overall_false_motion_rate": item["overall_false_motion_rate"],
                        "overall_false_anomaly_rate": item["overall_false_anomaly_rate"],
                        "average_baseline_recovery_sec": item["average_baseline_recovery_sec"],
                        "average_processing_latency_ms": item["average_processing_latency_ms"],
                    })
        return history_list

    def get_camera_health_summary(self) -> Dict[str, Any]:
        """Gathers standardized camera health states across all registered cameras."""
        cameras = self.camera_manager.list_cameras()
        classified_list = []
        counts = {
            CameraHealthState.HEALTHY.value: 0,
            CameraHealthState.DEGRADED.value: 0,
            CameraHealthState.STALLED.value: 0,
            CameraHealthState.RECONNECTING.value: 0,
            CameraHealthState.DISCONNECTED.value: 0,
        }

        for cam in cameras:
            cid = cam.get("camera_id")
            raw_h = self.camera_manager.get_camera_health(cid)
            if raw_h:
                classified = CameraHealthClassifier.classify_worker_health(raw_h)
                state = classified["health_state"]
                counts[state] = counts.get(state, 0) + 1
                classified_list.append({
                    "camera_id": cid,
                    "camera_name": cam.get("camera_name", cid),
                    **classified
                })

        return {
            "timestamp": datetime.datetime.now().isoformat(),
            "total_cameras": len(classified_list),
            "health_counts": counts,
            "cameras": classified_list,
        }
