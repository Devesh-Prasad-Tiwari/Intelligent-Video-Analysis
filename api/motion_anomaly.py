"""
api/motion_anomaly.py
=====================
Motion Anomaly Scoring & Temporal Validation Engine (Stage 12.3.3).

Evaluates quantitative deviations between real-time motion energy and the learned
camera-specific baseline using Robust Z-Scores:
    Robust Z = 0.6745 * (X - Median) / MAD

Performs temporal validation (consecutive frame hysteresis, duration tracking, cooldown)
to distinguish between transient fluctuations and sustained statistical deviations.

Strict Scientific & Operational Disclaimer:
Statistical anomaly detection measures divergence from learned camera activity.
It NEVER automatically classifies unusual movement as intrusion, violence,
criminal activity, or a security incident.
"""

import collections
import datetime
import enum
import logging
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

log = logging.getLogger("sih26187.motion_anomaly")


class AnomalyLevel(str, enum.Enum):
    """Statistical deviation classifications based on Robust Z-Score thresholds."""
    NORMAL = "NORMAL"                       # |Z| < 2.0
    LOW_DEVIATION = "LOW_DEVIATION"         # 2.0 <= |Z| <= 3.0
    MODERATE_DEVIATION = "MODERATE_DEVIATION" # 3.0 < |Z| <= 4.5
    HIGH_DEVIATION = "HIGH_DEVIATION"       # |Z| > 4.5


class TemporalState(str, enum.Enum):
    """Temporal persistence states for motion anomalies."""
    NORMAL = "NORMAL"
    TRANSIENT_DEVIATION = "TRANSIENT_DEVIATION"   # 1-2 anomalous observations
    SUSTAINED_DEVIATION = "SUSTAINED_DEVIATION"   # >= 3 consecutive anomalous observations
    RECOVERED = "RECOVERED"                       # Returned to normal after sustained deviation


class MotionAnomalyDetector:
    """
    Per-camera statistical anomaly scoring engine with temporal validation.
    Thread-safe and maintains bounded history.
    """

    def __init__(
        self,
        camera_id: str,
        min_sustained_samples: int = 3,
        min_recovery_samples: int = 3,
        cooldown_sec: float = 5.0,
        history_capacity: int = 300,
    ):
        self.camera_id = camera_id
        self.min_sustained_samples = max(2, int(min_sustained_samples))
        self.min_recovery_samples = max(2, int(min_recovery_samples))
        self.cooldown_sec = float(cooldown_sec)
        self.history_capacity = max(50, int(history_capacity))

        self._consecutive_anomalous_samples: int = 0
        self._consecutive_normal_samples: int = 0
        self._sustained_start_epoch: Optional[float] = None
        self._current_deviation_duration: float = 0.0
        self._temporal_state: str = TemporalState.NORMAL.value
        self._last_recovered_epoch: Optional[float] = None
        self._latest_assessment: Optional[Dict[str, Any]] = None

        self._history: Deque[Dict[str, Any]] = collections.deque(maxlen=self.history_capacity)
        self._lock = threading.Lock()

    def evaluate(
        self,
        current_energy: float,
        baseline_stats: Dict[str, Any],
        camera_name: str = "",
        epoch: Optional[float] = None,
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate real-time motion energy against the learned baseline.

        Args:
            current_energy: Current motion energy score (0.0 to 100.0).
            baseline_stats: Output dictionary from CameraBaselineTracker.get_stats().
            camera_name: Human-readable camera label.
            epoch: Optional timestamp epoch.
            timestamp: Optional ISO timestamp string.
        """
        now_epoch = epoch if epoch is not None else time.time()
        now_iso = timestamp if timestamp is not None else datetime.datetime.now().isoformat()
        clamped_energy = float(max(0.0, min(100.0, current_energy)))

        median = float(baseline_stats.get("median_energy", 0.0))
        mad = float(baseline_stats.get("mad", 0.0))
        std = float(baseline_stats.get("std_energy", 0.0))
        ema = float(baseline_stats.get("ema_energy", 0.0))
        learning_status = baseline_stats.get("learning_status", "INITIALIZING")
        confidence = float(baseline_stats.get("confidence", 0.0))

        # Deviation from baseline median
        deviation = clamped_energy - median

        # Robust Z-Score Calculation:
        # Robust Z = 0.6745 * (X - Median) / MAD
        # Safe zero-MAD handling:
        # 1. If MAD >= 0.001, standard formula.
        # 2. If MAD < 0.001 but std >= 0.001, fallback to standard Z-Score: (X - Mean) / std.
        # 3. If both MAD and std < 0.001 (completely static baseline), fallback to nominal scale:
        #    Robust Z = (X - Median) / 0.5.
        if mad >= 0.001:
            robust_z = 0.6745 * deviation / mad
        elif std >= 0.001:
            robust_z = (clamped_energy - ema) / std
        else:
            robust_z = deviation / 0.5

        robust_z = round(float(robust_z), 2)

        # Baseline learning readiness check:
        # If baseline is INITIALIZING, INSUFFICIENT_DATA, or PAUSED,
        # we do not flag anomalous deviations due to low statistical confidence.
        is_calibrated = (learning_status in ("READY", "LEARNING") and confidence >= 0.3)

        if not is_calibrated:
            anomaly_level = AnomalyLevel.NORMAL.value
        else:
            # Evaluate positive activity surges above the learned baseline;
            # activity dropping below median (stillness) should not trigger false motion alarms.
            if robust_z < 2.0:
                anomaly_level = AnomalyLevel.NORMAL.value
            elif robust_z <= 3.0:
                anomaly_level = AnomalyLevel.LOW_DEVIATION.value
            elif robust_z <= 4.5:
                anomaly_level = AnomalyLevel.MODERATE_DEVIATION.value
            else:
                anomaly_level = AnomalyLevel.HIGH_DEVIATION.value

        with self._lock:
            # Temporal Validation Logic
            is_anomalous = (anomaly_level != AnomalyLevel.NORMAL.value)

            if is_anomalous:
                self._consecutive_normal_samples = 0
                self._consecutive_anomalous_samples += 1

                if self._consecutive_anomalous_samples < self.min_sustained_samples:
                    self._temporal_state = TemporalState.TRANSIENT_DEVIATION.value
                    self._current_deviation_duration = 0.0
                else:
                    if self._temporal_state != TemporalState.SUSTAINED_DEVIATION.value:
                        self._temporal_state = TemporalState.SUSTAINED_DEVIATION.value
                        self._sustained_start_epoch = now_epoch

                    if self._sustained_start_epoch is not None:
                        self._current_deviation_duration = round(max(0.0, now_epoch - self._sustained_start_epoch), 1)
            else:
                self._consecutive_normal_samples += 1

                if self._temporal_state == TemporalState.SUSTAINED_DEVIATION.value:
                    if self._consecutive_normal_samples >= self.min_recovery_samples:
                        self._temporal_state = TemporalState.RECOVERED.value
                        self._last_recovered_epoch = now_epoch
                        self._sustained_start_epoch = None
                        self._consecutive_anomalous_samples = 0
                elif self._temporal_state in (TemporalState.RECOVERED.value, TemporalState.TRANSIENT_DEVIATION.value):
                    if self._consecutive_normal_samples >= self.min_recovery_samples:
                        self._temporal_state = TemporalState.NORMAL.value
                        self._consecutive_anomalous_samples = 0
                        self._current_deviation_duration = 0.0
                else:
                    self._temporal_state = TemporalState.NORMAL.value
                    self._consecutive_anomalous_samples = 0
                    self._current_deviation_duration = 0.0

            # Generate structured human-readable explanation
            explanation = self._build_explanation(
                energy=clamped_energy,
                median=median,
                mad=mad,
                robust_z=robust_z,
                level=anomaly_level,
                temp_state=self._temporal_state,
                duration=self._current_deviation_duration,
                learning_status=learning_status,
                confidence=confidence,
            )

            assessment = {
                "camera_id": self.camera_id,
                "camera_name": camera_name or self.camera_id,
                "timestamp": now_iso,
                "epoch": round(now_epoch, 3),
                "current_motion_energy": clamped_energy,
                "baseline_average": ema,
                "baseline_median": median,
                "baseline_mad": mad,
                "baseline_deviation": round(deviation, 2),
                "robust_z_score": robust_z,
                "anomaly_level": anomaly_level,
                "temporal_state": self._temporal_state,
                "consecutive_anomalous_samples": self._consecutive_anomalous_samples,
                "consecutive_normal_samples": self._consecutive_normal_samples,
                "deviation_duration": self._current_deviation_duration,
                "baseline_confidence": confidence,
                "learning_status": learning_status,
                "explanation": explanation,
            }

            self._latest_assessment = assessment
            self._history.append(assessment)
            return assessment

    def get_latest_assessment(self) -> Dict[str, Any]:
        """Return the latest anomaly assessment for this camera."""
        with self._lock:
            if self._latest_assessment is not None:
                return self._latest_assessment.copy()

        return {
            "camera_id": self.camera_id,
            "camera_name": self.camera_id,
            "timestamp": datetime.datetime.now().isoformat(),
            "epoch": round(time.time(), 3),
            "current_motion_energy": 0.0,
            "baseline_average": 0.0,
            "baseline_median": 0.0,
            "baseline_mad": 0.0,
            "baseline_deviation": 0.0,
            "robust_z_score": 0.0,
            "anomaly_level": AnomalyLevel.NORMAL.value,
            "temporal_state": TemporalState.NORMAL.value,
            "consecutive_anomalous_samples": 0,
            "consecutive_normal_samples": 0,
            "deviation_duration": 0.0,
            "baseline_confidence": 0.0,
            "learning_status": "INITIALIZING",
            "explanation": "No assessment observations recorded yet.",
        }

    def get_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Return bounded chronological historical assessments."""
        with self._lock:
            samples = list(self._history)
        return samples[-limit:]

    def reset(self) -> None:
        """Reset temporal validation state."""
        with self._lock:
            self._consecutive_anomalous_samples = 0
            self._consecutive_normal_samples = 0
            self._sustained_start_epoch = None
            self._current_deviation_duration = 0.0
            self._temporal_state = TemporalState.NORMAL.value
            self._last_recovered_epoch = None
            self._latest_assessment = None
            self._history.clear()
            log.info("Anomaly detector state reset for camera '%s'.", self.camera_id)

    @staticmethod
    def _build_explanation(
        energy: float,
        median: float,
        mad: float,
        robust_z: float,
        level: str,
        temp_state: str,
        duration: float,
        learning_status: str,
        confidence: float,
    ) -> str:
        """Generate scientific, objective natural language explanation of deviation."""
        if learning_status in ("INITIALIZING", "INSUFFICIENT_DATA"):
            return f"Baseline calibrating ({int(confidence * 60)}/60 samples). Classified Normal during learning."
        elif learning_status == "PAUSED":
            return "Camera feed is paused. Anomaly assessment held in standby."

        sign = "+" if robust_z >= 0 else ""
        if level == AnomalyLevel.NORMAL.value:
            if temp_state == TemporalState.RECOVERED.value:
                return f"Activity returned to normal range (Robust Z: {sign}{robust_z:.2f}). Sustained deviation resolved."
            return f"Motion energy {energy:.1f} is consistent with learned baseline (median: {median:.1f}, Robust Z: {sign}{robust_z:.2f})."
        else:
            state_desc = f"sustained for {duration:.1f}s" if temp_state == TemporalState.SUSTAINED_DEVIATION.value else "transient observation"
            return (
                f"Motion energy {energy:.1f} deviates from learned baseline by {energy - median:+.1f} "
                f"(Robust Z: {sign}{robust_z:.2f}, {level.replace('_', ' ').title()}, {state_desc})."
            )


class MotionAnomalyManager:
    """
    Coordinates per-camera anomaly detectors across all camera feeds.
    """

    def __init__(
        self,
        min_sustained_samples: int = 3,
        min_recovery_samples: int = 3,
        cooldown_sec: float = 5.0,
    ):
        self.min_sustained_samples = min_sustained_samples
        self.min_recovery_samples = min_recovery_samples
        self.cooldown_sec = cooldown_sec
        self._detectors: Dict[str, MotionAnomalyDetector] = {}
        self._lock = threading.Lock()

    def get_detector(self, camera_id: str) -> MotionAnomalyDetector:
        """Retrieve or create an independent anomaly detector for a camera."""
        with self._lock:
            if camera_id not in self._detectors:
                self._detectors[camera_id] = MotionAnomalyDetector(
                    camera_id=camera_id,
                    min_sustained_samples=self.min_sustained_samples,
                    min_recovery_samples=self.min_recovery_samples,
                    cooldown_sec=self.cooldown_sec,
                )
            return self._detectors[camera_id]

    def evaluate_anomaly(
        self,
        camera_id: str,
        current_energy: float,
        baseline_stats: Dict[str, Any],
        camera_name: str = "",
        epoch: Optional[float] = None,
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate real-time motion anomaly for a specific camera."""
        detector = self.get_detector(camera_id)
        return detector.evaluate(
            current_energy=current_energy,
            baseline_stats=baseline_stats,
            camera_name=camera_name,
            epoch=epoch,
            timestamp=timestamp,
        )

    def get_latest_assessment(self, camera_id: str) -> Dict[str, Any]:
        """Retrieve latest assessment for a camera."""
        detector = self.get_detector(camera_id)
        return detector.get_latest_assessment()

    def get_history(self, camera_id: str, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieve chronological assessment history for a camera."""
        detector = self.get_detector(camera_id)
        return detector.get_history(limit=limit)

    def reset_camera(self, camera_id: str) -> None:
        """Reset anomaly detector state for a camera."""
        detector = self.get_detector(camera_id)
        detector.reset()

    def reset_all(self) -> None:
        """Reset all camera anomaly detectors."""
        with self._lock:
            for d in self._detectors.values():
                d.reset()
