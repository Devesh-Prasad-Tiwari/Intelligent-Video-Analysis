"""
api/roi_anomaly.py
==================
ROI-Aware Statistical Anomaly Detection & Spatial Deviation Classifier (Stage 12.3.8).

Evaluates localized spatial activity within configured camera ROIs against each region's
independent learned baseline. Quantifies deviations using Robust Z-scores and enforces
temporal persistence to prevent single-frame transient noise from triggering events.

Scientific & Operational Principles:
1. Operational vs Statistical Separation:
   - Raw Measurement: Unscaled physical pixel energy delta.
   - Weighted Operational Score: Scaled by operator sensitivity multiplier (for triage ranking).
   - Statistical Deviation: Robust Z-score derived strictly from the ROI's baseline distribution.
   Sensitivity multipliers do NOT artificially inflate statistical confidence or Z-scores.
2. High-Priority Restraint:
   - An anomaly in a HIGH_PRIORITY region is prioritized for operator attention, but is
     NEVER automatically assumed or classified as a confirmed security incident.
3. Excluded Suppression:
   - Activity occurring within an EXCLUDED region is identified and labeled as suppressed,
     preventing it from propagating as a camera breach alarm.
4. Temporal Persistence:
   - Transient single-frame spikes are buffered; events require sustained deviation across
     multiple consecutive sample evaluations (default >= 3).

Strict Scientific Disclaimer:
Statistical anomalies represent numerical departure from historical baselines.
They NEVER establish person identity, intent, intrusion, or a confirmed incident.
"""

import collections
import datetime
import enum
import logging
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

from api.roi_baseline import ROIBaselineLearningStatus
from api.roi_manager import RegionType

log = logging.getLogger("sih26187.roi_anomaly")


class ROIAnomalyLevel(str, enum.Enum):
    """Statistical deviation classifications based on Robust Z-Score."""
    NORMAL = "NORMAL"                               # |Z| < 2.0
    LOW_DEVIATION = "LOW_DEVIATION"                 # 2.0 <= |Z| < 3.0
    MODERATE_DEVIATION = "MODERATE_DEVIATION"       # 3.0 <= |Z| < 4.5
    HIGH_DEVIATION = "HIGH_DEVIATION"               # |Z| >= 4.5
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"         # Baseline not yet ready
    EXCLUDED_SUPPRESSED = "EXCLUDED_SUPPRESSED"     # Activity inside excluded zone (suppressed)


class ROITemporalState(str, enum.Enum):
    """Temporal persistence states for localized spatial deviations."""
    NORMAL = "NORMAL"
    TRANSIENT_DEVIATION = "TRANSIENT_DEVIATION"     # 1-2 anomalous observations
    SUSTAINED_DEVIATION = "SUSTAINED_DEVIATION"     # >= min_sustained_samples
    RECOVERED = "RECOVERED"                         # Normalized following sustained deviation


class ROIAnomalyDetector:
    """
    Evaluates real-time motion energy against an ROI's independent baseline.
    Tracks temporal persistence, computes sustained durations, and builds explanations.
    """

    def __init__(
        self,
        camera_id: str,
        roi_id: str,
        roi_name: str = "",
        region_type: str = RegionType.MONITORED.value,
        sensitivity: float = 1.0,
        min_sustained_samples: int = 3,
        min_recovery_samples: int = 3,
        cooldown_sec: float = 6.0,
        history_capacity: int = 200,
    ):
        self.camera_id = camera_id
        self.roi_id = roi_id
        self.roi_name = roi_name or roi_id
        self.region_type = str(region_type)
        self.sensitivity = float(sensitivity)

        self.min_sustained_samples = max(2, int(min_sustained_samples))
        self.min_recovery_samples = max(2, int(min_recovery_samples))
        self.cooldown_sec = float(cooldown_sec)
        self.history_capacity = max(50, int(history_capacity))

        self._consecutive_anomalous: int = 0
        self._consecutive_normal: int = 0
        self._sustained_start_epoch: Optional[float] = None
        self._current_duration_sec: float = 0.0
        self._temporal_state: str = ROITemporalState.NORMAL.value
        self._last_recovered_epoch: Optional[float] = None
        self._latest_assessment: Optional[Dict[str, Any]] = None

        self._history: Deque[Dict[str, Any]] = collections.deque(maxlen=self.history_capacity)
        self._lock = threading.Lock()

    def evaluate(
        self,
        raw_energy: float,
        baseline_stats: Dict[str, Any],
        roi_name: Optional[str] = None,
        region_type: Optional[str] = None,
        sensitivity: Optional[float] = None,
        epoch: Optional[float] = None,
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate localized activity within this ROI against its baseline.
        Maintains separation between raw measurement, operational weighted score,
        and statistical Z-score deviation.
        """
        now_epoch = epoch if epoch is not None else time.time()
        now_iso = timestamp if timestamp is not None else datetime.datetime.now().isoformat()

        with self._lock:
            if roi_name is not None:
                self.roi_name = str(roi_name)
            if region_type is not None:
                self.region_type = str(region_type)
            if sensitivity is not None:
                self.sensitivity = float(sensitivity)

            raw_val = max(0.0, float(raw_energy))
            # Operational weighted score for operator triage
            operational_score = round(min(100.0, raw_val * self.sensitivity), 2)

            learning_status = baseline_stats.get("learning_status", ROIBaselineLearningStatus.INIT.value)
            rolling_median = float(baseline_stats.get("rolling_median", 0.0))
            mad = float(baseline_stats.get("mad", 0.5))
            observations = int(baseline_stats.get("observations", 0))
            roi_version = int(baseline_stats.get("roi_version", 1))

            # Excluded Region Handling: strictly suppress from triggering monitored alarms
            if self.region_type == RegionType.EXCLUDED.value:
                anomaly_level = ROIAnomalyLevel.EXCLUDED_SUPPRESSED.value
                self._temporal_state = ROITemporalState.NORMAL.value
                self._consecutive_anomalous = 0
                explanation = (
                    f"Activity (raw E={raw_val:.1f}) detected inside excluded region '{self.roi_name}' "
                    "and suppressed from camera-level alerts."
                )
                assessment = {
                    "camera_id": self.camera_id,
                    "roi_id": self.roi_id,
                    "roi_name": self.roi_name,
                    "region_type": self.region_type,
                    "roi_version": roi_version,
                    "sensitivity": self.sensitivity,
                    "raw_energy": round(raw_val, 2),
                    "operational_score": operational_score,
                    "baseline_median": round(rolling_median, 2),
                    "mad": round(mad, 2),
                    "robust_z_score": 0.0,
                    "baseline_deviation": round(raw_val - rolling_median, 2),
                    "anomaly_level": anomaly_level,
                    "temporal_state": self._temporal_state,
                    "consecutive_anomalous_samples": 0,
                    "sustained_duration_sec": 0.0,
                    "is_sustained_anomaly": False,
                    "explanation": explanation,
                    "timestamp": now_iso,
                }
                self._latest_assessment = assessment
                self._history.append(assessment)
                return dict(assessment)

            # Insufficient Data Handling
            if learning_status != ROIBaselineLearningStatus.READY.value or observations < 10:
                anomaly_level = ROIAnomalyLevel.INSUFFICIENT_DATA.value
                self._temporal_state = ROITemporalState.NORMAL.value
                self._consecutive_anomalous = 0
                explanation = (
                    f"Baseline in '{self.roi_name}' is {learning_status} ({observations} observations); "
                    "insufficient history for reliable statistical classification."
                )
                assessment = {
                    "camera_id": self.camera_id,
                    "roi_id": self.roi_id,
                    "roi_name": self.roi_name,
                    "region_type": self.region_type,
                    "roi_version": roi_version,
                    "sensitivity": self.sensitivity,
                    "raw_energy": round(raw_val, 2),
                    "operational_score": operational_score,
                    "baseline_median": round(rolling_median, 2),
                    "mad": round(mad, 2),
                    "robust_z_score": 0.0,
                    "baseline_deviation": round(raw_val - rolling_median, 2),
                    "anomaly_level": anomaly_level,
                    "temporal_state": self._temporal_state,
                    "consecutive_anomalous_samples": 0,
                    "sustained_duration_sec": 0.0,
                    "is_sustained_anomaly": False,
                    "explanation": explanation,
                    "timestamp": now_iso,
                }
                self._latest_assessment = assessment
                self._history.append(assessment)
                return dict(assessment)

            # Calculate Robust Z-Score on raw energy vs baseline (unweighted to preserve scientific integrity)
            denom = 1.4826 * max(mad, 0.5)
            z_score = round(float((raw_val - rolling_median) / denom), 2)
            deviation = round(raw_val - rolling_median, 2)

            # Statistical anomaly classification
            abs_z = abs(z_score)
            if abs_z >= 4.5:
                anomaly_level = ROIAnomalyLevel.HIGH_DEVIATION.value
            elif abs_z >= 3.0:
                anomaly_level = ROIAnomalyLevel.MODERATE_DEVIATION.value
            elif abs_z >= 2.0:
                anomaly_level = ROIAnomalyLevel.LOW_DEVIATION.value
            else:
                anomaly_level = ROIAnomalyLevel.NORMAL.value

            # Temporal persistence evaluation
            is_anomalous = (anomaly_level in (
                ROIAnomalyLevel.LOW_DEVIATION.value,
                ROIAnomalyLevel.MODERATE_DEVIATION.value,
                ROIAnomalyLevel.HIGH_DEVIATION.value,
            )) and (raw_val >= 8.0)  # Enforce minimum activity floor

            if is_anomalous:
                self._consecutive_anomalous += 1
                self._consecutive_normal = 0

                if self._consecutive_anomalous >= self.min_sustained_samples:
                    if self._sustained_start_epoch is None:
                        self._sustained_start_epoch = now_epoch
                    self._current_duration_sec = round(now_epoch - self._sustained_start_epoch, 2)
                    self._temporal_state = ROITemporalState.SUSTAINED_DEVIATION.value
                else:
                    self._temporal_state = ROITemporalState.TRANSIENT_DEVIATION.value
                    self._current_duration_sec = 0.0
            else:
                self._consecutive_normal += 1
                self._consecutive_anomalous = 0

                if self._temporal_state == ROITemporalState.SUSTAINED_DEVIATION.value:
                    if self._consecutive_normal >= self.min_recovery_samples:
                        self._temporal_state = ROITemporalState.RECOVERED.value
                        self._last_recovered_epoch = now_epoch
                        self._sustained_start_epoch = None
                        self._current_duration_sec = 0.0
                else:
                    self._temporal_state = ROITemporalState.NORMAL.value
                    self._sustained_start_epoch = None
                    self._current_duration_sec = 0.0

            # Build operator explanation
            explanation = self._build_explanation(
                anomaly_level=anomaly_level,
                temporal_state=self._temporal_state,
                z_score=z_score,
                raw_energy=raw_val,
                operational_score=operational_score,
                duration_sec=self._current_duration_sec,
            )

            is_sustained = (self._temporal_state == ROITemporalState.SUSTAINED_DEVIATION.value)

            assessment = {
                "camera_id": self.camera_id,
                "roi_id": self.roi_id,
                "roi_name": self.roi_name,
                "region_type": self.region_type,
                "roi_version": roi_version,
                "sensitivity": self.sensitivity,
                "raw_energy": round(raw_val, 2),
                "operational_score": operational_score,
                "baseline_median": round(rolling_median, 2),
                "mad": round(mad, 2),
                "robust_z_score": z_score,
                "baseline_deviation": deviation,
                "anomaly_level": anomaly_level,
                "temporal_state": self._temporal_state,
                "consecutive_anomalous_samples": self._consecutive_anomalous,
                "sustained_duration_sec": self._current_duration_sec,
                "is_sustained_anomaly": is_sustained,
                "explanation": explanation,
                "timestamp": now_iso,
            }
            self._latest_assessment = assessment
            self._history.append(assessment)
            return dict(assessment)

    def _build_explanation(
        self,
        anomaly_level: str,
        temporal_state: str,
        z_score: float,
        raw_energy: float,
        operational_score: float,
        duration_sec: float,
    ) -> str:
        """Construct a neutral, scientific operator explanation of the spatial deviation."""
        priority_tag = " [High-Priority]" if self.region_type == RegionType.HIGH_PRIORITY.value else ""
        if temporal_state == ROITemporalState.SUSTAINED_DEVIATION.value:
            return (
                f"Sustained {anomaly_level} (Z={z_score:+.2f}, raw E={raw_energy:.1f}) in{priority_tag} region "
                f"'{self.roi_name}' persisted for {duration_sec:.1f}s."
            )
        elif temporal_state == ROITemporalState.TRANSIENT_DEVIATION.value:
            return (
                f"Transient deviation (Z={z_score:+.2f}) in{priority_tag} region '{self.roi_name}'; "
                "observing for sustained persistence."
            )
        elif temporal_state == ROITemporalState.RECOVERED.value:
            return f"Activity in region '{self.roi_name}' has normalized; baseline recovery confirmed."
        else:
            return f"Activity in region '{self.roi_name}' is within normal baseline parameters (Z={z_score:+.2f})."

    def get_latest_assessment(self) -> Dict[str, Any]:
        """Return latest evaluation dictionary."""
        with self._lock:
            if self._latest_assessment is not None:
                return dict(self._latest_assessment)
            return {
                "camera_id": self.camera_id,
                "roi_id": self.roi_id,
                "roi_name": self.roi_name,
                "region_type": self.region_type,
                "anomaly_level": ROIAnomalyLevel.INSUFFICIENT_DATA.value,
                "temporal_state": ROITemporalState.NORMAL.value,
                "robust_z_score": 0.0,
                "raw_energy": 0.0,
                "operational_score": 0.0,
                "is_sustained_anomaly": False,
                "explanation": "No evaluations performed yet.",
            }

    def get_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Return recent assessment records."""
        with self._lock:
            items = list(self._history)
            return [dict(x) for x in items[-limit:]]

    def reset(self) -> None:
        """Reset temporal counters and history."""
        with self._lock:
            self._consecutive_anomalous = 0
            self._consecutive_normal = 0
            self._sustained_start_epoch = None
            self._current_duration_sec = 0.0
            self._temporal_state = ROITemporalState.NORMAL.value
            self._latest_assessment = None
            self._history.clear()


class ROIAnomalyManager:
    """
    Coordinates ROIAnomalyDetector instances across all configured camera ROIs.
    Thread-safe registry with lifecycle management.
    """

    def __init__(self, history_capacity: int = 200):
        self.history_capacity = history_capacity
        self._detectors: Dict[Tuple[str, str], ROIAnomalyDetector] = {}
        self._lock = threading.RLock()

    def get_or_create_detector(
        self,
        camera_id: str,
        roi_id: str,
        roi_name: str = "",
        region_type: str = RegionType.MONITORED.value,
        sensitivity: float = 1.0,
    ) -> ROIAnomalyDetector:
        key = (camera_id, roi_id)
        with self._lock:
            if key not in self._detectors:
                self._detectors[key] = ROIAnomalyDetector(
                    camera_id=camera_id,
                    roi_id=roi_id,
                    roi_name=roi_name,
                    region_type=region_type,
                    sensitivity=sensitivity,
                    history_capacity=self.history_capacity,
                )
            return self._detectors[key]

    def evaluate_roi(
        self,
        camera_id: str,
        roi_id: str,
        raw_energy: float,
        baseline_stats: Dict[str, Any],
        roi_name: Optional[str] = None,
        region_type: Optional[str] = None,
        sensitivity: Optional[float] = None,
        epoch: Optional[float] = None,
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        detector = self.get_or_create_detector(
            camera_id=camera_id,
            roi_id=roi_id,
            roi_name=roi_name or roi_id,
            region_type=region_type or RegionType.MONITORED.value,
            sensitivity=sensitivity or 1.0,
        )
        return detector.evaluate(
            raw_energy=raw_energy,
            baseline_stats=baseline_stats,
            roi_name=roi_name,
            region_type=region_type,
            sensitivity=sensitivity,
            epoch=epoch,
            timestamp=timestamp,
        )

    def get_latest_assessment(self, camera_id: str, roi_id: str) -> Optional[Dict[str, Any]]:
        key = (camera_id, roi_id)
        with self._lock:
            if key in self._detectors:
                return self._detectors[key].get_latest_assessment()
            return None

    def get_roi_history(self, camera_id: str, roi_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        key = (camera_id, roi_id)
        with self._lock:
            if key in self._detectors:
                return self._detectors[key].get_history(limit=limit)
            return []

    def reset_roi(self, camera_id: str, roi_id: str) -> bool:
        key = (camera_id, roi_id)
        with self._lock:
            if key in self._detectors:
                self._detectors[key].reset()
                return True
            return False

    def evict_deleted_roi(self, camera_id: str, roi_id: str) -> bool:
        key = (camera_id, roi_id)
        with self._lock:
            if key in self._detectors:
                del self._detectors[key]
                return True
            return False

    def get_all_active_anomalies(self) -> List[Dict[str, Any]]:
        """List all ROIs currently undergoing sustained statistical deviations."""
        with self._lock:
            active = []
            for det in self._detectors.values():
                latest = det.get_latest_assessment()
                if latest.get("is_sustained_anomaly"):
                    active.append(latest)
            return active

    def get_summary(self) -> Dict[str, Any]:
        """Aggregate system-wide summary of ROI anomaly evaluations."""
        with self._lock:
            total_detectors = len(self._detectors)
            sustained_count = sum(1 for d in self._detectors.values() if d.get_latest_assessment().get("is_sustained_anomaly"))
            high_count = sum(1 for d in self._detectors.values() if d.get_latest_assessment().get("anomaly_level") == ROIAnomalyLevel.HIGH_DEVIATION.value)
            moderate_count = sum(1 for d in self._detectors.values() if d.get_latest_assessment().get("anomaly_level") == ROIAnomalyLevel.MODERATE_DEVIATION.value)
            low_count = sum(1 for d in self._detectors.values() if d.get_latest_assessment().get("anomaly_level") == ROIAnomalyLevel.LOW_DEVIATION.value)
            suppressed_count = sum(1 for d in self._detectors.values() if d.get_latest_assessment().get("anomaly_level") == ROIAnomalyLevel.EXCLUDED_SUPPRESSED.value)

            return {
                "total_monitored_rois": total_detectors,
                "active_sustained_anomalies": sustained_count,
                "high_deviations": high_count,
                "moderate_deviations": moderate_count,
                "low_deviations": low_count,
                "suppressed_excluded_activations": suppressed_count,
            }


# Default singleton instance
roi_anomaly_manager = ROIAnomalyManager()

