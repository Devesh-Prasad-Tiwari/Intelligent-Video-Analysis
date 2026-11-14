"""
api/roi_baseline.py
===================
Adaptive Baseline Learning Engine for Region of Interest (ROI) Feeds (Stage 12.3.8).

Maintains an independent statistical baseline per configured ROI to capture localized
spatial activity signatures. Uses Exponential Moving Average (EMA), rolling median,
and Median Absolute Deviation (MAD) to establish dynamic normal activity ranges.

Key Operational Principles:
1. Version Safety: If an ROI's polygon geometry or configuration version changes,
   stale baselines are safely reset rather than silently reused.
2. Excluded Suppression: Excluded ROIs (RegionType.EXCLUDED) do NOT contribute to
   monitored-zone baseline learning or trigger monitored baseline alarms.
3. Thread Safety: Fully thread-safe with bounded memory structures (collections.deque).
4. Controlled Reset: Operators can independently reset individual ROI baselines.

Strict Scientific Disclaimer:
Baseline deviations represent statistical divergence from learned spatial activity.
They NEVER imply intrusion, violence, criminal activity, or a confirmed security incident.
"""

import collections
import datetime
import enum
import logging
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from api.roi_manager import RegionType

log = logging.getLogger("sih26187.roi_baseline")


class ROIBaselineLearningStatus(str, enum.Enum):
    """Lifecycle states of per-ROI baseline learning."""
    INIT = "INIT"                           # < 10 samples
    LEARNING = "LEARNING"                   # 10 <= samples < min_ready_samples
    READY = "READY"                         # >= min_ready_samples
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA" # Paused or empty
    PAUSED = "PAUSED"                       # Camera stream paused
    EXCLUDED = "EXCLUDED"                   # Excluded zone (suppressed from monitored learning)


class ROIBaselineTracker:
    """
    Maintains an independent, adaptive motion baseline for a specific camera ROI.
    Tracks rolling median, MAD, EMA, standard deviation, and robust Z-score.
    """

    def __init__(
        self,
        camera_id: str,
        roi_id: str,
        roi_name: str = "",
        roi_version: int = 1,
        region_type: str = RegionType.MONITORED.value,
        sensitivity: float = 1.0,
        alpha: float = 0.05,
        min_ready_samples: int = 40,
        history_capacity: int = 200,
    ):
        self.camera_id = camera_id
        self.roi_id = roi_id
        self.roi_name = roi_name or roi_id
        self.roi_version = int(roi_version)
        self.region_type = str(region_type)
        self.sensitivity = float(sensitivity)

        self.alpha = float(alpha)
        self.min_ready_samples = max(15, int(min_ready_samples))
        self.history_capacity = max(50, int(history_capacity))

        self._history: Deque[float] = collections.deque(maxlen=self.history_capacity)
        self._timestamps: Deque[float] = collections.deque(maxlen=self.history_capacity)
        self._ema: Optional[float] = None
        self._latest_energy: float = 0.0
        self._total_observations: int = 0
        self._last_updated_epoch: Optional[float] = None
        self._last_updated_iso: Optional[str] = None
        self._is_paused: bool = False
        self._version_reset_count: int = 0

        self._lock = threading.Lock()

    def update(
        self,
        energy: float,
        is_paused: bool = False,
        is_outlier: bool = False,
        roi_version: Optional[int] = None,
        region_type: Optional[str] = None,
        sensitivity: Optional[float] = None,
        roi_name: Optional[str] = None,
        epoch: Optional[float] = None,
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Ingest a new motion energy sample for this ROI.
        If roi_version has changed, handles baseline reset safely to prevent stale reuse.
        """
        now_epoch = epoch if epoch is not None else time.time()
        now_iso = timestamp if timestamp is not None else datetime.datetime.now().isoformat()
        clamped_energy = max(0.0, float(energy))

        with self._lock:
            self._is_paused = is_paused

            # 1. Version and property compatibility check
            if roi_version is not None and roi_version != self.roi_version:
                log.info(
                    "ROI [%s] version changed from v%d to v%d. Recalibrating baseline.",
                    self.roi_id,
                    self.roi_version,
                    roi_version,
                )
                self.roi_version = int(roi_version)
                self._version_reset_count += 1
                self._history.clear()
                self._timestamps.clear()
                self._ema = None

            if region_type is not None:
                self.region_type = str(region_type)
            if sensitivity is not None:
                self.sensitivity = float(sensitivity)
            if roi_name is not None:
                self.roi_name = str(roi_name)

            self._latest_energy = clamped_energy
            self._last_updated_epoch = now_epoch
            self._last_updated_iso = now_iso

            # If paused or excluded, return current state without updating normal buffer
            if is_paused:
                return self._compute_stats_unlocked()

            self._total_observations += 1

            # Update Exponential Moving Average (EMA)
            if self._ema is None:
                self._ema = clamped_energy
            else:
                effective_alpha = self.alpha * 0.1 if is_outlier else self.alpha
                self._ema = (effective_alpha * clamped_energy) + ((1.0 - effective_alpha) * self._ema)

            # Do not contaminate rolling history buffer with high statistical outliers
            if not is_outlier:
                self._history.append(clamped_energy)
                self._timestamps.append(now_epoch)

            return self._compute_stats_unlocked()

    def get_stats(self) -> Dict[str, Any]:
        """Return thread-safe snapshot of current baseline metrics."""
        with self._lock:
            return self._compute_stats_unlocked()

    def _compute_stats_unlocked(self) -> Dict[str, Any]:
        """Compute robust baseline statistics from history buffer (caller must hold lock)."""
        samples = list(self._history)
        n = len(samples)

        # Determine learning status
        if self._is_paused:
            status = ROIBaselineLearningStatus.PAUSED.value
        elif self.region_type == RegionType.EXCLUDED.value:
            status = ROIBaselineLearningStatus.EXCLUDED.value
        elif n == 0:
            status = ROIBaselineLearningStatus.INIT.value
        elif n < 10:
            status = ROIBaselineLearningStatus.INIT.value
        elif n < self.min_ready_samples:
            status = ROIBaselineLearningStatus.LEARNING.value
        else:
            status = ROIBaselineLearningStatus.READY.value

        # Calculate confidence [0.0, 1.0]
        if self._is_paused or self.region_type == RegionType.EXCLUDED.value or n == 0:
            confidence = 0.0
        else:
            confidence = round(min(1.0, float(n) / float(self.min_ready_samples)), 2)

        ema_val = round(float(self._ema), 2) if self._ema is not None else 0.0

        if n == 0:
            return {
                "camera_id": self.camera_id,
                "roi_id": self.roi_id,
                "roi_name": self.roi_name,
                "roi_version": self.roi_version,
                "region_type": self.region_type,
                "sensitivity": self.sensitivity,
                "learning_status": status,
                "confidence": confidence,
                "observations": 0,
                "total_observations": self._total_observations,
                "current_motion_energy": self._latest_energy,
                "rolling_median": 0.0,
                "mad": 0.0,
                "std": 0.0,
                "ema": ema_val,
                "robust_z_score": 0.0,
                "normal_range_min": 0.0,
                "normal_range_max": 5.0,
                "version_reset_count": self._version_reset_count,
                "last_updated": self._last_updated_iso,
            }

        arr = np.array(samples, dtype=np.float64)
        median_val = float(np.median(arr))
        abs_deviations = np.abs(arr - median_val)
        mad_raw = float(np.median(abs_deviations))
        mad_val = max(mad_raw, 0.5)  # Enforce minimum noise floor to prevent division by zero
        std_val = float(np.std(arr))

        # Robust Z-score: (x - median) / (1.4826 * MAD)
        denom = 1.4826 * mad_val
        robust_z = (self._latest_energy - median_val) / denom if denom > 1e-4 else 0.0

        # Normal activity bounds: [median - 2.5 * MAD, median + 2.5 * MAD]
        norm_min = max(0.0, median_val - (2.5 * denom))
        norm_max = max(norm_min + 1.0, median_val + (2.5 * denom))

        return {
            "camera_id": self.camera_id,
            "roi_id": self.roi_id,
            "roi_name": self.roi_name,
            "roi_version": self.roi_version,
            "region_type": self.region_type,
            "sensitivity": self.sensitivity,
            "learning_status": status,
            "confidence": confidence,
            "observations": n,
            "total_observations": self._total_observations,
            "current_motion_energy": round(self._latest_energy, 2),
            "rolling_median": round(median_val, 2),
            "mad": round(mad_val, 2),
            "std": round(std_val, 2),
            "ema": ema_val,
            "robust_z_score": round(float(robust_z), 2),
            "normal_range_min": round(norm_min, 2),
            "normal_range_max": round(norm_max, 2),
            "version_reset_count": self._version_reset_count,
            "last_updated": self._last_updated_iso,
        }

    def reset(self) -> None:
        """Reset history and learning state for this ROI."""
        with self._lock:
            self._history.clear()
            self._timestamps.clear()
            self._ema = None
            self._latest_energy = 0.0
            self._total_observations = 0
            log.info("Reset baseline tracker for ROI [%s] on camera [%s].", self.roi_id, self.camera_id)


class ROIBaselineManager:
    """
    Registry and lifecycle coordinator for all per-ROI baseline trackers across cameras.
    Thread-safe with clean eviction of deleted ROI trackers.
    """

    def __init__(self, default_min_ready: int = 40, history_capacity: int = 200):
        self.default_min_ready = default_min_ready
        self.history_capacity = history_capacity
        self._trackers: Dict[Tuple[str, str], ROIBaselineTracker] = {}
        self._lock = threading.RLock()

    def get_or_create_tracker(
        self,
        camera_id: str,
        roi_id: str,
        roi_name: str = "",
        roi_version: int = 1,
        region_type: str = RegionType.MONITORED.value,
        sensitivity: float = 1.0,
    ) -> ROIBaselineTracker:
        """Fetch or lazily instantiate an isolated baseline tracker for a (camera_id, roi_id) pair."""
        key = (camera_id, roi_id)
        with self._lock:
            if key not in self._trackers:
                self._trackers[key] = ROIBaselineTracker(
                    camera_id=camera_id,
                    roi_id=roi_id,
                    roi_name=roi_name,
                    roi_version=roi_version,
                    region_type=region_type,
                    sensitivity=sensitivity,
                    min_ready_samples=self.default_min_ready,
                    history_capacity=self.history_capacity,
                )
            return self._trackers[key]

    def update_roi_baseline(
        self,
        camera_id: str,
        roi_id: str,
        energy: float,
        is_paused: bool = False,
        is_outlier: bool = False,
        roi_version: Optional[int] = None,
        region_type: Optional[str] = None,
        sensitivity: Optional[float] = None,
        roi_name: Optional[str] = None,
        epoch: Optional[float] = None,
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Ingest a sample into the corresponding ROI baseline tracker."""
        tracker = self.get_or_create_tracker(
            camera_id=camera_id,
            roi_id=roi_id,
            roi_name=roi_name or roi_id,
            roi_version=roi_version or 1,
            region_type=region_type or RegionType.MONITORED.value,
            sensitivity=sensitivity or 1.0,
        )
        return tracker.update(
            energy=energy,
            is_paused=is_paused,
            is_outlier=is_outlier,
            roi_version=roi_version,
            region_type=region_type,
            sensitivity=sensitivity,
            roi_name=roi_name,
            epoch=epoch,
            timestamp=timestamp,
        )

    def get_roi_baseline(self, camera_id: str, roi_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve current baseline statistics for a specific ROI, or None if not initialized."""
        key = (camera_id, roi_id)
        with self._lock:
            if key in self._trackers:
                return self._trackers[key].get_stats()
            return None

    def reset_roi_baseline(self, camera_id: str, roi_id: str) -> bool:
        """Reset the baseline tracker for an individual ROI."""
        key = (camera_id, roi_id)
        with self._lock:
            if key in self._trackers:
                self._trackers[key].reset()
                return True
            return False

    def reset_camera_roi_baselines(self, camera_id: str) -> int:
        """Reset all ROI baselines associated with a camera."""
        with self._lock:
            count = 0
            for (cid, rid), tracker in self._trackers.items():
                if cid == camera_id:
                    tracker.reset()
                    count += 1
            return count

    def evict_deleted_roi(self, camera_id: str, roi_id: str) -> bool:
        """Safely delete cached tracker memory when an ROI is deleted from database."""
        key = (camera_id, roi_id)
        with self._lock:
            if key in self._trackers:
                del self._trackers[key]
                return True
            return False

    def list_camera_baselines(self, camera_id: str) -> List[Dict[str, Any]]:
        """List all active ROI baseline snapshots for a given camera."""
        with self._lock:
            return [
                t.get_stats()
                for (cid, rid), t in self._trackers.items()
                if cid == camera_id
            ]

    def get_summary(self) -> Dict[str, Any]:
        """Aggregate summary of all ROI baselines across the system."""
        with self._lock:
            total_trackers = len(self._trackers)
            ready_count = sum(1 for t in self._trackers.values() if t.get_stats()["learning_status"] == ROIBaselineLearningStatus.READY.value)
            learning_count = sum(1 for t in self._trackers.values() if t.get_stats()["learning_status"] == ROIBaselineLearningStatus.LEARNING.value)
            init_count = sum(1 for t in self._trackers.values() if t.get_stats()["learning_status"] == ROIBaselineLearningStatus.INIT.value)
            excluded_count = sum(1 for t in self._trackers.values() if t.get_stats()["learning_status"] == ROIBaselineLearningStatus.EXCLUDED.value)

            return {
                "total_roi_baselines": total_trackers,
                "ready": ready_count,
                "learning": learning_count,
                "initializing": init_count,
                "excluded": excluded_count,
            }


# Default singleton instance
roi_baseline_manager = ROIBaselineManager()

