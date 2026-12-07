"""
api/motion_baseline.py
======================
Adaptive Baseline Learning Engine for Border Surveillance CCTV Feeds (Stage 12.3.3).

Maintains an independent statistical baseline per camera to capture normal activity signatures.
Uses Exponential Moving Average (EMA), rolling median, and Median Absolute Deviation (MAD)
to establish dynamic normal activity ranges while remaining robust against transient spikes.

Strict Scientific Disclaimer:
Baseline deviations represent statistical divergence from learned camera activity.
They NEVER imply intrusion, violence, criminal activity, or an emergency.
"""

import collections
import datetime
import enum
import logging
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger("sih26187.motion_baseline")


class BaselineLearningStatus(str, enum.Enum):
    """Lifecycle states of per-camera baseline learning."""
    INITIALIZING = "INITIALIZING"       # < 10 samples
    LEARNING = "LEARNING"               # 10 <= samples < min_ready_samples
    READY = "READY"                     # >= min_ready_samples
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"  # Paused or buffer empty
    PAUSED = "PAUSED"                   # Camera feed is paused


class CameraBaselineTracker:
    """
    Maintains an independent, adaptive motion baseline for an individual camera feed.
    Thread-safe and bounded in memory.
    """

    def __init__(
        self,
        camera_id: str,
        alpha: float = 0.05,
        min_ready_samples: int = 60,
        buffer_size: int = 300,
        min_samples: Optional[int] = None,
    ):
        """
        Args:
            camera_id: Unique camera identifier.
            alpha: Exponential moving average learning rate (0 < alpha <= 1.0).
            min_ready_samples: Number of observations required to reach READY status (~12s at 5 FPS).
            buffer_size: Maximum capacity of the rolling statistics deque (~60s at 5 FPS).
        """
        self.camera_id = camera_id
        self.alpha = float(max(0.001, min(1.0, alpha)))
        effective_ready = min_samples if min_samples is not None else min_ready_samples
        self.min_ready_samples = max(10, int(effective_ready))
        self.buffer_size = max(20, int(buffer_size))

        self._history: Deque[float] = collections.deque(maxlen=self.buffer_size)
        self._ema: Optional[float] = None
        self._total_observations: int = 0
        self._last_updated_epoch: Optional[float] = None
        self._last_updated_iso: Optional[str] = None
        self._is_paused: bool = False
        self._lock = threading.Lock()

    def update(
        self,
        energy: float,
        is_paused: bool = False,
        is_outlier: bool = False,
        epoch: Optional[float] = None,
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Incorporate a new motion energy observation into the camera's baseline.

        Args:
            energy: Current motion energy score (0.0 to 100.0).
            is_paused: If True, marks baseline as PAUSED and halts updates.
            is_outlier: If True, uses a dampened learning rate to prevent baseline poisoning.
            epoch: Optional custom timestamp epoch.
            timestamp: Optional ISO timestamp string.
        """
        now_epoch = epoch if epoch is not None else time.time()
        now_iso = timestamp if timestamp is not None else datetime.datetime.now().isoformat()
        clamped_energy = float(max(0.0, min(100.0, energy)))

        with self._lock:
            self._is_paused = bool(is_paused)
            self._last_updated_epoch = now_epoch
            self._last_updated_iso = now_iso

            if self._is_paused:
                return self._compute_stats_unlocked()

            self._total_observations += 1

            # Once baseline has reached minimum readiness, do not append extreme outliers
            # to the rolling median/MAD history buffer so sustained spikes cannot poison
            # the learned baseline distribution.
            if not (is_outlier and len(self._history) >= self.min_ready_samples):
                self._history.append(clamped_energy)

            # Update Exponential Moving Average (EMA)
            # EMA(t) = alpha * X(t) + (1 - alpha) * EMA(t-1)
            # If observation is a high-magnitude outlier, damp learning rate by 5x
            eff_alpha = (self.alpha / 5.0) if is_outlier else self.alpha

            if self._ema is None:
                self._ema = clamped_energy
            else:
                self._ema = (eff_alpha * clamped_energy) + ((1.0 - eff_alpha) * self._ema)

            return self._compute_stats_unlocked()

    def get_stats(self) -> Dict[str, Any]:
        """Return thread-safe current baseline statistics."""
        with self._lock:
            return self._compute_stats_unlocked()

    def get_baseline(self) -> Dict[str, Any]:
        """Alias for get_stats for test and backward compatibility."""
        return self.get_stats()

    def get_ema(self) -> float:
        """Return thread-safe current EMA baseline energy."""
        with self._lock:
            return float(self._ema if self._ema is not None else 0.0)

    def _compute_stats_unlocked(self) -> Dict[str, Any]:
        """Compute robust baseline statistics from history buffer (assumes lock is held)."""
        samples = list(self._history)
        n = len(samples)

        # Determine Learning Status
        if self._is_paused:
            status = BaselineLearningStatus.PAUSED.value
        elif n == 0:
            status = BaselineLearningStatus.INSUFFICIENT_DATA.value
        elif n < 10:
            status = BaselineLearningStatus.INITIALIZING.value
        elif n < self.min_ready_samples:
            status = BaselineLearningStatus.LEARNING.value
        else:
            status = BaselineLearningStatus.READY.value

        # Baseline Confidence: [0.0, 1.0]
        if self._is_paused or n == 0:
            confidence = 0.0
        else:
            confidence = round(min(1.0, float(n) / float(self.min_ready_samples)), 2)

        ema_val = round(self._ema, 2) if self._ema is not None else 0.0

        if n == 0:
            return {
                "camera_id": self.camera_id,
                "learning_status": status,
                "confidence": confidence,
                "observations": 0,
                "total_observations": self._total_observations,
                "ema_energy": ema_val,
                "median_energy": 0.0,
                "std_energy": 0.0,
                "mad": 0.0,
                "min_energy": 0.0,
                "max_energy": 0.0,
                "normal_range_min": 0.0,
                "normal_range_max": 0.0,
                "last_updated": self._last_updated_iso,
            }

        arr = np.array(samples, dtype=np.float32)
        median_val = float(np.median(arr))
        std_val = float(np.std(arr)) if n > 1 else 0.0
        min_val = float(np.min(arr))
        max_val = float(np.max(arr))

        # Median Absolute Deviation: MAD = median(|X_i - median(X)|)
        abs_diffs = np.abs(arr - median_val)
        mad_val = float(np.median(abs_diffs))

        # Compute Normal Activity Range:
        # Use [median - 2*MAD, median + 2*MAD] with robust fallback if MAD is zero
        if mad_val > 0.001:
            normal_min = max(0.0, median_val - (2.0 * mad_val))
            normal_max = min(100.0, median_val + (2.0 * mad_val))
        else:
            # Fallback to standard deviation or minimum nominal scale
            scale = max(std_val, 0.5)
            normal_min = max(0.0, median_val - (2.0 * scale))
            normal_max = min(100.0, median_val + (2.0 * scale))

        return {
            "camera_id": self.camera_id,
            "status": status,
            "learning_status": status,
            "confidence": confidence,
            "samples_count": n,
            "observations": n,
            "total_observations": self._total_observations,
            "baseline_ema": ema_val,
            "ema_energy": ema_val,
            "baseline_median": round(median_val, 2),
            "median_energy": round(median_val, 2),
            "baseline_std": round(std_val, 2),
            "std_energy": round(std_val, 2),
            "baseline_mad": round(mad_val, 2),
            "mad": round(mad_val, 2),
            "min_observed": round(min_val, 2),
            "min_energy": round(min_val, 2),
            "max_observed": round(max_val, 2),
            "max_energy": round(max_val, 2),
            "normal_activity_range": [round(normal_min, 2), round(normal_max, 2)],
            "normal_range_min": round(normal_min, 2),
            "normal_range_max": round(normal_max, 2),
            "last_updated": self._last_updated_iso,
        }

    def reset(self) -> None:
        """Reset learned baseline statistics and clear observation history."""
        with self._lock:
            self._history.clear()
            self._ema = None
            self._total_observations = 0
            self._last_updated_epoch = None
            self._last_updated_iso = None
            log.info("Baseline reset for camera '%s'.", self.camera_id)


class MotionBaselineManager:
    """
    Thread-safe orchestrator managing independent baseline trackers across all cameras.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        min_ready_samples: int = 60,
        buffer_size: int = 300,
    ):
        self.alpha = alpha
        self.min_ready_samples = min_ready_samples
        self.buffer_size = buffer_size
        self._trackers: Dict[str, CameraBaselineTracker] = {}
        self._lock = threading.Lock()

    def get_tracker(self, camera_id: str) -> CameraBaselineTracker:
        """Retrieve or create an independent baseline tracker for a camera."""
        with self._lock:
            if camera_id not in self._trackers:
                self._trackers[camera_id] = CameraBaselineTracker(
                    camera_id=camera_id,
                    alpha=self.alpha,
                    min_ready_samples=self.min_ready_samples,
                    buffer_size=self.buffer_size,
                )
            return self._trackers[camera_id]

    def update_baseline(
        self,
        camera_id: str,
        energy: float,
        is_paused: bool = False,
        is_outlier: bool = False,
        epoch: Optional[float] = None,
        timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Update the adaptive baseline for a camera feed."""
        tracker = self.get_tracker(camera_id)
        return tracker.update(
            energy=energy,
            is_paused=is_paused,
            is_outlier=is_outlier,
            epoch=epoch,
            timestamp=timestamp,
        )

    def get_baseline(self, camera_id: str) -> Dict[str, Any]:
        """Fetch current baseline statistics for a camera feed."""
        tracker = self.get_tracker(camera_id)
        return tracker.get_stats()

    def reset_camera_baseline(self, camera_id: str) -> Dict[str, Any]:
        """Reset learned baseline for a single camera."""
        tracker = self.get_tracker(camera_id)
        tracker.reset()
        return {"status": "ok", "camera_id": camera_id, "message": "Baseline reset successfully."}

    def reset_all_baselines(
        self,
        camera_manager: Optional[Any] = None,
        simulated_only: bool = True,
    ) -> Dict[str, Any]:
        """
        Reset baselines across cameras.
        If simulated_only=True and camera_manager is provided, strictly resets simulated feeds
        without altering physical RTSP cameras.
        """
        with self._lock:
            cids_to_reset = list(self._trackers.keys())

        if simulated_only and camera_manager is not None:
            cams = camera_manager.list_cameras()
            sim_ids = {c["camera_id"] for c in cams if c.get("is_demo", False)}
            cids_to_reset = [cid for cid in cids_to_reset if cid in sim_ids]

        for cid in cids_to_reset:
            tracker = self.get_tracker(cid)
            tracker.reset()

        log.info("Reset baselines for %d cameras (simulated_only=%s).", len(cids_to_reset), simulated_only)
        return {
            "status": "ok",
            "reset_count": len(cids_to_reset),
            "reset_cameras": cids_to_reset,
            "simulated_only": simulated_only,
        }
