"""
api/motion_energy.py
====================
Stage 12.3.2: Quantitative Motion Energy Calculation and Temporal Activity Analysis.

Components:
  1. MotionEnergyCalculator:
     - Pure computational engine quantifying movement intensity from frame-differencing artifacts.
     - Computes Motion Pixel Percentage, Normalized Motion Energy (0-100), Region Analysis,
       and Motion Intensity Classification.
     - Scientific note: High motion energy reflects spatial and temporal pixel variation;
       it does NOT imply suspicious behavior, intrusion, or an emergency.

  2. TemporalActivityAnalyzer:
     - Independent rolling history tracker per camera feed (~5 FPS, 60-second window, max 300 samples).
     - Calculates moving averages (5s, 15s, 30s, 60s), activity trends (INCREASING, DECREASING, STABLE),
       continuous movement duration, active time, state transitions, and variability statistics.
     - Thread-safe and resilient to empty/sparse sample buffers and camera disconnections.
"""

from __future__ import annotations

import collections
import dataclasses
import datetime
import logging
import math
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger("sih26187.motion_energy")


@dataclasses.dataclass
class MotionSample:
    """A single timestamped sample in a camera's temporal activity history."""
    timestamp: str
    epoch: float
    camera_id: str
    motion_percentage: float
    motion_energy: float
    motion_intensity: str
    contour_count: int
    motion_detected: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "epoch": round(self.epoch, 3),
            "camera_id": self.camera_id,
            "motion_percentage": round(self.motion_percentage, 2),
            "motion_energy": round(self.motion_energy, 1),
            "motion_intensity": self.motion_intensity,
            "contour_count": self.contour_count,
            "motion_detected": self.motion_detected,
        }


class MotionEnergyCalculator:
    """
    Dedicated engine for calculating quantitative motion energy and spatial region metrics.
    Decoupled from video capture and threading.
    """

    # Default configurable intensity classification thresholds
    DEFAULT_THRESHOLDS = {
        "minimal": 5.0,
        "low": 20.0,
        "moderate": 50.0,
        # > 50.0 is High
    }

    def __init__(
        self,
        thresholds: Optional[Dict[str, float]] = None,
        spatial_saturation_pct: float = 20.0,
        spatial_weight: float = 0.6,
        intensity_weight: float = 0.4,
    ):
        """
        Initialize calculator with configurable scoring parameters.

        Args:
            thresholds: Energy score boundaries for Minimal, Low, Moderate, High.
            spatial_saturation_pct: Percentage of moving pixels where spatial factor reaches 1.0.
            spatial_weight: Relative weight of moving pixel fraction in energy score.
            intensity_weight: Relative weight of average difference intensity in energy score.
        """
        self.thresholds = thresholds or dict(self.DEFAULT_THRESHOLDS)
        self.spatial_saturation_pct = max(1.0, float(spatial_saturation_pct))
        self.spatial_weight = float(spatial_weight)
        self.intensity_weight = float(intensity_weight)

    def calculate_motion_percentage(self, moving_pixels: int, total_pixels: int) -> float:
        """
        Calculate the percentage of pixels classified as foreground motion.
        Formula: (Moving Pixels / Total Pixels) * 100
        """
        if total_pixels <= 0 or moving_pixels <= 0:
            return 0.0
        pct = (float(moving_pixels) / float(total_pixels)) * 100.0
        return round(min(100.0, max(0.0, pct)), 2)

    def calculate_normalized_energy(
        self,
        diff: Optional[np.ndarray],
        mask: Optional[np.ndarray],
        total_pixels: int,
        motion_percentage: float,
    ) -> float:
        """
        Calculate normalized motion energy score strictly bounded between 0.0 and 100.0.

        Methodology:
          1. If no moving pixels are present in mask, energy is strictly 0.0.
          2. Spatial Factor S = min(1.0, motion_percentage / spatial_saturation_pct).
          3. Intensity Factor I = mean(diff[mask > 0]) / 255.0.
             (Measures average magnitude of pixel change among moving pixels).
          4. Combined Energy = min(100.0, (w_spatial * S + w_intensity * I) * 100.0).

        This formulation guarantees:
          - Strict boundedness: [0.0, 100.0]
          - Monotonicity: increases with both spatial extent and movement vigor.
          - Noise resistance: subtle single-pixel jitter yields near-zero energy.
        """
        if diff is None or mask is None or total_pixels <= 0 or motion_percentage <= 0.0:
            return 0.0

        moving_pixel_count = int(cv2.countNonZero(mask)) if isinstance(mask, np.ndarray) else 0
        if moving_pixel_count == 0:
            return 0.0

        # Spatial factor [0.0, 1.0]
        spatial_factor = min(1.0, motion_percentage / self.spatial_saturation_pct)

        # Intensity factor [0.0, 1.0] from mean absolute pixel differences
        try:
            active_diffs = diff[mask > 0]
            if len(active_diffs) > 0:
                mean_diff = float(np.mean(active_diffs))
            else:
                mean_diff = 0.0
        except Exception:
            mean_diff = 0.0

        intensity_factor = min(1.0, max(0.0, mean_diff / 255.0))

        # Weighted combination
        raw_score = (self.spatial_weight * spatial_factor + self.intensity_weight * intensity_factor) * 100.0
        score = min(100.0, max(0.0, raw_score))
        return round(score, 1)

    def analyze_regions(
        self,
        contours: List[np.ndarray],
        total_frame_area: float,
    ) -> Dict[str, Any]:
        """
        Analyze spatial geometry of detected motion contours.

        Returns:
            - contour_count: Number of valid moving regions.
            - total_contour_area: Sum of moving contour areas in pixels.
            - largest_region_area: Area of largest moving region.
            - average_region_area: Average area across valid regions.
            - region_density: Ratio of moving contour area to total frame area (percentage).
        """
        contour_count = len(contours)
        if contour_count == 0 or total_frame_area <= 0:
            return {
                "contour_count": 0,
                "total_contour_area": 0.0,
                "largest_region_area": 0.0,
                "average_region_area": 0.0,
                "region_density": 0.0,
            }

        areas = [float(cv2.contourArea(c)) for c in contours]
        total_area = sum(areas)
        largest_area = max(areas) if areas else 0.0
        avg_area = (total_area / float(contour_count)) if contour_count > 0 else 0.0
        density = min(100.0, max(0.0, (total_area / float(total_frame_area)) * 100.0))

        return {
            "contour_count": contour_count,
            "total_contour_area": round(total_area, 1),
            "largest_region_area": round(largest_area, 1),
            "average_region_area": round(avg_area, 1),
            "region_density": round(density, 2),
        }

    def classify_intensity(self, energy_score: float) -> str:
        """
        Classify quantitative energy score into descriptive intensity categories:
          - 0 to 5: Minimal
          - >5 to 20: Low
          - >20 to 50: Moderate
          - >50 to 100: High

        Engineering Note:
          These thresholds describe movement amplitude relative to a static CCTV baseline.
          High motion MUST NEVER automatically be interpreted as intrusion, violence,
          or an incident.
        """
        score = max(0.0, float(energy_score))
        if score <= self.thresholds["minimal"]:
            return "Minimal"
        elif score <= self.thresholds["low"]:
            return "Low"
        elif score <= self.thresholds["moderate"]:
            return "Moderate"
        else:
            return "High"

    def compute_all(
        self,
        diff: Optional[np.ndarray],
        mask: Optional[np.ndarray],
        contours: List[np.ndarray],
        total_pixels: int,
    ) -> Dict[str, Any]:
        """Compute full quantitative motion metrics in a single pass."""
        moving_pixels = int(cv2.countNonZero(mask)) if (mask is not None and isinstance(mask, np.ndarray)) else 0
        motion_pct = self.calculate_motion_percentage(moving_pixels, total_pixels)
        energy = self.calculate_normalized_energy(diff, mask, total_pixels, motion_pct)
        intensity = self.classify_intensity(energy)
        region_stats = self.analyze_regions(contours, float(total_pixels))

        return {
            "motion_percentage": motion_pct,
            "motion_energy": energy,
            "motion_intensity": intensity,
            "motion_pixel_count": moving_pixels,
            **region_stats,
        }


class TemporalActivityAnalyzer:
    """
    Maintains independent rolling historical activity metrics for an individual camera.
    Computes moving averages, temporal trends, continuous duration, and variability statistics.
    """

    def __init__(
        self,
        camera_id: str,
        history_window_sec: float = 60.0,
        max_samples: int = 300,
        trend_threshold: float = 2.5,
    ):
        """
        Args:
            camera_id: Unique camera identifier.
            history_window_sec: Maximum time window for moving averages (default 60s).
            max_samples: Maximum capacity for bounded deque (default 300 samples = ~60s at 5 FPS).
            trend_threshold: Energy difference required to classify INCREASING vs DECREASING.
        """
        self.camera_id = camera_id
        self.history_window_sec = float(history_window_sec)
        self.max_samples = max(10, int(max_samples))
        self.trend_threshold = float(trend_threshold)

        self._history: Deque[MotionSample] = collections.deque(maxlen=self.max_samples)
        self._lock = threading.Lock()

        # Continuous duration tracking
        self._continuous_start_epoch: Optional[float] = None
        self._current_continuous_duration: float = 0.0
        self._last_active_epoch: Optional[float] = None
        self._last_motion_iso: Optional[str] = None
        self._was_active: bool = False
        self._state_transitions: int = 0

    def add_sample(
        self,
        motion_percentage: float,
        motion_energy: float,
        motion_intensity: str,
        contour_count: int,
        motion_detected: bool,
        timestamp: Optional[str] = None,
        epoch: Optional[float] = None,
    ) -> MotionSample:
        """
        Record a new sample in the camera's rolling history and update duration tracking.
        Thread-safe.
        """
        now_epoch = epoch if epoch is not None else time.time()
        now_iso = timestamp if timestamp is not None else datetime.datetime.now().isoformat()

        sample = MotionSample(
            timestamp=now_iso,
            epoch=now_epoch,
            camera_id=self.camera_id,
            motion_percentage=float(motion_percentage),
            motion_energy=float(motion_energy),
            motion_intensity=motion_intensity,
            contour_count=int(contour_count),
            motion_detected=bool(motion_detected),
        )

        with self._lock:
            self._history.append(sample)

            # Update duration and transition tracking
            is_active = bool(motion_detected or motion_energy > 5.0)

            if is_active:
                if not self._was_active:
                    self._state_transitions += 1
                    self._continuous_start_epoch = now_epoch

                if self._continuous_start_epoch is not None:
                    self._current_continuous_duration = max(0.0, now_epoch - self._continuous_start_epoch)

                self._last_active_epoch = now_epoch
                self._last_motion_iso = now_iso
            else:
                if self._was_active:
                    self._state_transitions += 1
                self._continuous_start_epoch = None
                self._current_continuous_duration = 0.0

            self._was_active = is_active

        return sample

    def get_moving_averages(self, now_epoch: Optional[float] = None) -> Dict[str, float]:
        """
        Calculate rolling moving averages for 5s, 15s, 30s, and 60s windows.
        Returns 0.0 for windows with no samples.
        """
        now = now_epoch if now_epoch is not None else time.time()
        windows = [5, 15, 30, 60]
        results = {}

        with self._lock:
            samples = list(self._history)

        for w in windows:
            w_samples = [s.motion_energy for s in samples if (now - s.epoch) <= w]
            if w_samples:
                results[f"ma_{w}s"] = round(float(sum(w_samples) / len(w_samples)), 1)
            else:
                results[f"ma_{w}s"] = 0.0

        return results

    def get_activity_trend(self, now_epoch: Optional[float] = None) -> str:
        """
        Classify temporal activity trend based on short-term vs mid-term moving averages:
          - INCREASING: Recent activity (5s) significantly exceeds baseline (15s).
          - DECREASING: Recent activity (5s) significantly lower than baseline (15s).
          - STABLE: Minor fluctuations within tolerance.
          - INSUFFICIENT_DATA: Fewer than 10 samples in buffer.
        """
        with self._lock:
            count = len(self._history)
            if count < 10:
                return "INSUFFICIENT_DATA"

        ma = self.get_moving_averages(now_epoch)
        ma_5s = ma.get("ma_5s", 0.0)
        ma_15s = ma.get("ma_15s", 0.0)

        delta = ma_5s - ma_15s
        if delta >= self.trend_threshold:
            return "INCREASING"
        elif delta <= -self.trend_threshold:
            return "DECREASING"
        else:
            return "STABLE"

    def get_duration_metrics(self, now_epoch: Optional[float] = None) -> Dict[str, Any]:
        """
        Retrieve continuous movement duration, active time in rolling window,
        and state transition counts.
        """
        now = now_epoch if now_epoch is not None else time.time()

        with self._lock:
            samples = [s for s in self._history if (now - s.epoch) <= self.history_window_sec]
            continuous_dur = round(self._current_continuous_duration, 1)
            transitions = self._state_transitions
            last_iso = self._last_motion_iso

        # Calculate active time within 60s window
        if samples:
            active_count = sum(1 for s in samples if s.motion_detected or s.motion_energy > 5.0)
            time_span = max(1.0, min(self.history_window_sec, now - samples[0].epoch))
            active_time_60s = round(float(active_count / len(samples)) * time_span, 1)
        else:
            active_time_60s = 0.0

        return {
            "continuous_motion_duration": continuous_dur,
            "active_time_60s": active_time_60s,
            "state_transitions": transitions,
            "last_motion_timestamp": last_iso,
        }

    def get_variability(self, now_epoch: Optional[float] = None) -> Dict[str, float]:
        """
        Calculate statistical variability of motion energy across the rolling window:
        mean, std_dev, min, max, and energy range.
        Handles empty or small histories gracefully.
        """
        now = now_epoch if now_epoch is not None else time.time()

        with self._lock:
            samples = [s.motion_energy for s in self._history if (now - s.epoch) <= self.history_window_sec]

        if not samples:
            return {
                "mean_energy": 0.0,
                "std_energy": 0.0,
                "min_energy": 0.0,
                "max_energy": 0.0,
                "energy_range": 0.0,
            }

        mean_val = float(np.mean(samples))
        std_val = float(np.std(samples)) if len(samples) > 1 else 0.0
        min_val = float(np.min(samples))
        max_val = float(np.max(samples))

        return {
            "mean_energy": round(mean_val, 1),
            "std_energy": round(std_val, 1),
            "min_energy": round(min_val, 1),
            "max_energy": round(max_val, 1),
            "energy_range": round(max_val - min_val, 1),
        }

    def get_history(self, window_seconds: int = 60, now_epoch: Optional[float] = None) -> List[Dict[str, Any]]:
        """
        Retrieve chronological historical samples for a specified time window
        (e.g., 5s, 15s, 30s, 60s).
        """
        now = now_epoch if now_epoch is not None else time.time()
        win = max(1, int(window_seconds))

        with self._lock:
            filtered = [s.to_dict() for s in self._history if (now - s.epoch) <= win]

        return filtered

    def get_activity_summary(self, now_epoch: Optional[float] = None) -> Dict[str, Any]:
        """
        Retrieve comprehensive summary combining moving averages, trend,
        duration, and variability metrics.
        """
        now = now_epoch if now_epoch is not None else time.time()

        with self._lock:
            latest = self._history[-1] if self._history else None

        current_energy = latest.motion_energy if latest else 0.0
        current_intensity = latest.motion_intensity if latest else "Minimal"

        ma = self.get_moving_averages(now)
        trend = self.get_activity_trend(now)
        durations = self.get_duration_metrics(now)
        variability = self.get_variability(now)

        return {
            "camera_id": self.camera_id,
            "timestamp": latest.timestamp if latest else datetime.datetime.now().isoformat(),
            "current_energy": current_energy,
            "current_intensity": current_intensity,
            "moving_averages": ma,
            "activity_trend": trend,
            **durations,
            "variability": variability,
        }

    def reset(self) -> None:
        """Reset historical buffer and tracking state."""
        with self._lock:
            self._history.clear()
            self._continuous_start_epoch = None
            self._current_continuous_duration = 0.0
            self._last_active_epoch = None
            self._last_motion_iso = None
            self._was_active = False
            self._state_transitions = 0
            log.info("Temporal history reset for camera '%s'.", self.camera_id)

