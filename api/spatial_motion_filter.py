"""
api/spatial_motion_filter.py
============================
Stage 12.3.7: Spatial Motion Filtering & ROI Intelligence Engine.

Provides OpenCV polygon mask generation, multi-region priority resolution,
and independent per-ROI quantitative motion analytics.

Priority Rules:
  1. EXCLUDED regions strictly suppress motion pixels, even if overlapping
     with MONITORED, LOW_PRIORITY, or HIGH_PRIORITY zones.
  2. If any MONITORED / HIGH_PRIORITY / LOW_PRIORITY region is enabled,
     pixels outside all monitored polygons are masked out.
  3. If only EXCLUDED regions exist, the entire frame outside the excluded
     zones remains monitored.
  4. Masks are cached by (camera_id, width, height, roi_id, version) to avoid
     redundant per-frame polygon rasterization.
  5. Per-ROI motion energy and activity statistics are tracked separately from
     camera-wide baseline metrics.
"""

import collections
import datetime
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from api.roi_manager import CameraROI, RegionType, ROIManager, roi_manager as default_roi_manager

log = logging.getLogger("sih26187.spatial_filter")

# BGR color palette for ROI visualization (Strictly NO RED)
# MONITORED: Emerald Green (#10b981) -> BGR (129, 185, 16)
# EXCLUDED: Cyan (#06b6d4) -> BGR (212, 182, 6)
# LOW_PRIORITY: Amber (#f59e0b) -> BGR (11, 158, 245)
# HIGH_PRIORITY: Orange (#f97316) -> BGR (22, 115, 249)
REGION_COLOR_MAP_BGR = {
    RegionType.MONITORED.value: (129, 185, 16),
    RegionType.EXCLUDED.value: (212, 182, 6),
    RegionType.LOW_PRIORITY.value: (11, 158, 245),
    RegionType.HIGH_PRIORITY.value: (22, 115, 249),
}

REGION_COLOR_HEX = {
    RegionType.MONITORED.value: "#10b981",
    RegionType.EXCLUDED.value: "#06b6d4",
    RegionType.LOW_PRIORITY.value: "#f59e0b",
    RegionType.HIGH_PRIORITY.value: "#f97316",
}


class ROITracker:
    """Maintains independent temporal activity history and trend statistics for a single ROI."""

    def __init__(
        self,
        roi_id: str = "",
        camera_id: str = "",
        history_capacity: int = 120,
        max_history: Optional[int] = None,
    ):
        self.roi_id = roi_id
        self.camera_id = camera_id
        eff_cap = max_history if max_history is not None else history_capacity
        self.history_capacity = max(10, int(eff_cap))
        self._energy_history: collections.deque = collections.deque(maxlen=self.history_capacity)
        self._timestamps: collections.deque = collections.deque(maxlen=self.history_capacity)
        self._continuous_active_start: Optional[float] = None
        self._active_duration_sec: float = 0.0
        self._last_active_epoch: Optional[float] = None
        self._last_active_iso: Optional[str] = None
        self._total_activations: int = 0
        self._latest_stats: Dict[str, Any] = {}
        self._lock = threading.Lock()

    def update(
        self,
        motion_energy: float,
        motion_percentage: float,
        pixel_count: int,
        roi_area: int,
        motion_detected: bool,
        epoch: Optional[float] = None,
        iso_timestamp: Optional[str] = None,
    ) -> Dict[str, Any]:
        now_epoch = epoch if epoch is not None else time.time()
        now_iso = iso_timestamp if iso_timestamp is not None else datetime.datetime.now().isoformat()

        with self._lock:
            self._energy_history.append(float(motion_energy))
            self._timestamps.append(now_epoch)

            if motion_detected:
                if self._continuous_active_start is None:
                    self._continuous_active_start = now_epoch
                    self._total_activations += 1
                self._active_duration_sec = round(now_epoch - self._continuous_active_start, 2)
                self._last_active_epoch = now_epoch
                self._last_active_iso = now_iso
            else:
                self._continuous_active_start = None
                self._active_duration_sec = 0.0

            # Trend calculation (linear regression slope over recent samples)
            samples = list(self._energy_history)
            if len(samples) >= 6:
                recent = samples[-6:]
                x = np.arange(len(recent))
                y = np.array(recent)
                slope, _ = np.polyfit(x, y, 1)
                if slope > 0.6:
                    trend = "INCREASING"
                elif slope < -0.6:
                    trend = "DECREASING"
                else:
                    trend = "STABLE"
            else:
                trend = "STABLE"

            # Rolling baseline deviation
            baseline_mean = float(np.mean(samples)) if samples else 0.0
            deviation = motion_energy - baseline_mean

            # Intensity classification
            if motion_energy >= 70.0:
                intensity = "Surge"
            elif motion_energy >= 40.0:
                intensity = "High"
            elif motion_energy >= 20.0:
                intensity = "Moderate"
            elif motion_energy >= 8.0:
                intensity = "Low"
            else:
                intensity = "Minimal"

            # Anomaly classification for this ROI
            is_anomaly = bool(motion_detected and (motion_energy >= 45.0 or self._active_duration_sec >= 12.0))
            anomaly_class = "SUSPICIOUS_MOTION" if is_anomaly else "NORMAL"

            self._latest_stats = {
                "roi_id": self.roi_id,
                "camera_id": self.camera_id,
                "timestamp": now_iso,
                "motion_detected": motion_detected,
                "motion_energy": round(float(motion_energy), 2),
                "motion_percentage": round(float(motion_percentage), 2),
                "pixel_count": int(pixel_count),
                "roi_area": int(roi_area),
                "roi_area_pixels": int(roi_area),
                "motion_intensity": intensity,
                "active_duration_sec": self._active_duration_sec,
                "continuous_active_duration_sec": self._active_duration_sec,
                "samples_count": len(self._energy_history),
                "activity_trend": trend,
                "baseline_deviation": round(float(deviation), 2),
                "anomaly_classification": anomaly_class,
                "last_active_timestamp": self._last_active_iso,
                "total_activations": self._total_activations,
            }
            return dict(self._latest_stats)

    def get_latest_stats(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._latest_stats)


class SpatialMotionFilter:
    """
    OpenCV mask generator, multi-region priority combiner, and spatial motion filter.
    Maintains thread-safe mask caching and per-ROI activity trackers.
    """

    def __init__(self, roi_manager: Optional[ROIManager] = None, manager: Optional[ROIManager] = None):
        self.roi_manager = roi_manager or manager or default_roi_manager
        self._mask_cache: Dict[Tuple[str, str, int, int, int, bool], np.ndarray] = {}
        self._pixel_count_cache: Dict[Tuple[str, str, int, int, int, bool], int] = {}
        self._composite_cache: Dict[Tuple[str, int, int, int], Tuple[Optional[np.ndarray], Dict[str, np.ndarray]]] = {}
        self._roi_trackers: Dict[str, ROITracker] = {}
        self._last_known_versions: Dict[str, int] = {}
        self._lock = threading.RLock()

    def _get_or_create_tracker(self, camera_id: str, roi_id: str) -> ROITracker:
        key = f"{camera_id}_{roi_id}"
        if key not in self._roi_trackers:
            self._roi_trackers[key] = ROITracker(roi_id=roi_id, camera_id=camera_id)
        return self._roi_trackers[key]

    def _get_roi_mask(self, roi: CameraROI, width: int, height: int) -> np.ndarray:
        """Returns binary uint8 polygon mask (cached by ROI version)."""
        cache_key = (roi.camera_id, roi.roi_id, width, height, roi.version, roi.enabled)
        with self._lock:
            if cache_key in self._mask_cache:
                return self._mask_cache[cache_key]

        mask = np.zeros((height, width), dtype=np.uint8)
        if roi.enabled and len(roi.polygon) >= 3:
            pts = np.array(
                [[int(p[0] * width), int(p[1] * height)] for p in roi.polygon],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [pts], 255)

        with self._lock:
            self._mask_cache[cache_key] = mask
        return mask

    def invalidate_cache(self, camera_id: Optional[str] = None) -> None:
        """Invalidate mask cache for a specific camera or all cameras."""
        with self._lock:
            if camera_id is not None:
                self._mask_cache = {k: v for k, v in self._mask_cache.items() if k[0] != camera_id}
                self._pixel_count_cache = {k: v for k, v in self._pixel_count_cache.items() if k[0] != camera_id}
                self._composite_cache = {k: v for k, v in self._composite_cache.items() if k[0] != camera_id}
                self._last_known_versions.pop(camera_id, None)
            else:
                self._mask_cache.clear()
                self._pixel_count_cache.clear()
                self._composite_cache.clear()
                self._last_known_versions.clear()

    def build_effective_mask(
        self,
        camera_id: str,
        width: int,
        height: int,
        rois: Optional[List[CameraROI]] = None,
    ) -> Tuple[Optional[np.ndarray], Dict[str, np.ndarray]]:
        """
        Builds composite effective analysis mask for the camera according to overlap priority rules.

        Returns:
            (effective_mask, per_roi_masks_dict)
            If no ROIs exist, effective_mask is None (full frame analyzed).
        """
        curr_ver = self.roi_manager.get_config_version(camera_id)
        composite_key = (camera_id, width, height, curr_ver)

        with self._lock:
            if rois is None and composite_key in self._composite_cache:
                return self._composite_cache[composite_key]

        roi_list = rois if rois is not None else self.roi_manager.list_rois(camera_id, enabled_only=True)
        if not roi_list:
            with self._lock:
                if rois is None:
                    self._composite_cache[composite_key] = (None, {})
            return None, {}

        # Invalidate stale cache if camera configuration version changed
        with self._lock:
            if self._last_known_versions.get(camera_id, 0) != curr_ver:
                # Flush cache entries for this camera
                self._mask_cache = {k: v for k, v in self._mask_cache.items() if k[0] != camera_id}
                self._pixel_count_cache = {k: v for k, v in self._pixel_count_cache.items() if k[0] != camera_id}
                self._composite_cache = {k: v for k, v in self._composite_cache.items() if k[0] != camera_id}
                self._last_known_versions[camera_id] = curr_ver

        per_roi_masks: Dict[str, np.ndarray] = {}
        monitored_masks: List[np.ndarray] = []
        excluded_masks: List[np.ndarray] = []

        for roi in roi_list:
            rmask = self._get_roi_mask(roi, width, height)
            per_roi_masks[roi.roi_id] = rmask

            if roi.region_type == RegionType.EXCLUDED.value:
                excluded_masks.append(rmask)
            else:
                monitored_masks.append(rmask)

        # 1. Monitored Area Resolution:
        # If explicit monitored ROIs exist, base area is their union.
        # If only excluded ROIs exist, base area is full frame (all 255).
        if monitored_masks:
            base_monitored = np.zeros((height, width), dtype=np.uint8)
            for m in monitored_masks:
                base_monitored = cv2.bitwise_or(base_monitored, m)
        else:
            base_monitored = np.full((height, width), 255, dtype=np.uint8)

        # 2. Excluded Area Resolution (Priority Rule: Excluded strictly suppresses):
        if excluded_masks:
            union_excluded = np.zeros((height, width), dtype=np.uint8)
            for e in excluded_masks:
                union_excluded = cv2.bitwise_or(union_excluded, e)
            effective_mask = cv2.bitwise_and(base_monitored, cv2.bitwise_not(union_excluded))
        else:
            effective_mask = base_monitored

        with self._lock:
            if rois is None:
                self._composite_cache[composite_key] = (effective_mask, per_roi_masks)

        return effective_mask, per_roi_masks

    def filter_motion(
        self,
        camera_id: str,
        diff: np.ndarray,
        thresh_mask: np.ndarray,
        analysis_shape: Optional[Tuple[int, int]] = None,
        rois: Optional[List[CameraROI]] = None,
    ) -> Dict[str, Any]:
        """
        Applies spatial polygon filtering to motion difference and threshold masks,
        and computes per-ROI independent motion metrics.

        Returns:
            {
                "filtered_diff": np.ndarray,
                "filtered_thresh": np.ndarray,
                "effective_mask": Optional[np.ndarray],
                "has_rois": bool,
                "rois": List[Dict[str, Any]],  # Per-ROI metrics
            }
        """
        h, w = diff.shape[:2]
        if analysis_shape:
            w, h = analysis_shape

        roi_list = rois if rois is not None else self.roi_manager.list_rois(camera_id, enabled_only=True)
        if not roi_list:
            return {
                "filtered_diff": diff,
                "filtered_thresh": thresh_mask,
                "effective_mask": None,
                "has_rois": False,
                "rois": [],
            }

        effective_mask, per_roi_masks = self.build_effective_mask(camera_id, w, h, rois=roi_list)

        # Apply effective mask
        if effective_mask is not None:
            filtered_diff = cv2.bitwise_and(diff, diff, mask=effective_mask)
            filtered_thresh = cv2.bitwise_and(thresh_mask, thresh_mask, mask=effective_mask)
        else:
            filtered_diff = diff
            filtered_thresh = thresh_mask

        # Compute per-ROI independent statistics
        roi_analytics_list = []
        now_epoch = time.time()
        now_iso = datetime.datetime.now().isoformat()

        for roi in roi_list:
            rmask = per_roi_masks.get(roi.roi_id)
            if rmask is None or not roi.enabled:
                continue

            # Look up cached total pixel count for this ROI geometry
            count_key = (roi.camera_id, roi.roi_id, w, h, roi.version, roi.enabled)
            with self._lock:
                if count_key in self._pixel_count_cache:
                    roi_total_pixels = self._pixel_count_cache[count_key]
                else:
                    roi_total_pixels = max(1, int(cv2.countNonZero(rmask)))
                    self._pixel_count_cache[count_key] = roi_total_pixels

            # Intersect raw threshold with this ROI's mask
            roi_thresh = cv2.bitwise_and(thresh_mask, thresh_mask, mask=rmask)
            roi_motion_pixels = int(cv2.countNonZero(roi_thresh))
            roi_motion_pct = (roi_motion_pixels / roi_total_pixels) * 100.0

            # Mean pixel intensity delta in ROI
            roi_diff = cv2.bitwise_and(diff, diff, mask=rmask)
            mean_intensity = float(cv2.mean(roi_diff, mask=rmask)[0])

            # Raw motion energy in ROI (0-100 scale)
            # Energy combining motion percentage and mean delta
            raw_energy = min(100.0, (roi_motion_pct * 0.6) + (mean_intensity * 1.5))
            # Scale by operator-configured sensitivity (0.1 to 2.0)
            adjusted_energy = min(100.0, raw_energy * roi.sensitivity)

            # Detection threshold (adjusted by sensitivity)
            thresh_pct = 0.4 / max(0.2, roi.sensitivity)
            roi_detected = (roi_motion_pct >= thresh_pct and roi_motion_pixels >= 25)

            # Update ROI tracker
            tracker = self._get_or_create_tracker(camera_id, roi.roi_id)
            stats = tracker.update(
                motion_energy=adjusted_energy,
                motion_percentage=roi_motion_pct,
                pixel_count=roi_motion_pixels,
                roi_area=roi_total_pixels,
                motion_detected=roi_detected,
                epoch=now_epoch,
                iso_timestamp=now_iso,
            )

            stats["name"] = roi.name
            stats["region_type"] = roi.region_type
            stats["sensitivity"] = roi.sensitivity
            stats["enabled"] = roi.enabled
            stats["color_hex"] = REGION_COLOR_HEX.get(roi.region_type, "#10b981")
            roi_analytics_list.append(stats)

        return {
            "filtered_diff": filtered_diff,
            "filtered_thresh": filtered_thresh,
            "effective_mask": effective_mask,
            "has_rois": True,
            "rois": roi_analytics_list,
        }

    def annotate_rois_on_frame(
        self,
        frame: np.ndarray,
        camera_id: str,
        roi_analytics: Optional[List[Dict[str, Any]]] = None,
        rois: Optional[List[CameraROI]] = None,
        alpha_fill: float = 0.22,
    ) -> np.ndarray:
        """
        Draws semi-transparent polygon fills, boundary strokes, and name/energy HUD pills
        on the frame. Does NOT mutate the input array.
        Uses Emerald Green, Cyan, Amber, and Orange. (Strictly NO RED).
        """
        if frame is None or frame.size == 0:
            return frame

        roi_list = rois if rois is not None else self.roi_manager.list_rois(camera_id)
        if not roi_list:
            return frame.copy()

        annotated = frame.copy()
        h, w = annotated.shape[:2]

        stats_map = {r["roi_id"]: r for r in (roi_analytics or [])}

        overlay = annotated.copy()

        # Pass 1: Semi-transparent polygon fills
        for roi in roi_list:
            if len(roi.polygon) < 3:
                continue
            color = REGION_COLOR_MAP_BGR.get(roi.region_type, (129, 185, 16))
            if not roi.enabled:
                color = (100, 116, 139)  # Dim slate for disabled

            pts = np.array(
                [[int(p[0] * w), int(p[1] * h)] for p in roi.polygon],
                dtype=np.int32,
            )
            cv2.fillPoly(overlay, [pts], color)

        cv2.addWeighted(overlay, alpha_fill, annotated, 1.0 - alpha_fill, 0, annotated)

        # Pass 2: Boundary strokes, vertices, and text labels
        for roi in roi_list:
            if len(roi.polygon) < 3:
                continue
            color = REGION_COLOR_MAP_BGR.get(roi.region_type, (129, 185, 16))
            if not roi.enabled:
                color = (100, 116, 139)

            pts = np.array(
                [[int(p[0] * w), int(p[1] * h)] for p in roi.polygon],
                dtype=np.int32,
            )

            # Draw boundary polygon line
            cv2.polylines(annotated, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)

            # Draw corner vertex dots
            for pt in pts:
                cv2.circle(annotated, tuple(pt), 4, color, -1, lineType=cv2.LINE_AA)

            # Draw HUD Label near the topmost vertex
            top_pt = pts[np.argmin(pts[:, 1])]
            lx = max(5, min(w - 180, int(top_pt[0]) - 30))
            ly = max(18, min(h - 10, int(top_pt[1]) - 8))

            st = stats_map.get(roi.roi_id, {})
            energy_val = st.get("motion_energy", 0.0)
            is_active = st.get("motion_detected", False)

            status_str = f"⚡ {energy_val:.1f}" if is_active else "IDLE"
            label_text = f"{roi.name} [{roi.region_type[:3]}] {status_str}"

            # Label badge background
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            cv2.rectangle(annotated, (lx - 2, ly - th - 3), (lx + tw + 4, ly + 4), (15, 23, 42), -1)
            cv2.rectangle(annotated, (lx - 2, ly - th - 3), (lx + tw + 4, ly + 4), color, 1)
            cv2.putText(
                annotated,
                label_text,
                (lx, ly),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )

        return annotated

    def generate_preview_overlay(
        self,
        frame: np.ndarray,
        test_polygon: List[List[float]],
        region_type: str = RegionType.MONITORED.value,
        name: str = "Preview Region",
    ) -> np.ndarray:
        """
        Renders a preview polygon on an arbitrary frame without saving to database.
        Useful for interactive drawing feedback.
        """
        temp_roi = CameraROI(
            roi_id="temp_preview",
            camera_id="preview",
            name=name,
            polygon=test_polygon,
            region_type=region_type,
            enabled=True,
        )
        return self.annotate_rois_on_frame(frame, "preview", rois=[temp_roi])

    def get_roi_analytics(self, camera_id: str) -> List[Dict[str, Any]]:
        """Returns current cached analytics for all configured ROIs of a camera."""
        rois = self.roi_manager.list_rois(camera_id)
        results = []
        for r in rois:
            tracker = self._get_or_create_tracker(camera_id, r.roi_id)
            stats = tracker.get_latest_stats()
            stats["roi_id"] = r.roi_id
            stats["camera_id"] = camera_id
            stats["name"] = r.name
            stats["region_type"] = r.region_type
            stats["sensitivity"] = r.sensitivity
            stats["enabled"] = r.enabled
            stats["color_hex"] = REGION_COLOR_HEX.get(r.region_type, "#10b981")
            results.append(stats)
        return results


# Singleton instance
spatial_motion_filter = SpatialMotionFilter(roi_manager=default_roi_manager)
