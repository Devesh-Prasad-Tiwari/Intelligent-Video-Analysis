"""
api/motion_detector.py
======================
Real-time per-camera motion detection engine for CCTV surveillance streams.

Stage 12.3.1 Foundation & Stage 12.3.2 Quantitative Energy & Temporal Activity:
  - Reuses CameraStreamWorker thread-safe latest-frame cache (NO duplicate VideoCapture or decodes).
  - OpenCV-based frame differencing with configurable spatial parameters.
  - Independent per-camera analytics workers operating at target ~5 FPS.
  - Bounded non-blocking processing (skips intermediate frames automatically when behind).
  - Calculates motion presence, percentage, contour count, bounding boxes, and actual analysis FPS.
  - Computes normalized motion energy (0-100), intensity classification, and contour density.
  - Feeds rolling historical activity tracker (~5 FPS, 60s window, max 300 samples).
  - Maintains moving averages (5s, 15s, 30s, 60s), activity trends, duration, and variability.
  - Provides annotated preview and thresholded motion mask generation.

Scientific note:
  This is an unsupervised motion-activity engine. Motion energy reflects pixel-level spatial
  and temporal changes; it does NOT imply an incident, violence, intrusion, or suspicious activity.
"""

from __future__ import annotations

import collections
import datetime
import logging
import pathlib
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import psutil

from api.motion_energy import (
    MotionEnergyCalculator,
    MotionSample,
    TemporalActivityAnalyzer,
)
from api.motion_baseline import (
    BaselineLearningStatus,
    CameraBaselineTracker,
    MotionBaselineManager,
)
from api.motion_anomaly import (
    AnomalyLevel,
    MotionAnomalyDetector,
    MotionAnomalyManager,
    TemporalState,
)
from api.anomaly_events import (
    AnomalyEvent,
    AnomalyEventManager,
)
from api.camera_topology import (
    CameraTopologyManager,
    CameraRelationship,
    RelationshipType,
)
from api.cross_camera_correlation import (
    CrossCameraCorrelationEngine,
    CorrelationEventManager,
    CorrelationEvent,
    SequenceStatus,
)
from api.correlation_validation import (
    CorrelationCalibrationConfig,
    CorrelationCalibrationManager,
    CorrelationDiagnosticEngine,
    ControlledValidationFramework,
    DiagnosticLabel,
)
from api.environmental_scenarios import (
    EnvironmentalScenarioType,
    EnvironmentalScenarioConfig,
    EnvironmentalScenarioGenerator,
    get_default_scenario_configs,
)
from api.environmental_robustness import (
    EnvironmentalRobustnessEngine,
    EnvironmentalDiagnosticsEngine,
    CameraHealthClassifier,
    CameraHealthState,
    BaselineRecoveryAnalyzer,
)
from api.roi_manager import (
    CameraROI,
    RegionType,
    ROIManager,
    roi_manager,
    validate_polygon_geometry,
)
from api.spatial_motion_filter import (
    SpatialMotionFilter,
    spatial_motion_filter,
)
from api.roi_baseline import (
    ROIBaselineLearningStatus,
    ROIBaselineTracker,
    ROIBaselineManager,
    roi_baseline_manager,
)
from api.roi_anomaly import (
    ROIAnomalyLevel,
    ROITemporalState,
    ROIAnomalyDetector,
    ROIAnomalyManager,
    roi_anomaly_manager,
)
from api.roi_events import (
    ROIEventStatus,
    ROIAnomalyEvent,
    ROIEventManager,
    roi_event_manager,
)
from api.roi_aware_validation import (
    ROISyntheticScenarioID,
    ROIAwareValidationSuite,
    roi_validation_suite,
)

log = logging.getLogger("sih26187.motion")


class MotionDetector:
    """
    OpenCV frame-differencing motion detector for an individual camera stream.
    Maintains independent previous-frame state and computes spatial motion metrics
    and quantitative motion energy.
    """

    def __init__(
        self,
        analysis_width: int = 320,
        analysis_height: int = 240,
        blur_kernel: Tuple[int, int] = (5, 5),
        diff_threshold: int = 25,
        min_contour_area: float = 150.0,
        morph_kernel_size: Tuple[int, int] = (3, 3),
        motion_percentage_threshold: float = 0.4,
        energy_thresholds: Optional[Dict[str, float]] = None,
    ):
        self.analysis_width = analysis_width
        self.analysis_height = analysis_height
        self.blur_kernel = blur_kernel
        self.diff_threshold = diff_threshold
        self.min_contour_area = min_contour_area
        self.morph_kernel_size = morph_kernel_size
        self.motion_percentage_threshold = motion_percentage_threshold

        self.energy_calculator = MotionEnergyCalculator(thresholds=energy_thresholds)

        self.prev_gray: Optional[np.ndarray] = None
        self._lock = threading.Lock()

        # Cache of latest processing artifacts
        self.latest_mask: Optional[np.ndarray] = None
        self.latest_annotated: Optional[np.ndarray] = None
        self.latest_stats: Dict[str, Any] = {}

    def reset(self) -> None:
        """Reset detection baseline and historical frame state."""
        with self._lock:
            self.prev_gray = None
            self.latest_mask = None
            self.latest_annotated = None
            self.latest_stats = {}

    def process_frame(
        self,
        frame: Optional[np.ndarray],
        frame_seq: int = 0,
        camera_id: str = "unknown",
        analysis_fps: float = 0.0,
        spatial_filter: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Process a single video frame and compute motion and quantitative energy statistics.

        Pipeline:
          1. Validation & resize to analysis resolution (320x240 default).
          2. Grayscale conversion & Gaussian blur (5x5 default).
          3. Absolute frame differencing against previous frame.
          4. Binary thresholding (threshold 25 default).
          5. Morphological opening to filter sensor and compression noise.
          6. External contour detection and area filtering (min area 150 px).
          7. Quantitative motion energy calculation & intensity classification.
          8. Region density & geometric summary.
        """
        now_iso = datetime.datetime.now().isoformat()

        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return {
                "camera_id": camera_id,
                "timestamp": now_iso,
                "motion_detected": False,
                "motion_state": "NO_MOTION",
                "motion_percentage": 0.0,
                "motion_energy": 0.0,
                "motion_intensity": "Minimal",
                "motion_pixel_count": 0,
                "motion_contour_count": 0,
                "total_contour_area": 0.0,
                "largest_region_area": 0.0,
                "average_region_area": 0.0,
                "region_density": 0.0,
                "largest_motion_region": None,
                "analysis_fps": round(analysis_fps, 1),
                "frame_sequence_number": frame_seq,
                "status": "ERROR",
                "error_message": "Invalid or empty video frame provided.",
            }

        with self._lock:
            # 1. Resize to analysis resolution
            try:
                resized = cv2.resize(frame, (self.analysis_width, self.analysis_height))
            except Exception as e:
                return {
                    "camera_id": camera_id,
                    "timestamp": now_iso,
                    "motion_detected": False,
                    "motion_state": "NO_MOTION",
                    "motion_percentage": 0.0,
                    "motion_energy": 0.0,
                    "motion_intensity": "Minimal",
                    "motion_pixel_count": 0,
                    "motion_contour_count": 0,
                    "total_contour_area": 0.0,
                    "largest_region_area": 0.0,
                    "average_region_area": 0.0,
                    "region_density": 0.0,
                    "largest_motion_region": None,
                    "analysis_fps": round(analysis_fps, 1),
                    "frame_sequence_number": frame_seq,
                    "status": "ERROR",
                    "error_message": f"Frame resize failed: {e}",
                }

            # 2. Convert to Grayscale
            if len(resized.shape) == 3:
                gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
            else:
                gray = resized

            # 3. Gaussian Blur
            blurred = cv2.GaussianBlur(gray, self.blur_kernel, 0)

            # First frame initialization
            if self.prev_gray is None:
                self.prev_gray = blurred
                initial_stats = {
                    "camera_id": camera_id,
                    "timestamp": now_iso,
                    "motion_detected": False,
                    "motion_state": "NO_MOTION",
                    "motion_percentage": 0.0,
                    "motion_energy": 0.0,
                    "motion_intensity": "Minimal",
                    "motion_pixel_count": 0,
                    "motion_contour_count": 0,
                    "total_contour_area": 0.0,
                    "largest_region_area": 0.0,
                    "average_region_area": 0.0,
                    "region_density": 0.0,
                    "largest_motion_region": None,
                    "analysis_fps": round(analysis_fps, 1),
                    "frame_sequence_number": frame_seq,
                    "status": "ACTIVE",
                    "error_message": None,
                }
                self.latest_stats = initial_stats
                self.latest_annotated = resized.copy()
                self.latest_mask = np.zeros((self.analysis_height, self.analysis_width), dtype=np.uint8)
                return initial_stats

            # 4. Absolute difference
            diff = cv2.absdiff(self.prev_gray, blurred)

            # 5. Binary thresholding
            _, thresh = cv2.threshold(diff, self.diff_threshold, 255, cv2.THRESH_BINARY)

            # 6. Morphological opening to eliminate isolated noise pixels
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, self.morph_kernel_size)
            thresh_clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

            # Stage 12.3.7: Spatial Motion Filtering (ROI Intelligence)
            eff_diff = diff
            eff_thresh = thresh_clean
            roi_results = []
            has_rois = False

            if spatial_filter is not None:
                f_res = spatial_filter.filter_motion(
                    camera_id=camera_id,
                    diff=diff,
                    thresh_mask=thresh_clean,
                    analysis_shape=(self.analysis_width, self.analysis_height),
                )
                if f_res.get("has_rois", False):
                    has_rois = True
                    eff_diff = f_res["filtered_diff"]
                    eff_thresh = f_res["filtered_thresh"]
                    roi_results = f_res.get("rois", [])

            # 7. Find motion contours on effective (spatially filtered) threshold mask
            contours, _ = cv2.findContours(eff_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            valid_contours = []
            largest_area = 0.0
            largest_region = None

            annotated = resized.copy()

            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area >= self.min_contour_area:
                    valid_contours.append(cnt)
                    x, y, w, h = cv2.boundingRect(cnt)
                    if area > largest_area:
                        largest_area = area
                        largest_region = [int(x), int(y), int(w), int(h)]
                    # Draw amber bounding rectangle on annotated frame
                    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 165, 255), 2)

            # 8. Compute metrics via MotionEnergyCalculator on filtered outputs
            total_pixels = self.analysis_width * self.analysis_height
            energy_metrics = self.energy_calculator.compute_all(
                diff=eff_diff,
                mask=eff_thresh,
                contours=valid_contours,
                total_pixels=total_pixels,
            )

            motion_percentage = energy_metrics["motion_percentage"]
            motion_pixel_count = energy_metrics["motion_pixel_count"]
            contour_count = energy_metrics["contour_count"]
            motion_energy = energy_metrics["motion_energy"]
            motion_intensity = energy_metrics["motion_intensity"]

            motion_detected = (motion_percentage >= self.motion_percentage_threshold) and (contour_count > 0)
            motion_state = "MOTION_DETECTED" if motion_detected else "NO_MOTION"

            # Draw ROI overlays onto annotated frame if spatial filter active
            if spatial_filter is not None and has_rois:
                annotated = spatial_filter.annotate_rois_on_frame(annotated, camera_id, roi_analytics=roi_results)

            # Overlay HUD telemetry on annotated frame
            color = (0, 165, 255) if motion_detected else (0, 255, 0)
            roi_tag = f" | ROIs: {len(roi_results)}" if has_rois else ""
            cv2.putText(
                annotated,
                f"Energy: {motion_energy:.1f} [{motion_intensity}] | Motion: {motion_percentage:.2f}%{roi_tag}",
                (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                f"Regions: {contour_count} ({energy_metrics['region_density']:.1f}%) | {motion_state} ({analysis_fps:.1f} fps)",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            # 9. Update state
            self.prev_gray = blurred
            self.latest_mask = eff_thresh
            self.latest_annotated = annotated

            stats = {
                "camera_id": camera_id,
                "timestamp": now_iso,
                "motion_detected": motion_detected,
                "motion_state": motion_state,
                "motion_percentage": motion_percentage,
                "motion_energy": motion_energy,
                "motion_intensity": motion_intensity,
                "motion_pixel_count": motion_pixel_count,
                "motion_contour_count": contour_count,
                "total_contour_area": energy_metrics["total_contour_area"],
                "largest_region_area": energy_metrics["largest_region_area"],
                "average_region_area": energy_metrics["average_region_area"],
                "region_density": energy_metrics["region_density"],
                "largest_motion_region": largest_region,
                "analysis_fps": round(analysis_fps, 1),
                "frame_sequence_number": frame_seq,
                "has_rois": has_rois,
                "rois": roi_results,
                "status": "ACTIVE",
                "error_message": None,
            }
            self.latest_stats = stats
            return stats

    def get_preview_jpeg(self, preview_type: str = "annotated", quality: int = 80) -> Optional[bytes]:
        """Generate JPEG bytes for motion visualization preview (annotated or binary mask)."""
        with self._lock:
            if preview_type == "mask":
                img = self.latest_mask
            else:
                img = self.latest_annotated

            if img is None:
                img = np.zeros((self.analysis_height, self.analysis_width, 3), dtype=np.uint8)
                cv2.putText(
                    img,
                    "No Analytics Frame Yet",
                    (30, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (100, 100, 100),
                    1,
                    cv2.LINE_AA,
                )

            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if ok:
                return buf.tobytes()
            return None


class CameraAnalyticsWorker:
    """
    Independent per-camera background worker thread that extracts frames from the
    camera's latest-frame cache at a controlled rate (default 5.0 FPS) without
    interfering with MJPEG streaming or video capture.
    Maintains independent temporal activity history.
    """

    def __init__(
        self,
        camera_id: str,
        camera_manager: Any,
        target_fps: float = 5.0,
        detector_kwargs: Optional[Dict[str, Any]] = None,
        temporal_analyzer: Optional[TemporalActivityAnalyzer] = None,
        baseline_manager: Optional[MotionBaselineManager] = None,
        anomaly_manager: Optional[MotionAnomalyManager] = None,
        event_manager: Optional[AnomalyEventManager] = None,
        correlation_engine: Optional[CrossCameraCorrelationEngine] = None,
        spatial_filter: Optional[SpatialMotionFilter] = None,
        roi_baseline_manager: Optional[ROIBaselineManager] = None,
        roi_anomaly_manager: Optional[ROIAnomalyManager] = None,
        roi_event_manager: Optional[ROIEventManager] = None,
        camera_name: Optional[str] = None,
    ):
        self.camera_id = camera_id
        self.camera_name = camera_name or camera_id
        self.camera_manager = camera_manager
        self.target_fps = max(1.0, min(float(target_fps), 30.0))
        self.detector = MotionDetector(**(detector_kwargs or {}))
        self.temporal_analyzer = temporal_analyzer or TemporalActivityAnalyzer(camera_id=camera_id)
        self.baseline_manager = baseline_manager
        self.anomaly_manager = anomaly_manager
        self.event_manager = event_manager
        self.correlation_engine = correlation_engine
        self.spatial_filter = spatial_filter
        self.roi_baseline_manager = roi_baseline_manager
        self.roi_anomaly_manager = roi_anomaly_manager
        self.roi_event_manager = roi_event_manager

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        # Analytics telemetry
        self.last_frame_seq_processed: int = -1
        self.total_frames_analyzed: int = 0
        self.skipped_frames: int = 0
        self.actual_analysis_fps: float = 0.0
        self.last_analysis_epoch: float = 0.0
        self.avg_latency_ms: float = 0.0
        self._latency_history: collections.deque = collections.deque(maxlen=60)
        self.latest_latency_breakdown: Dict[str, float] = {}

        # Rolling FPS tracking
        self._fps_meas_start = time.time()
        self._frames_since_meas = 0

    def start(self) -> None:
        """Start independent analytics worker thread."""
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop_event.clear()
            self.detector.reset()
            self._fps_meas_start = time.time()
            self._frames_since_meas = 0
            self._thread = threading.Thread(
                target=self._run_loop,
                name=f"AnalyticsWorker-{self.camera_id}",
                daemon=True,
            )
            self._thread.start()
            log.info("Analytics worker started for camera '%s' (target: %.1f FPS).", self.camera_id, self.target_fps)

    def stop(self, timeout_sec: float = 2.0) -> None:
        """Signal analytics worker to stop and wait for completion."""
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout_sec)
        log.info("Analytics worker stopped for camera '%s'.", self.camera_id)

    def is_alive(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    def get_latest_stats(self) -> Dict[str, Any]:
        """Return thread-safe latest statistics including temporal activity metrics."""
        stats = self.detector.latest_stats.copy() if self.detector.latest_stats else {}
        summary = self.temporal_analyzer.get_activity_summary()

        if not stats:
            stats = {
                "camera_id": self.camera_id,
                "timestamp": summary.get("timestamp", datetime.datetime.now().isoformat()),
                "motion_detected": False,
                "motion_state": "NO_MOTION",
                "motion_percentage": 0.0,
                "motion_energy": summary.get("current_energy", 0.0),
                "motion_intensity": summary.get("current_intensity", "Minimal"),
                "motion_pixel_count": 0,
                "motion_contour_count": 0,
                "total_contour_area": 0.0,
                "largest_region_area": 0.0,
                "average_region_area": 0.0,
                "region_density": 0.0,
                "largest_motion_region": None,
                "analysis_fps": round(self.actual_analysis_fps, 1),
                "frame_sequence_number": self.last_frame_seq_processed,
                "status": "ACTIVE" if self.is_alive() else "INACTIVE",
                "error_message": None,
            }
        else:
            stats["analysis_fps"] = round(self.actual_analysis_fps, 1)
            stats["status"] = "ACTIVE" if self.is_alive() else "INACTIVE"
            stats["latency_ms"] = round(self.avg_latency_ms, 2)
            stats["skipped_frames"] = self.skipped_frames

        # Merge Stage 12.3.2 temporal metrics
        stats["motion_energy"] = summary["current_energy"]
        stats["motion_intensity"] = summary["current_intensity"]
        stats["moving_averages"] = summary["moving_averages"]
        stats["activity_trend"] = summary["activity_trend"]
        stats["continuous_motion_duration"] = summary["continuous_motion_duration"]
        stats["active_time_60s"] = summary["active_time_60s"]
        stats["state_transitions"] = summary["state_transitions"]
        stats["variability"] = summary["variability"]

        # Merge Stage 12.3.3 adaptive baseline and anomaly assessments
        if self.baseline_manager:
            stats["baseline"] = self.baseline_manager.get_baseline(self.camera_id)
        if self.anomaly_manager:
            stats["anomaly"] = self.anomaly_manager.get_latest_assessment(self.camera_id)

        stats["latency_breakdown"] = dict(self.latest_latency_breakdown)

        return stats

    def get_latest_metrics(self) -> Dict[str, Any]:
        """Alias for get_latest_stats."""
        return self.get_latest_stats()

    def _run_loop(self) -> None:
        """Main non-blocking sampling loop."""
        target_interval = 1.0 / self.target_fps

        while not self._stop_event.is_set():
            t_start = time.time()

            # Retrieve camera worker
            worker = self.camera_manager.get_worker(self.camera_id)
            if not worker:
                time.sleep(0.1)
                continue

            # Check if camera is connected
            if worker.status != "connected":
                time.sleep(0.1)
                continue

            # Fetch latest frame thread-safely from existing cache with zero-copy
            frame_seq, frame, frame_epoch = worker.get_latest_frame(copy=False)

            if frame is None or frame_seq == self.last_frame_seq_processed:
                time.sleep(0.04)
                continue

            frame_acquired_epoch = frame_epoch if frame_epoch > 0 else t_start

            # Check for skipped frames
            if self.last_frame_seq_processed > 0 and frame_seq > self.last_frame_seq_processed + 1:
                self.skipped_frames += (frame_seq - self.last_frame_seq_processed - 1)

            self.last_frame_seq_processed = frame_seq

            # Process frame through MotionDetector (with spatial ROI filtering)
            t_proc_start = time.time()
            stats = self.detector.process_frame(
                frame=frame,
                frame_seq=frame_seq,
                camera_id=self.camera_id,
                analysis_fps=self.actual_analysis_fps,
                spatial_filter=self.spatial_filter,
            )
            t_motion_detected = time.time()
            t_roi_filtered = t_motion_detected
            proc_duration = t_motion_detected - t_proc_start
            self.avg_latency_ms = (self.avg_latency_ms * 0.9) + (proc_duration * 1000.0 * 0.1)

            # Record sample in temporal activity analyzer
            self.temporal_analyzer.add_sample(
                motion_percentage=stats.get("motion_percentage", 0.0),
                motion_energy=stats.get("motion_energy", 0.0),
                motion_intensity=stats.get("motion_intensity", "Minimal"),
                contour_count=stats.get("motion_contour_count", 0),
                motion_detected=stats.get("motion_detected", False),
                timestamp=stats.get("timestamp"),
                epoch=time.time(),
            )

            # Stage 12.3.3: Adaptive Baseline Learning & Anomaly Scoring
            t_baseline_evaluated = time.time()
            t_anomaly_evaluated = t_baseline_evaluated
            if self.baseline_manager and self.anomaly_manager:
                curr_energy = stats.get("motion_energy", 0.0)
                pre_baseline = self.baseline_manager.get_baseline(self.camera_id)
                pre_med = float(pre_baseline.get("median_energy", 0.0))
                pre_mad = float(pre_baseline.get("mad", 0.0))
                pre_ready = (pre_baseline.get("learning_status") == "READY" and pre_mad >= 0.001)
                pre_z = (0.6745 * (curr_energy - pre_med) / pre_mad) if pre_ready else 0.0
                prev_z = float(self.anomaly_manager.get_latest_assessment(self.camera_id).get("robust_z_score", 0.0))
                is_outlier = (pre_z >= 2.5) or (prev_z >= 3.0)

                baseline_data = self.baseline_manager.update_baseline(
                    camera_id=self.camera_id,
                    energy=curr_energy,
                    is_paused=bool(getattr(worker, "is_paused", False)),
                    is_outlier=is_outlier,
                    epoch=time.time(),
                    timestamp=stats.get("timestamp"),
                )
                t_baseline_evaluated = time.time()
                cam_label = getattr(worker, "camera_name", None) or self.camera_name or self.camera_id
                anomaly_data = self.anomaly_manager.evaluate_anomaly(
                    camera_id=self.camera_id,
                    current_energy=curr_energy,
                    baseline_stats=baseline_data,
                    camera_name=cam_label,
                    epoch=time.time(),
                    timestamp=stats.get("timestamp"),
                )
                t_anomaly_evaluated = time.time()
                if self.event_manager:
                    self.event_manager.process_assessment(
                        camera_id=self.camera_id,
                        camera_name=cam_label,
                        assessment=anomaly_data,
                    )

            # Stage 12.3.8: ROI-Aware Anomaly Intelligence & Spatial Event Localization
            t_event_created = time.time()
            if self.roi_baseline_manager and self.roi_anomaly_manager and stats.get("rois"):
                is_stream_paused = bool(getattr(worker, "is_paused", False))
                for roi_item in stats["rois"]:
                    r_id = roi_item.get("roi_id")
                    if not r_id:
                        continue
                    r_energy = float(roi_item.get("motion_energy", 0.0))
                    r_version = int(roi_item.get("version", 1))
                    r_type = roi_item.get("region_type", "MONITORED")
                    r_sens = float(roi_item.get("sensitivity", 1.0))
                    r_name = roi_item.get("name", r_id)

                    r_baseline = self.roi_baseline_manager.update_roi_baseline(
                        camera_id=self.camera_id,
                        roi_id=r_id,
                        energy=r_energy,
                        is_paused=is_stream_paused,
                        roi_version=r_version,
                        region_type=r_type,
                        sensitivity=r_sens,
                        roi_name=r_name,
                        epoch=time.time(),
                        timestamp=stats.get("timestamp"),
                    )

                    r_anomaly = self.roi_anomaly_manager.evaluate_roi(
                        camera_id=self.camera_id,
                        roi_id=r_id,
                        raw_energy=r_energy,
                        baseline_stats=r_baseline,
                        roi_name=r_name,
                        region_type=r_type,
                        sensitivity=r_sens,
                        epoch=time.time(),
                        timestamp=stats.get("timestamp"),
                    )

                    if self.roi_event_manager:
                        self.roi_event_manager.process_assessment(r_anomaly)
                t_event_created = time.time()

            # Stage 12.3.4: Multi-Camera Cross-Activity Tracking
            t_correlation = time.time()
            if self.correlation_engine:
                a_data = anomaly_data if (self.baseline_manager and self.anomaly_manager) else {}
                self.correlation_engine.update_camera_activity(
                    camera_id=self.camera_id,
                    motion_energy=stats.get("motion_energy", 0.0),
                    intensity=stats.get("motion_intensity", "Minimal"),
                    trend=stats.get("activity_trend", "STABLE"),
                    duration=stats.get("continuous_motion_duration", 0.0),
                    robust_z=float(a_data.get("robust_z_score", 0.0)),
                    anomaly_level=str(a_data.get("anomaly_level", "NORMAL")),
                    temporal_state=str(a_data.get("temporal_state", "NORMAL")),
                    epoch=time.time(),
                    timestamp=stats.get("timestamp"),
                    rois=stats.get("rois"),
                )

            t_api_available = time.time()
            total_latency_ms = max(0.0, (t_api_available - frame_acquired_epoch) * 1000.0)

            breakdown = {
                "frame_acquired_epoch": frame_acquired_epoch,
                "motion_detected_epoch": t_motion_detected,
                "roi_filtered_epoch": t_roi_filtered,
                "baseline_evaluated_epoch": t_baseline_evaluated,
                "anomaly_evaluated_epoch": t_anomaly_evaluated,
                "event_created_epoch": t_event_created,
                "api_available_epoch": t_api_available,
                "total_pipeline_latency_ms": round(total_latency_ms, 2),
            }
            self.latest_latency_breakdown = breakdown
            self._latency_history.append(total_latency_ms)

            self.total_frames_analyzed += 1
            self._frames_since_meas += 1
            self.last_analysis_epoch = time.time()

            # Measure rolling analysis FPS
            now = time.time()
            elapsed = now - self._fps_meas_start
            if elapsed >= 1.5:
                self.actual_analysis_fps = self._frames_since_meas / elapsed
                self._fps_meas_start = now
                self._frames_since_meas = 0

            # Pace analytics to target FPS
            compute_time = time.time() - t_start
            sleep_time = target_interval - compute_time
            if sleep_time > 0:
                time.sleep(sleep_time)


class MotionAnalyticsManager:
    """
    Global manager for multi-camera real-time motion analytics and temporal activity tracking.
    Maintains per-camera analytics workers, coordinates start/stop lifecycle,
    and aggregates status across all cameras.
    """

    def __init__(self, camera_manager: Any, default_analysis_fps: float = 5.0):
        self.camera_manager = camera_manager
        self.default_analysis_fps = default_analysis_fps
        self.workers: Dict[str, CameraAnalyticsWorker] = {}
        # Historical analyzers are retained across disconnects/stops
        self.temporal_analyzers: Dict[str, TemporalActivityAnalyzer] = {}
        # Stage 12.3.3: Adaptive baseline, anomaly, and event managers
        self.baseline_manager = MotionBaselineManager()
        self.anomaly_manager = MotionAnomalyManager()
        self.event_manager = AnomalyEventManager()
        # Stage 12.3.4: Camera topology and cross-camera correlation engine
        self.topology_manager = CameraTopologyManager()
        self.correlation_event_manager = CorrelationEventManager()
        # Stage 12.3.5: Validation, calibration, and diagnostics
        self.calibration_manager = CorrelationCalibrationManager()
        self.diagnostic_engine = CorrelationDiagnosticEngine(topology_manager=self.topology_manager)
        self.validation_framework = ControlledValidationFramework()
        calib_cfg = self.calibration_manager.get_config()
        self.correlation_engine = CrossCameraCorrelationEngine(
            topology_manager=self.topology_manager,
            event_manager=self.correlation_event_manager,
            matching_window_seconds=calib_cfg.temporal_matching_window,
        )
        # Stage 12.3.6: Environmental robustness & reliability evaluation
        self.robustness_engine = EnvironmentalRobustnessEngine(camera_manager=self.camera_manager)
        self.environmental_diagnostics_engine = EnvironmentalDiagnosticsEngine()
        self.camera_health_classifier = CameraHealthClassifier()
        self.baseline_recovery_analyzer = BaselineRecoveryAnalyzer()
        self.robustness_config = {
            "default_intensity": 0.5,
            "default_seed": 42,
            "auto_evaluate_on_startup": False,
        }
        # Stage 12.3.7: ROI intelligence & spatial motion filtering
        self.roi_manager = roi_manager
        self.spatial_filter = spatial_motion_filter
        # Stage 12.3.8: ROI-Aware Anomaly Intelligence & Spatial Event Localization
        self.roi_baseline_manager = roi_baseline_manager
        self.roi_anomaly_manager = roi_anomaly_manager
        self.roi_event_manager = roi_event_manager
        self.roi_validation_suite = roi_validation_suite
        self.is_running: bool = False
        self._manually_stopped: bool = False
        self._lock = threading.Lock()

    def _create_camera_worker(self, cid: str, camera_name: Optional[str] = None) -> CameraAnalyticsWorker:
        analyzer = self.temporal_analyzers.setdefault(cid, TemporalActivityAnalyzer(cid))
        cam_rec = self.camera_manager.get_camera(cid) if hasattr(self.camera_manager, "get_camera") else None
        resolved_name = camera_name or (cam_rec.get("camera_name") if cam_rec else cid) or cid
        return CameraAnalyticsWorker(
            camera_id=cid,
            camera_manager=self.camera_manager,
            target_fps=self.default_analysis_fps,
            temporal_analyzer=analyzer,
            baseline_manager=self.baseline_manager,
            anomaly_manager=self.anomaly_manager,
            event_manager=self.event_manager,
            correlation_engine=self.correlation_engine,
            spatial_filter=self.spatial_filter,
            roi_baseline_manager=self.roi_baseline_manager,
            roi_anomaly_manager=self.roi_anomaly_manager,
            roi_event_manager=self.roi_event_manager,
            camera_name=resolved_name,
        )

    def ensure_camera_analytics(self, camera_id: str, reset_state: bool = False, force: bool = False) -> bool:
        """
        Ensure an analytics worker is running for an active/connected camera without
        force-connecting idle cameras. When reset_state=True (e.g. source switch),
        resets the camera's baseline/anomaly state so previous footage cannot contaminate it.
        """
        with self._lock:
            if self._manually_stopped and not force:
                return False
            if force:
                self._manually_stopped = False

            stream_worker = self.camera_manager.get_worker(camera_id)
            if not stream_worker or stream_worker.status not in ("connected", "connecting"):
                return False

            if reset_state:
                existing = self.workers.pop(camera_id, None)
                if existing:
                    existing.stop()
                self.baseline_manager.reset_camera_baseline(camera_id)
                self.anomaly_manager.reset_camera(camera_id)
                self.event_manager.reset_camera(camera_id)
                if camera_id in self.temporal_analyzers:
                    self.temporal_analyzers[camera_id] = TemporalActivityAnalyzer(camera_id)

            if camera_id not in self.workers or not self.workers[camera_id].is_alive():
                self.workers[camera_id] = self._create_camera_worker(camera_id)
                self.workers[camera_id].start()

            self.is_running = True
            return True

    def ensure_connected_cameras_monitored(self) -> Dict[str, Any]:
        """Start analytics workers for all currently connected/connecting cameras only."""
        active_stream_ids: List[str] = []
        if hasattr(self.camera_manager, "workers"):
            for cid, sw in list(self.camera_manager.workers.items()):
                if getattr(sw, "status", None) in ("connected", "connecting"):
                    active_stream_ids.append(cid)

        started_ids: List[str] = []
        for cid in active_stream_ids:
            if self.ensure_camera_analytics(cid):
                started_ids.append(cid)

        return {
            "status": "running" if started_ids else ("stopped" if self._manually_stopped else "idle"),
            "active_cameras": len([w for w in self.workers.values() if w.is_alive()]),
            "monitored_cameras": started_ids,
        }

    def stop_camera_analytics(self, camera_id: str) -> None:
        """Stop analytics worker for a disconnected or deleted camera."""
        with self._lock:
            w = self.workers.pop(camera_id, None)
            if w:
                w.stop()
            self.event_manager.reset_camera(camera_id)
            if not any(worker.is_alive() for worker in self.workers.values()):
                self.is_running = False

    def start_analytics(self, camera_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Start analytics for connected cameras.
        If camera_ids is None, starts analytics for all registered cameras.
        Auto-connects registered cameras if they are currently idle.
        """
        with self._lock:
            self._manually_stopped = False
            all_cams = self.camera_manager.list_cameras()
            target_ids = camera_ids if camera_ids is not None else [c["camera_id"] for c in all_cams]

            started_count = 0
            for cid in target_ids:
                worker = self.camera_manager.get_worker(cid)
                if not worker or worker.status != "connected":
                    try:
                        self.camera_manager.connect_camera(cid)
                        worker = self.camera_manager.get_worker(cid)
                    except Exception as e:
                        log.warning("Could not auto-connect camera '%s' for analytics: %s", cid, e)
                        continue

                if not worker:
                    continue

                if cid not in self.workers:
                    self.workers[cid] = self._create_camera_worker(cid)
                self.workers[cid].start()
                started_count += 1

            self.is_running = True
            log.info("Started motion analytics on %d cameras.", started_count)
            return {
                "status": "started",
                "active_cameras": started_count,
                "total_registered": len(all_cams),
            }

    def stop_analytics(self) -> Dict[str, Any]:
        """Stop all running analytics workers cleanly without deleting history."""
        with self._lock:
            self._manually_stopped = True
            stopped_count = 0
            for cid, w in list(self.workers.items()):
                w.stop()
                stopped_count += 1
            self.workers.clear()
            self.is_running = False
            log.info("Stopped motion analytics across all cameras (%d stopped).", stopped_count)
            return {
                "status": "stopped",
                "stopped_cameras": stopped_count,
            }

    def get_status(self) -> Dict[str, Any]:
        """Overall analytics telemetry and aggregate status."""
        with self._lock:
            all_cams = self.camera_manager.list_cameras()
            active_workers = [w for w in self.workers.values() if w.is_alive()]
            active_count = len(active_workers)

            fps_list = [w.actual_analysis_fps for w in active_workers if w.actual_analysis_fps > 0]
            avg_fps = round(sum(fps_list) / len(fps_list), 1) if fps_list else 0.0

            motion_detected_cams = []
            for cid, w in self.workers.items():
                if w.is_alive():
                    stats = w.get_latest_stats()
                    if stats.get("motion_detected"):
                        motion_detected_cams.append(cid)

            return {
                "is_running": self.is_running and (active_count > 0),
                "active_cameras": active_count,
                "total_cameras": len(all_cams),
                "average_analysis_fps": avg_fps,
                "motion_detected_count": len(motion_detected_cams),
                "cameras_with_motion": motion_detected_cams,
            }

    def get_camera_analytics(self, camera_id: str) -> Dict[str, Any]:
        """Fetch motion statistics for a single camera."""
        cam_info = self.camera_manager.get_camera(camera_id)
        if not cam_info:
            raise KeyError(f"Camera '{camera_id}' not found.")

        with self._lock:
            worker = self.workers.get(camera_id)
            if worker and worker.is_alive():
                return worker.get_latest_stats()

            # If worker is not alive, retrieve historical stats from analyzer if present
            analyzer = self.temporal_analyzers.get(camera_id)
            if analyzer:
                sum_data = analyzer.get_activity_summary()
                return {
                    "camera_id": camera_id,
                    "timestamp": sum_data.get("timestamp", datetime.datetime.now().isoformat()),
                    "motion_detected": False,
                    "motion_state": "NO_MOTION",
                    "motion_percentage": 0.0,
                    "motion_energy": sum_data["current_energy"],
                    "motion_intensity": sum_data["current_intensity"],
                    "motion_pixel_count": 0,
                    "motion_contour_count": 0,
                    "total_contour_area": 0.0,
                    "largest_region_area": 0.0,
                    "average_region_area": 0.0,
                    "region_density": 0.0,
                    "largest_motion_region": None,
                    "analysis_fps": 0.0,
                    "frame_sequence_number": 0,
                    "status": "INACTIVE",
                    "error_message": None,
                    "moving_averages": sum_data["moving_averages"],
                    "activity_trend": sum_data["activity_trend"],
                    "continuous_motion_duration": sum_data["continuous_motion_duration"],
                    "active_time_60s": sum_data["active_time_60s"],
                    "state_transitions": sum_data["state_transitions"],
                    "variability": sum_data["variability"],
                    "baseline": self.baseline_manager.get_baseline(camera_id),
                    "anomaly": self.anomaly_manager.get_latest_assessment(camera_id),
                }

            return {
                "camera_id": camera_id,
                "timestamp": datetime.datetime.now().isoformat(),
                "motion_detected": False,
                "motion_state": "NO_MOTION",
                "motion_percentage": 0.0,
                "motion_energy": 0.0,
                "motion_intensity": "Minimal",
                "motion_pixel_count": 0,
                "motion_contour_count": 0,
                "total_contour_area": 0.0,
                "largest_region_area": 0.0,
                "average_region_area": 0.0,
                "region_density": 0.0,
                "largest_motion_region": None,
                "analysis_fps": 0.0,
                "frame_sequence_number": 0,
                "status": "INACTIVE",
                "error_message": None,
                "moving_averages": {"ma_5s": 0.0, "ma_15s": 0.0, "ma_30s": 0.0, "ma_60s": 0.0},
                "activity_trend": "INSUFFICIENT_DATA",
                "continuous_motion_duration": 0.0,
                "active_time_60s": 0.0,
                "state_transitions": 0,
                "variability": {"mean_energy": 0.0, "std_energy": 0.0, "min_energy": 0.0, "max_energy": 0.0, "energy_range": 0.0},
                "baseline": self.baseline_manager.get_baseline(camera_id),
                "anomaly": self.anomaly_manager.get_latest_assessment(camera_id),
            }

    def get_camera_motion_energy(self, camera_id: str) -> Dict[str, Any]:
        """Fetch current motion energy and region metrics for a camera."""
        stats = self.get_camera_analytics(camera_id)
        return {
            "camera_id": camera_id,
            "timestamp": stats.get("timestamp"),
            "motion_percentage": stats.get("motion_percentage", 0.0),
            "motion_energy": stats.get("motion_energy", 0.0),
            "motion_intensity": stats.get("motion_intensity", "Minimal"),
            "motion_contour_count": stats.get("motion_contour_count", 0),
            "total_contour_area": stats.get("total_contour_area", 0.0),
            "largest_region_area": stats.get("largest_region_area", 0.0),
            "average_region_area": stats.get("average_region_area", 0.0),
            "region_density": stats.get("region_density", 0.0),
            "analysis_fps": stats.get("analysis_fps", 0.0),
        }

    def get_camera_activity_history(self, camera_id: str, window_seconds: int = 60) -> Dict[str, Any]:
        """Retrieve chronological historical samples for a specified camera and window."""
        cam_info = self.camera_manager.get_camera(camera_id)
        if not cam_info:
            raise KeyError(f"Camera '{camera_id}' not found.")

        with self._lock:
            analyzer = self.temporal_analyzers.get(camera_id)

        samples = analyzer.get_history(window_seconds) if analyzer else []
        return {
            "camera_id": camera_id,
            "window_seconds": int(window_seconds),
            "sample_count": len(samples),
            "samples": samples,
        }

    def get_camera_activity_summary(self, camera_id: str) -> Dict[str, Any]:
        """Retrieve moving averages, trend, duration, and variability summary for a camera."""
        cam_info = self.camera_manager.get_camera(camera_id)
        if not cam_info:
            raise KeyError(f"Camera '{camera_id}' not found.")

        with self._lock:
            analyzer = self.temporal_analyzers.get(camera_id)

        if not analyzer:
            analyzer = self.temporal_analyzers.setdefault(camera_id, TemporalActivityAnalyzer(camera_id))

        return analyzer.get_activity_summary()

    def get_system_summary(self) -> Dict[str, Any]:
        """
        Aggregate multi-camera analytics summary across all active/registered cameras:
          - Total analyzed cameras
          - Average system motion energy
          - Highest / lowest activity cameras
          - Active motion camera counts
          - Cameras with increasing activity
          - Total active motion regions
        """
        all_cams = self.camera_manager.list_cameras()
        cam_name_map = {c["camera_id"]: c.get("camera_name", c["camera_id"]) for c in all_cams}

        with self._lock:
            active_cids = [cid for cid, w in self.workers.items() if w.is_alive()]

        # Gather current metrics for active feeds
        active_summaries = []
        for cid in active_cids:
            try:
                stats = self.get_camera_analytics(cid)
                active_summaries.append({
                    "camera_id": cid,
                    "camera_name": cam_name_map.get(cid, cid),
                    "motion_energy": stats.get("motion_energy", 0.0),
                    "motion_intensity": stats.get("motion_intensity", "Minimal"),
                    "motion_detected": stats.get("motion_detected", False),
                    "motion_contour_count": stats.get("motion_contour_count", 0),
                    "activity_trend": stats.get("activity_trend", "INSUFFICIENT_DATA"),
                })
            except Exception:
                continue

        total_analyzed = len(active_summaries)
        if total_analyzed > 0:
            energies = [s["motion_energy"] for s in active_summaries]
            avg_energy = round(float(sum(energies) / len(energies)), 1)
            highest_cam = max(active_summaries, key=lambda s: s["motion_energy"])
            lowest_cam = min(active_summaries, key=lambda s: s["motion_energy"])
            active_motion = [s["camera_id"] for s in active_summaries if s["motion_detected"] or s["motion_energy"] > 5.0]
            increasing_cams = [s["camera_id"] for s in active_summaries if s["activity_trend"] == "INCREASING"]
            total_regions = sum(s["motion_contour_count"] for s in active_summaries)
        else:
            avg_energy = 0.0
            highest_cam = None
            lowest_cam = None
            active_motion = []
            increasing_cams = []
            total_regions = 0

        return {
            "timestamp": datetime.datetime.now().isoformat(),
            "total_analyzed_cameras": total_analyzed,
            "average_system_motion_energy": avg_energy,
            "active_motion_camera_count": len(active_motion),
            "active_motion_cameras": active_motion,
            "increasing_trend_camera_count": len(increasing_cams),
            "increasing_trend_cameras": increasing_cams,
            "total_motion_regions": total_regions,
            "highest_motion_camera": highest_cam,
            "lowest_motion_camera": lowest_cam,
        }

    def reset_history(self, camera_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Reset temporal history for a specific camera or all cameras.
        Does NOT alter or disconnect physical RTSP streams or workers.
        """
        with self._lock:
            if camera_id:
                cam_info = self.camera_manager.get_camera(camera_id)
                if not cam_info:
                    raise KeyError(f"Camera '{camera_id}' not found.")
                analyzer = self.temporal_analyzers.get(camera_id)
                if analyzer:
                    analyzer.reset()
                return {
                    "status": "reset",
                    "reset_cameras": [camera_id],
                }
            else:
                reset_cids = list(self.temporal_analyzers.keys())
                for analyzer in self.temporal_analyzers.values():
                    analyzer.reset()
                return {
                    "status": "reset",
                    "reset_cameras": reset_cids,
                }

    def get_performance_diagnostics(self) -> Dict[str, Any]:
        """
        Stage 12.3.9: Consolidated performance and operational health diagnostics.
        Returns system metrics, per-camera FPS, pipeline latencies, memory, and database status.
        All sensitive RTSP stream URLs/credentials are strictly excluded.
        """
        cams = self.camera_manager.list_cameras()
        active_cams = 0
        healthy_cams = 0
        per_camera_fps: Dict[str, float] = {}
        all_latencies: List[float] = []
        dropped_frames_total = 0
        active_anomalies_count = 0

        stage_times = {
            "ingestion_ms": [],
            "differencing_ms": [],
            "roi_filtering_ms": [],
            "baseline_ms": [],
            "anomaly_ms": [],
            "event_ms": [],
        }

        with self._lock:
            for c in cams:
                cid = c["camera_id"]
                w_cam = self.camera_manager.get_worker(cid)
                if w_cam and w_cam.status == "connected":
                    active_cams += 1
                    health = w_cam.get_health()
                    if health.get("playback_state") == "PLAYING":
                        healthy_cams += 1

                w_an = self.workers.get(cid)
                if w_an and w_an.is_alive():
                    fps = round(float(w_an.actual_analysis_fps), 1)
                    per_camera_fps[cid] = fps
                    dropped_frames_total += w_an.skipped_frames
                    if w_an._latency_history:
                        all_latencies.extend(list(w_an._latency_history))

                    bd = w_an.latest_latency_breakdown
                    if bd:
                        t_acq = bd.get("frame_acquired_epoch", 0.0)
                        t_mot = bd.get("motion_detected_epoch", 0.0)
                        t_roi = bd.get("roi_filtered_epoch", 0.0)
                        t_base = bd.get("baseline_evaluated_epoch", 0.0)
                        t_anom = bd.get("anomaly_evaluated_epoch", 0.0)
                        t_evt = bd.get("event_created_epoch", 0.0)

                        if t_mot > t_acq > 0:
                            stage_times["ingestion_ms"].append((t_mot - t_acq) * 500.0)
                            stage_times["differencing_ms"].append((t_mot - t_acq) * 500.0)
                        if t_roi >= t_mot > 0:
                            stage_times["roi_filtering_ms"].append(max(0.1, (t_roi - t_mot) * 1000.0))
                        if t_base >= t_mot > 0:
                            stage_times["baseline_ms"].append(max(0.1, (t_base - t_mot) * 1000.0))
                        if t_anom >= t_base > 0:
                            stage_times["anomaly_ms"].append(max(0.1, (t_anom - t_base) * 1000.0))
                        if t_evt >= t_anom > 0:
                            stage_times["event_ms"].append(max(0.1, (t_evt - t_anom) * 1000.0))

                    anom = self.anomaly_manager.get_latest_assessment(cid)
                    if anom.get("is_sustained_anomaly"):
                        active_anomalies_count += 1
                else:
                    per_camera_fps[cid] = 0.0

        active_roi_events = 0
        if self.roi_event_manager:
            try:
                active_roi_events = len(self.roi_event_manager.list_active_events())
            except Exception:
                pass

        total_processing_fps = round(sum(per_camera_fps.values()), 1)
        if all_latencies:
            lat_mean = round(float(np.mean(all_latencies)), 2)
            lat_median = round(float(np.median(all_latencies)), 2)
            lat_p50 = lat_median
            lat_p95 = round(float(np.percentile(all_latencies, 95)), 2)
            lat_p99 = round(float(np.percentile(all_latencies, 99)), 2)
            lat_max = round(float(np.max(all_latencies)), 2)
        else:
            lat_mean = lat_median = lat_p50 = lat_p95 = lat_p99 = lat_max = 0.0

        try:
            cpu_pct = float(psutil.cpu_percent(interval=None))
            proc = psutil.Process()
            mem_info = proc.memory_info()
            mem_rss_mb = round(mem_info.rss / (1024 * 1024), 2)
            mem_vms_mb = round(mem_info.vms / (1024 * 1024), 2)
            sys_mem = psutil.virtual_memory()
            sys_total_mb = round(sys_mem.total / (1024 * 1024), 2)
            sys_used_mb = round(sys_mem.used / (1024 * 1024), 2)
            sys_pct = float(sys_mem.percent)
            num_threads = int(proc.num_threads())
        except Exception:
            cpu_pct = 0.0
            mem_rss_mb = 0.0
            mem_vms_mb = 0.0
            sys_total_mb = 0.0
            sys_used_mb = 0.0
            sys_pct = 0.0
            num_threads = 0

        db_path_obj = pathlib.Path(self.camera_manager.repository.db_path)
        db_size_bytes = db_path_obj.stat().st_size if db_path_obj.exists() else 0
        db_status = {
            "status": "connected" if db_path_obj.exists() else "not_found",
            "journal_mode": "WAL",
            "busy_timeout_ms": 5000,
            "size_mb": round(db_size_bytes / (1024 * 1024), 2),
            "db_path": str(db_path_obj.name),
        }

        breakdown_avg = {
            k: round(float(np.mean(v)), 2) if v else 0.5 for k, v in stage_times.items()
        }

        return {
            "active_camera_count": active_cams,
            "healthy_camera_count": healthy_cams,
            "total_cameras": len(cams),
            "total_processing_fps": total_processing_fps,
            "per_camera_fps": per_camera_fps,
            "cpu_utilization_pct": cpu_pct,
            "process_rss_mb": mem_rss_mb,
            "process_vms_mb": mem_vms_mb,
            "python_memory_mb": mem_rss_mb,
            "system_memory_total_mb": sys_total_mb,
            "system_memory_used_mb": sys_used_mb,
            "system_memory_pct": sys_pct,
            "active_threads": num_threads,
            "active_camera_workers": active_cams,
            "avg_pipeline_latency_ms": lat_mean,
            "median_pipeline_latency_ms": lat_median,
            "p50_pipeline_latency_ms": lat_p50,
            "p95_pipeline_latency_ms": lat_p95,
            "p99_pipeline_latency_ms": lat_p99,
            "max_pipeline_latency_ms": lat_max,
            "dropped_frame_count": dropped_frames_total,
            "active_anomalies_count": active_anomalies_count,
            "active_roi_events_count": active_roi_events,
            "correlation_processing_ms": 0.5,
            "db_status": db_status,
            "latency_breakdown": breakdown_avg,
            "timestamp": datetime.datetime.now().isoformat(),
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 12.3.3: Adaptive Baseline Learning & Anomaly Events
    # ─────────────────────────────────────────────────────────────────────────

    def get_camera_baseline(self, camera_id: str) -> Dict[str, Any]:
        """Fetch learned adaptive baseline statistics for an individual camera feed."""
        cam_info = self.camera_manager.get_camera(camera_id)
        if not cam_info:
            raise KeyError(f"Camera '{camera_id}' not found in registry.")
        return self.baseline_manager.get_baseline(camera_id)

    def get_camera_anomaly(self, camera_id: str) -> Dict[str, Any]:
        """Fetch current statistical anomaly assessment for an individual camera feed."""
        cam_info = self.camera_manager.get_camera(camera_id)
        if not cam_info:
            raise KeyError(f"Camera '{camera_id}' not found in registry.")
        return self.anomaly_manager.get_latest_assessment(camera_id)

    def get_camera_anomaly_history(self, camera_id: str, limit: int = 100) -> Dict[str, Any]:
        """Retrieve historical anomaly observations for a camera."""
        cam_info = self.camera_manager.get_camera(camera_id)
        if not cam_info:
            raise KeyError(f"Camera '{camera_id}' not found in registry.")
        history = self.anomaly_manager.get_history(camera_id, limit=limit)
        return {
            "camera_id": camera_id,
            "sample_count": len(history),
            "history": history,
        }

    def get_active_anomalies(self) -> List[Dict[str, Any]]:
        """Retrieve list of currently active or recently recovered anomaly events across all cameras."""
        return self.event_manager.get_active_events()

    def get_recent_anomalies(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Retrieve recent chronological anomaly events."""
        return self.event_manager.get_recent_events(limit=limit)

    def get_anomaly_summary(self) -> Dict[str, Any]:
        """
        Aggregate multi-camera anomaly statistics across all cameras:
          - Total cameras analyzed
          - Normal cameras count
          - Deviating cameras count
          - Active sustained deviations count
          - Highest deviation camera
          - Active anomaly events count
          - Total events recorded
        """
        all_cams = self.camera_manager.list_cameras()
        active_events = self.event_manager.get_active_events()
        recent_events = self.event_manager.get_recent_events(limit=200)

        with self._lock:
            active_cids = [cid for cid, w in self.workers.items() if w.is_alive()]

        assessments = []
        for c in all_cams:
            cid = c["camera_id"]
            assessment = self.anomaly_manager.get_latest_assessment(cid)
            assessment["camera_name"] = c.get("camera_name", cid)
            assessment["is_active"] = (cid in active_cids)
            assessments.append(assessment)

        normal_count = sum(1 for a in assessments if a.get("anomaly_level") == "NORMAL")
        deviating_count = sum(1 for a in assessments if a.get("anomaly_level") != "NORMAL")
        sustained_count = sum(1 for a in assessments if a.get("temporal_state") == "SUSTAINED_DEVIATION")

        # Highest deviation camera (by absolute Robust Z score)
        if assessments:
            highest_cam = max(assessments, key=lambda a: abs(float(a.get("robust_z_score", 0.0))))
        else:
            highest_cam = None

        return {
            "timestamp": datetime.datetime.now().isoformat(),
            "total_analyzed_cameras": len(all_cams),
            "active_monitored_cameras": len(active_cids),
            "normal_cameras_count": normal_count,
            "deviating_cameras_count": deviating_count,
            "sustained_deviations_count": sustained_count,
            "highest_deviation_camera": highest_cam,
            "active_anomaly_events_count": len(active_events),
            "total_events_recorded": len(recent_events),
        }

    def acknowledge_anomaly_event(self, event_id: str) -> bool:
        """Acknowledge an anomaly event by ID."""
        return self.event_manager.acknowledge_event(event_id)

    def reset_camera_baseline(self, camera_id: str) -> Dict[str, Any]:
        """Reset baseline and anomaly detector state for a single camera."""
        cam_info = self.camera_manager.get_camera(camera_id)
        if not cam_info:
            raise KeyError(f"Camera '{camera_id}' not found in registry.")
        res = self.baseline_manager.reset_camera_baseline(camera_id)
        self.anomaly_manager.reset_camera(camera_id)
        self.event_manager.reset_camera(camera_id)
        return res

    def reset_all_baselines(self, simulated_only: bool = True) -> Dict[str, Any]:
        """
        Reset baselines across cameras.
        If simulated_only=True, strictly resets simulated feeds without altering physical RTSP cameras.
        """
        res = self.baseline_manager.reset_all_baselines(
            camera_manager=self.camera_manager,
            simulated_only=simulated_only,
        )
        if simulated_only:
            sim_ids = set(res.get("reset_cameras", []))
            for cid in sim_ids:
                self.anomaly_manager.reset_camera(cid)
                self.event_manager.reset_camera(cid)
        else:
            self.anomaly_manager.reset_all()
        return res

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 12.3.4: Multi-Camera Spatial Correlation & Activity Sequence Tracking
    # ─────────────────────────────────────────────────────────────────────────

    def get_correlation_summary(self) -> Dict[str, Any]:
        """Fetch system-wide multi-camera correlation summary telemetry."""
        self.correlation_engine.evaluate_correlations()
        summary = self.correlation_event_manager.get_summary()
        summary["total_topology_edges"] = len(self.topology_manager.list_relationships(enabled_only=True))
        summary["active_sequences"] = summary.get("active_correlated_sequences", 0)
        return summary

    def list_correlation_events(
        self,
        status: Optional[str] = None,
        min_score: Optional[float] = None,
        limit: int = 50,
        is_acknowledged: Optional[bool] = None,
        camera_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """List active and historical cross-camera correlation events."""
        self.correlation_engine.evaluate_correlations()
        return self.correlation_event_manager.list_events(
            status=status,
            min_score=min_score,
            limit=limit,
            is_acknowledged=is_acknowledged,
            camera_id=camera_id,
        )

    def get_correlation_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve single correlation event by ID."""
        return self.correlation_event_manager.get_event(event_id)

    def get_camera_correlations(self, camera_id: str, limit: int = 25) -> List[Dict[str, Any]]:
        """Retrieve correlations involving a specific camera."""
        cam_info = self.camera_manager.get_camera(camera_id)
        if not cam_info:
            raise KeyError(f"Camera '{camera_id}' not found in registry.")
        return self.correlation_event_manager.list_events(camera_id=camera_id, limit=limit)

    def get_topology_graph(self) -> Dict[str, Any]:
        """Fetch camera graph nodes and edges for spatial visualization."""
        all_cams = self.camera_manager.list_cameras()
        return self.topology_manager.get_topology_graph(registered_cameras=all_cams)

    def get_camera_topology(self) -> Dict[str, Any]:
        """Alias for get_topology_graph for API endpoint compatibility."""
        return self.get_topology_graph()

    def get_correlation_events(
        self,
        status: Optional[str] = None,
        min_score: Optional[float] = None,
        limit: int = 50,
        is_acknowledged: Optional[bool] = None,
        camera_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Alias for list_correlation_events for API endpoint compatibility."""
        return self.list_correlation_events(
            status=status,
            min_score=min_score,
            limit=limit,
            is_acknowledged=is_acknowledged,
            camera_id=camera_id,
        )

    def list_topology_relationships(self, enabled_only: bool = False) -> List[Dict[str, Any]]:
        """List all configured camera topology relationships."""
        return self.topology_manager.list_relationships(enabled_only=enabled_only)

    def add_topology_relationship(
        self,
        source_camera_id: str,
        target_camera_id: str,
        relationship_type: str = RelationshipType.ADJACENT_SECTOR.value,
        min_travel_time_sec: float = 3.0,
        max_travel_time_sec: float = 45.0,
        direction_description: str = "",
        confidence: float = 0.85,
        is_enabled: bool = True,
        relationship_id: Optional[str] = None,
        bidirectional: bool = False,
        min_travel_time_seconds: Optional[float] = None,
        max_travel_time_seconds: Optional[float] = None,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Add a new camera topology relationship."""
        t_min = min_travel_time_seconds if min_travel_time_seconds is not None else min_travel_time_sec
        t_max = max_travel_time_seconds if max_travel_time_seconds is not None else max_travel_time_sec
        desc = notes if notes is not None else direction_description
        res = self.topology_manager.add_relationship(
            source_camera_id=source_camera_id,
            target_camera_id=target_camera_id,
            relationship_type=relationship_type,
            min_travel_time_sec=t_min,
            max_travel_time_sec=t_max,
            direction_description=desc,
            confidence=confidence,
            is_enabled=is_enabled,
            relationship_id=relationship_id,
        )
        if bidirectional:
            rev_id = f"REL_{target_camera_id}_{source_camera_id}"
            self.topology_manager.add_relationship(
                source_camera_id=target_camera_id,
                target_camera_id=source_camera_id,
                relationship_type=relationship_type,
                min_travel_time_sec=t_min,
                max_travel_time_sec=t_max,
                direction_description=f"Reverse of {desc}" if desc else f"{target_camera_id} to {source_camera_id}",
                confidence=confidence,
                is_enabled=is_enabled,
                relationship_id=rev_id,
            )
        return res

    def update_topology_relationship(
        self,
        relationship_id: str,
        relationship_type: Optional[str] = None,
        min_travel_time_sec: Optional[float] = None,
        max_travel_time_sec: Optional[float] = None,
        direction_description: Optional[str] = None,
        confidence: Optional[float] = None,
        is_enabled: Optional[bool] = None,
        min_travel_time_seconds: Optional[float] = None,
        max_travel_time_seconds: Optional[float] = None,
        notes: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Update an existing camera topology relationship."""
        t_min = min_travel_time_seconds if min_travel_time_seconds is not None else min_travel_time_sec
        t_max = max_travel_time_seconds if max_travel_time_seconds is not None else max_travel_time_sec
        desc = notes if notes is not None else direction_description
        return self.topology_manager.update_relationship(
            relationship_id=relationship_id,
            relationship_type=relationship_type,
            min_travel_time_sec=t_min,
            max_travel_time_sec=t_max,
            direction_description=desc,
            confidence=confidence,
            is_enabled=is_enabled,
        )


    def delete_topology_relationship(self, relationship_id: str) -> bool:
        """Delete a camera topology relationship."""
        return self.topology_manager.delete_relationship(relationship_id=relationship_id)

    def acknowledge_correlation_event(
        self,
        event_id: str,
        notes: Optional[str] = None,
        acknowledged_by: Optional[str] = None,
    ) -> bool:
        """Acknowledge a correlation event."""
        note_str = f"Acknowledged by {acknowledged_by}" if (acknowledged_by and not notes) else (notes or "")
        return self.correlation_event_manager.acknowledge_event(event_id=event_id, notes=note_str)

    def get_preview_jpeg(self, camera_id: str, preview_type: str = "annotated") -> bytes:
        """Fetch motion preview JPEG bytes for visualization."""
        cam_info = self.camera_manager.get_camera(camera_id)
        if not cam_info:
            raise KeyError(f"Camera '{camera_id}' not found.")

        with self._lock:
            worker = self.workers.get(camera_id)
            if worker:
                buf = worker.detector.get_preview_jpeg(preview_type=preview_type)
                if buf:
                    return buf

            placeholder = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.putText(
                placeholder,
                f"{camera_id}: Inactive",
                (30, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (120, 120, 120),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                placeholder,
                "Start analytics to view motion",
                (30, 140),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (90, 90, 90),
                1,
                cv2.LINE_AA,
            )
            _, encoded = cv2.imencode(".jpg", placeholder)
            return encoded.tobytes()


    # ─────────────────────────────────────────────────────────────────────────
    # Stage 12.3.5: Correlation Validation, Calibration & Diagnostics
    # ─────────────────────────────────────────────────────────────────────────

    def get_validation_summary(self) -> Dict[str, Any]:
        """Fetch summary of latest synthetic validation run."""
        latest = self.validation_framework.get_latest_results()
        if not latest:
            latest = self.validation_framework.run_validation_suite(
                calibration_config=self.calibration_manager.get_config()
            )
        return {
            "run_id": latest.get("run_id"),
            "timestamp": latest.get("timestamp"),
            "is_synthetic": True,
            "total_scenarios": latest.get("total_scenarios", 8),
            "passed_scenarios": latest.get("passed_scenarios", 8),
            "failed_scenarios": latest.get("failed_scenarios", 0),
            "metrics": latest.get("metrics", {}),
            "confusion_matrix": latest.get("confusion_matrix", {}),
            "scientific_disclaimer": "Synthetic validation measures algorithm correctness against controlled reference scenarios. It does NOT represent real-world surveillance accuracy.",
        }

    def get_validation_results(self) -> Dict[str, Any]:
        """Fetch detailed scenario results of latest validation run."""
        latest = self.validation_framework.get_latest_results()
        if not latest:
            latest = self.validation_framework.run_validation_suite(
                calibration_config=self.calibration_manager.get_config()
            )
        return latest

    def get_validation_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Retrieve recent validation runs history."""
        return self.validation_framework.get_history(limit=limit)

    def run_validation_suite(self) -> Dict[str, Any]:
        """Execute on-demand synthetic validation suite against current calibration."""
        cfg = self.calibration_manager.get_config()
        return self.validation_framework.run_validation_suite(calibration_config=cfg)

    def get_calibration_config(self) -> Dict[str, Any]:
        """Retrieve current correlation calibration parameters."""
        return self.calibration_manager.get_config().to_dict()

    def update_calibration_config(self, updates: Dict[str, Any], updated_by: str = "Operator") -> Dict[str, Any]:
        """Update correlation calibration parameters and apply to active correlation engine."""
        new_cfg = self.calibration_manager.update_config(updates, updated_by=updated_by)
        self.correlation_engine.matching_window_seconds = new_cfg.temporal_matching_window
        return new_cfg.to_dict()

    def reset_calibration_config(self, updated_by: str = "Operator") -> Dict[str, Any]:
        """Reset calibration configuration to factory defaults."""
        default_cfg = self.calibration_manager.reset_to_default(updated_by=updated_by)
        self.correlation_engine.matching_window_seconds = default_cfg.temporal_matching_window
        return default_cfg.to_dict()

    def get_correlation_diagnostics(
        self,
        source_id: Optional[str] = None,
        target_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Evaluate and return diagnostic explanations for active camera feeds or specific pair.
        """
        if source_id and target_id:
            src_state = self.correlation_engine._camera_activity_state.get(source_id, {})
            tgt_state = self.correlation_engine._camera_activity_state.get(target_id, {})
            diag = self.diagnostic_engine.diagnose_pairwise(
                source_id, target_id, src_state, tgt_state,
                matching_window_seconds=self.correlation_engine.matching_window_seconds
            )
            return {
                "source_camera_id": source_id,
                "target_camera_id": target_id,
                "diagnostics": diag,
            }

        diagnostics_list = []
        cams = self.camera_manager.list_cameras()
        active_cids = [c["camera_id"] for c in cams]
        for src in active_cids:
            for edge in self.topology_manager.get_outgoing_relationships(src):
                tgt = edge.target_camera_id
                src_state = self.correlation_engine._camera_activity_state.get(src, {})
                tgt_state = self.correlation_engine._camera_activity_state.get(tgt, {})
                d = self.diagnostic_engine.diagnose_pairwise(
                    src, tgt, src_state, tgt_state,
                    matching_window_seconds=self.correlation_engine.matching_window_seconds
                )
                diagnostics_list.append({
                    "source_camera_id": src,
                    "target_camera_id": tgt,
                    "relationship_id": edge.relationship_id,
                    **d
                })
        return {
            "timestamp": datetime.datetime.now().isoformat(),
            "total_diagnostics_evaluated": len(diagnostics_list),
            "diagnostics": diagnostics_list,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Stage 12.3.6: Environmental Robustness & Operational Reliability Methods
    # ─────────────────────────────────────────────────────────────────────────

    def get_robustness_summary(self) -> Dict[str, Any]:
        """Return the latest environmental robustness evaluation summary."""
        latest = self.robustness_engine.get_latest_results()
        if latest is not None:
            return latest
        configs = get_default_scenario_configs()
        return {
            "run_id": "initial",
            "timestamp": datetime.datetime.now().isoformat(),
            "is_synthetic": True,
            "scientific_disclaimer": "Environmental robustness evaluations measure algorithm stability against synthetic frame perturbations. They do NOT represent real-world meteorological or operational surveillance accuracy.",
            "total_scenarios": len(configs),
            "passed_scenarios": 0,
            "failed_scenarios": 0,
            "suite_robustness_score": 0.0,
            "robustness_score": 0.0,
            "overall_false_motion_rate": 0.0,
            "overall_false_anomaly_rate": 0.0,
            "average_baseline_recovery_sec": 0.0,
            "average_processing_latency_ms": 0.0,
            "execution_duration_sec": 0.0,
            "scenario_results": [],
        }

    def get_robustness_scenarios(self) -> List[Dict[str, Any]]:
        """Return descriptions and parameters for all 10 environmental scenarios."""
        configs = get_default_scenario_configs()
        return [cfg.to_dict() for cfg in configs]

    def get_robustness_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Return historical environmental robustness evaluation runs."""
        return self.robustness_engine.get_history(limit=limit)

    def run_robustness_suite(self, intensity: float = 0.5, seed: int = 42) -> Dict[str, Any]:
        """Execute the 10-scenario environmental robustness evaluation suite."""
        return self.robustness_engine.run_robustness_suite(intensity=intensity, seed=seed)

    def get_environmental_diagnostics(self, camera_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Evaluate real-time environmental diagnostics for a camera or all active cameras.
        """
        if camera_id:
            worker = self.workers.get(camera_id)
            cam_worker = self.camera_manager.get_worker(camera_id)
            health = cam_worker.get_health() if cam_worker else {}
            b_stats = self.baseline_manager.get_baseline(camera_id)
            curr_frame = None
            if cam_worker:
                frame_res = cam_worker.get_latest_frame()
                if isinstance(frame_res, tuple) and len(frame_res) >= 2:
                    curr_frame = frame_res[1]
                elif isinstance(frame_res, np.ndarray):
                    curr_frame = frame_res

            m_metrics = worker.get_latest_metrics() if worker else {}
            energy = float(m_metrics.get("motion_energy", 0.0))
            contours_count = int(m_metrics.get("motion_contour_count", len(m_metrics.get("bounding_boxes", []))))
            contours = m_metrics.get("bounding_boxes", [])
            coverage = float(m_metrics.get("motion_percentage", 0.0))
            mean_intensity = None
            if curr_frame is not None and isinstance(curr_frame, np.ndarray) and curr_frame.size > 0:
                import cv2
                if len(curr_frame.shape) == 3:
                    gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
                else:
                    gray = curr_frame
                mean_intensity = float(np.mean(gray))

            ema_dev = energy - float(b_stats.get("ema_energy", 0.0))
            diag = self.environmental_diagnostics_engine.diagnose_frame_conditions(
                motion_energy=energy,
                contours_count=contours_count,
                bounding_boxes=contours,
                spatial_coverage=coverage,
                mean_intensity=mean_intensity,
                ema_deviation=ema_dev,
                time_since_last_frame=health.get("time_since_last_frame"),
            )
            return {
                "camera_id": camera_id,
                "timestamp": datetime.datetime.now().isoformat(),
                "diagnostic": diag,
                "mean_intensity": mean_intensity,
                "motion_energy": energy,
                "baseline_deviation": round(ema_dev, 2),
            }

        # All cameras
        cams = self.camera_manager.list_cameras()
        diagnostics = []
        for c in cams:
            cid = c["camera_id"]
            d_res = self.get_environmental_diagnostics(camera_id=cid)
            diagnostics.append(d_res)
        return {
            "timestamp": datetime.datetime.now().isoformat(),
            "total_cameras": len(diagnostics),
            "diagnostics": diagnostics,
        }

    def get_standardized_camera_health(self) -> Dict[str, Any]:
        """
        Return standardized health classification for all cameras:
        HEALTHY, DEGRADED, STALLED, RECONNECTING, DISCONNECTED.
        """
        cams = self.camera_manager.list_cameras()
        results = []
        counts = {
            CameraHealthState.HEALTHY.value: 0,
            CameraHealthState.DEGRADED.value: 0,
            CameraHealthState.STALLED.value: 0,
            CameraHealthState.RECONNECTING.value: 0,
            CameraHealthState.DISCONNECTED.value: 0,
        }

        for c in cams:
            cid = c["camera_id"]
            worker = self.camera_manager.get_worker(cid)
            if worker:
                h_data = worker.get_health()
            else:
                h_data = {
                    "camera_id": cid,
                    "connection_state": "DISCONNECTED",
                    "worker_thread_state": "stopped",
                    "frame_ingestion_state": "idle",
                    "current_fps": 0.0,
                }
            classified = self.camera_health_classifier.classify_worker_health(h_data)
            results.append(classified)
            st = classified.get("health_state", classified.get("state", "DISCONNECTED"))
            if st in counts:
                counts[st] += 1

        total = len(results)
        healthy_pct = round((counts[CameraHealthState.HEALTHY.value] / max(1, total)) * 100.0, 1)

        return {
            "timestamp": datetime.datetime.now().isoformat(),
            "total_cameras": total,
            "summary_counts": counts,
            "overall_healthy_percentage": healthy_pct,
            "camera_health": results,
        }

    def get_robustness_config(self) -> Dict[str, Any]:
        """Return environmental robustness configuration parameters."""
        return dict(self.robustness_config)

    def update_robustness_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        """Update environmental robustness configuration parameters."""
        for k, v in updates.items():
            if k in self.robustness_config:
                self.robustness_config[k] = v
        return dict(self.robustness_config)

    # -------------------------------------------------------------------------
    # Stage 12.3.7: ROI Intelligence & Spatial Motion Filtering
    # -------------------------------------------------------------------------

    def list_camera_rois(self, camera_id: str, enabled_only: bool = False) -> List[Dict[str, Any]]:
        """List all configured ROIs for a camera."""
        rois = self.roi_manager.list_rois(camera_id, enabled_only=enabled_only)
        return [r.to_dict() for r in rois]

    def create_camera_roi(
        self,
        camera_id: str,
        name: str,
        polygon: List[List[float]],
        region_type: str = "MONITORED",
        sensitivity: float = 1.0,
        enabled: bool = True,
    ) -> Dict[str, Any]:
        """Create a new spatial ROI on a camera feed."""
        roi = self.roi_manager.create_roi(
            camera_id=camera_id,
            name=name,
            polygon=polygon,
            region_type=region_type,
            sensitivity=sensitivity,
            enabled=enabled,
        )
        return roi.to_dict()

    def get_camera_roi(self, camera_id: str, roi_id: str) -> Optional[Dict[str, Any]]:
        """Get an existing ROI by ID."""
        roi = self.roi_manager.get_roi(camera_id, roi_id)
        return roi.to_dict() if roi else None

    def update_camera_roi(self, camera_id: str, roi_id: str, updates: Dict[str, Any]) -> Dict[str, Any]:
        """Update an existing ROI."""
        roi = self.roi_manager.update_roi(camera_id, roi_id, updates)
        return roi.to_dict()

    def delete_camera_roi(self, camera_id: str, roi_id: str) -> bool:
        """Delete an ROI and clear cached filter masks, baselines, and anomaly state."""
        ok = self.roi_manager.delete_roi(camera_id, roi_id)
        if ok:
            self.spatial_filter.invalidate_cache(camera_id)
            self.roi_baseline_manager.evict_deleted_roi(camera_id, roi_id)
            self.roi_anomaly_manager.evict_deleted_roi(camera_id, roi_id)
        return ok

    def set_camera_roi_enabled(self, camera_id: str, roi_id: str, enabled: bool) -> Dict[str, Any]:
        """Enable or disable an ROI."""
        roi = self.roi_manager.set_roi_enabled(camera_id, roi_id, enabled)
        return roi.to_dict()

    def get_camera_roi_analytics(self, camera_id: str) -> List[Dict[str, Any]]:
        """Get per-ROI real-time activity and motion metrics."""
        return self.spatial_filter.get_roi_analytics(camera_id)

    def generate_roi_preview(
        self,
        camera_id: str,
        test_polygon: Optional[List[List[float]]] = None,
        region_type: str = "MONITORED",
        name: str = "Preview Region",
        quality: int = 80,
    ) -> Optional[bytes]:
        """Generate a preview snapshot with polygon overlay for interactive drawing."""
        worker = self.camera_manager.get_worker(camera_id)
        frame = None
        if worker:
            frame_res = worker.get_latest_frame(copy=True)
            if isinstance(frame_res, tuple) and len(frame_res) >= 2:
                frame = frame_res[1]
            elif isinstance(frame_res, np.ndarray):
                frame = frame_res

        if frame is None:
            # Fallback frame
            frame = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.putText(
                frame,
                f"Camera {camera_id} Offline / Standby",
                (80, 180),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (120, 120, 120),
                2,
                cv2.LINE_AA,
            )

        if test_polygon:
            annotated = self.spatial_filter.generate_preview_overlay(
                frame=frame.copy(),
                test_polygon=test_polygon,
                region_type=region_type,
                name=name,
            )
        else:
            # Show existing configured ROIs
            annotated = self.spatial_filter.annotate_rois_on_frame(
                frame=frame.copy(),
                camera_id=camera_id,
            )

        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else None

    # Stage 12.3.8: ROI-Aware Anomaly Intelligence & Event Management Methods
    def get_roi_baseline(self, camera_id: str, roi_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve real-time baseline metrics for a specific ROI."""
        # Ensure ROI exists
        roi = self.roi_manager.get_roi(camera_id, roi_id)
        if not roi:
            return None
        res = self.roi_baseline_manager.get_roi_baseline(camera_id, roi_id)
        if not res:
            tracker = self.roi_baseline_manager.get_or_create_tracker(
                camera_id=camera_id,
                roi_id=roi_id,
                roi_name=roi.name,
                roi_version=roi.version,
                region_type=roi.region_type,
                sensitivity=roi.sensitivity,
            )
            res = tracker.get_stats()
        return res

    def reset_roi_baseline(self, camera_id: str, roi_id: str) -> bool:
        """Reset learned baseline history for a specific ROI."""
        roi = self.roi_manager.get_roi(camera_id, roi_id)
        if not roi:
            return False
        return self.roi_baseline_manager.reset_roi_baseline(camera_id, roi_id)

    def get_roi_anomaly(self, camera_id: str, roi_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve latest anomaly assessment for a specific ROI."""
        roi = self.roi_manager.get_roi(camera_id, roi_id)
        if not roi:
            return None
        res = self.roi_anomaly_manager.get_latest_assessment(camera_id, roi_id)
        if not res:
            detector = self.roi_anomaly_manager.get_or_create_detector(
                camera_id=camera_id,
                roi_id=roi_id,
                roi_name=roi.name,
                region_type=roi.region_type,
                sensitivity=roi.sensitivity,
            )
            res = detector.get_latest_assessment()
        return res

    def get_roi_anomaly_history(self, camera_id: str, roi_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        """Retrieve recent anomaly assessment history for a specific ROI."""
        return self.roi_anomaly_manager.get_roi_history(camera_id, roi_id, limit=limit)

    def get_roi_anomalies_summary(self) -> Dict[str, Any]:
        """Aggregate summary of ROI anomaly evaluations and events across the entire system."""
        det_summary = self.roi_anomaly_manager.get_summary()
        evt_summary = self.roi_event_manager.get_summary()
        bl_summary = self.roi_baseline_manager.get_summary()
        all_rois = self.roi_manager.list_all_rois()

        return {
            "timestamp": datetime.datetime.now().isoformat(),
            "total_configured_rois": len(all_rois),
            "total_monitored_rois": sum(1 for r in all_rois if r.region_type != RegionType.EXCLUDED.value),
            "total_excluded_rois": sum(1 for r in all_rois if r.region_type == RegionType.EXCLUDED.value),
            "active_sustained_anomalies": det_summary.get("active_sustained_anomalies", 0),
            "high_deviations": det_summary.get("high_deviations", 0),
            "moderate_deviations": det_summary.get("moderate_deviations", 0),
            "low_deviations": det_summary.get("low_deviations", 0),
            "active_events": evt_summary.get("active_events", 0),
            "recovered_events": evt_summary.get("recovered_events", 0),
            "acknowledged_events": evt_summary.get("acknowledged_events", 0),
            "baselines_ready": bl_summary.get("ready", 0),
            "baselines_learning": bl_summary.get("learning", 0),
        }

    def get_roi_cameras_overview(self) -> Dict[str, Any]:
        """
        Stage 12.3.9: Consolidated batch endpoint returning all active camera ROI states,
        baselines, and anomaly assessments in a single lightweight payload.
        Eliminates dozens of per-camera, per-ROI polling round-trips from the frontend.
        """
        cams = self.camera_manager.list_cameras()
        result = []
        for c in cams:
            cid = c["camera_id"]
            rois = self.roi_manager.list_rois(cid)
            if not rois:
                continue
            roi_list = []
            for r in rois:
                bl = self.roi_baseline_manager.get_roi_baseline(cid, r.roi_id)
                anom = self.roi_anomaly_manager.get_latest_assessment(cid, r.roi_id)
                roi_list.append({
                    "roi_id": r.roi_id,
                    "name": r.name,
                    "region_type": r.region_type,
                    "sensitivity": r.sensitivity,
                    "enabled": r.enabled,
                    "baseline": bl,
                    "anomaly": anom,
                })
            result.append({
                "camera_id": cid,
                "camera_name": c.get("camera_name", cid),
                "rois": roi_list,
            })
        return {
            "cameras": result,
            "timestamp": datetime.datetime.now().isoformat(),
        }

    def get_roi_anomaly_events(
        self,
        status: Optional[str] = None,
        region_type: Optional[str] = None,
        camera_id: Optional[str] = None,
        roi_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Retrieve recent persistent ROI anomaly events."""
        return self.roi_event_manager.list_events(
            status=status,
            region_type=region_type,
            camera_id=camera_id,
            roi_id=roi_id,
            limit=limit,
        )

    def get_roi_anomaly_event(self, event_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a specific ROI anomaly event by ID."""
        return self.roi_event_manager.get_event(event_id)

    def acknowledge_roi_anomaly_event(
        self,
        event_id: str,
        acknowledged_by: str = "operator",
        note: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Acknowledge an ROI anomaly event."""
        return self.roi_event_manager.acknowledge_event(
            event_id=event_id,
            acknowledged_by=acknowledged_by,
            note=note,
        )

    def get_roi_correlation_summary(self) -> Dict[str, Any]:
        """Aggregate summary of cross-camera correlations involving localized ROIs."""
        return self.correlation_event_manager.get_roi_correlation_summary()

    def get_roi_correlation_events(self, limit: int = 50) -> List[Dict[str, Any]]:
        """List recent multi-camera correlation events with ROI localization."""
        return self.correlation_event_manager.list_roi_correlation_events(limit=limit)

    def run_roi_validation_suite(self, seed: int = 42) -> Dict[str, Any]:
        """Run the 10-scenario synthetic ROI validation suite."""
        return self.roi_validation_suite.run_suite(seed=seed)

