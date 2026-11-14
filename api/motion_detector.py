"""
api/motion_detector.py
======================
Real-time per-camera motion detection engine for CCTV surveillance streams.

Architecture:
  - Reuses CameraStreamWorker thread-safe latest-frame cache (NO duplicate VideoCapture or decodes).
  - OpenCV-based frame differencing with configurable parameters.
  - Independent per-camera analytics workers operating at target ~5 FPS.
  - Bounded non-blocking processing (skips intermediate frames automatically when behind).
  - Calculates motion presence, percentage, contour count, bounding boxes, and actual analysis FPS.
  - Provides annotated preview and thresholded motion mask generation.

Scientific note:
  This is an unsupervised motion-activity engine. Motion can arise from people,
  vehicles, camera vibration, lighting shifts, or environmental factors. It is NOT
  an incident or intrusion detector.
"""

import cv2
import datetime
import logging
import numpy as np
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger("sih26187.motion")


class MotionDetector:
    """
    OpenCV frame-differencing motion detector for an individual camera stream.
    Maintains independent previous-frame state and computes spatial motion metrics.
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
    ):
        self.analysis_width = analysis_width
        self.analysis_height = analysis_height
        self.blur_kernel = blur_kernel
        self.diff_threshold = diff_threshold
        self.min_contour_area = min_contour_area
        self.morph_kernel_size = morph_kernel_size
        self.motion_percentage_threshold = motion_percentage_threshold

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
    ) -> Dict[str, Any]:
        """
        Process a single video frame and compute motion statistics.

        Pipeline:
          1. Validation & resize to analysis resolution (320x240 default).
          2. Grayscale conversion & Gaussian blur (5x5 default).
          3. Absolute frame differencing against previous frame.
          4. Binary thresholding (threshold 25 default).
          5. Morphological opening to filter sensor and compression noise.
          6. External contour detection and area filtering (min area 150 px).
          7. Motion percentage & bounding region computation.
        """
        now_iso = datetime.datetime.now().isoformat()

        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return {
                "camera_id": camera_id,
                "timestamp": now_iso,
                "motion_detected": False,
                "motion_state": "NO_MOTION",
                "motion_percentage": 0.0,
                "motion_pixel_count": 0,
                "motion_contour_count": 0,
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
                    "motion_pixel_count": 0,
                    "motion_contour_count": 0,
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
                    "motion_pixel_count": 0,
                    "motion_contour_count": 0,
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

            # 7. Find motion contours
            contours, _ = cv2.findContours(thresh_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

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

            # 8. Compute metrics
            total_pixels = self.analysis_width * self.analysis_height
            motion_pixel_count = int(cv2.countNonZero(thresh_clean))
            motion_percentage = round((motion_pixel_count / total_pixels) * 100.0, 2)
            contour_count = len(valid_contours)

            motion_detected = (motion_percentage >= self.motion_percentage_threshold) and (contour_count > 0)
            motion_state = "MOTION_DETECTED" if motion_detected else "NO_MOTION"

            # Overlay HUD telemetry on annotated frame
            color = (0, 165, 255) if motion_detected else (0, 255, 0)
            cv2.putText(
                annotated,
                f"Motion: {motion_percentage:.2f}% | Regions: {contour_count}",
                (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                annotated,
                f"State: {motion_state} ({analysis_fps:.1f} fps)",
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )

            # 9. Update state
            self.prev_gray = blurred
            self.latest_mask = thresh_clean
            self.latest_annotated = annotated

            stats = {
                "camera_id": camera_id,
                "timestamp": now_iso,
                "motion_detected": motion_detected,
                "motion_state": motion_state,
                "motion_percentage": motion_percentage,
                "motion_pixel_count": motion_pixel_count,
                "motion_contour_count": contour_count,
                "largest_motion_region": largest_region,
                "analysis_fps": round(analysis_fps, 1),
                "frame_sequence_number": frame_seq,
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
                # Return placeholder empty 320x240 image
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
    """

    def __init__(
        self,
        camera_id: str,
        camera_manager: Any,
        target_fps: float = 5.0,
        detector_kwargs: Optional[Dict[str, Any]] = None,
    ):
        self.camera_id = camera_id
        self.camera_manager = camera_manager
        self.target_fps = max(1.0, min(float(target_fps), 30.0))
        self.detector = MotionDetector(**(detector_kwargs or {}))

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
        """Return thread-safe latest statistics for this camera."""
        stats = self.detector.latest_stats.copy() if self.detector.latest_stats else {}
        if not stats:
            stats = {
                "camera_id": self.camera_id,
                "timestamp": datetime.datetime.now().isoformat(),
                "motion_detected": False,
                "motion_state": "NO_MOTION",
                "motion_percentage": 0.0,
                "motion_pixel_count": 0,
                "motion_contour_count": 0,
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
        return stats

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
                # Camera disconnected / connecting / error; sleep briefly and retry
                time.sleep(0.1)
                continue

            # Fetch latest frame thread-safely from existing cache
            frame_seq, frame, frame_epoch = worker.get_latest_frame(copy=True)

            if frame is None or frame_seq == self.last_frame_seq_processed:
                # No new frame arrived yet, or video is paused
                time.sleep(0.04)
                continue

            # Check for skipped frames (if frame_seq advanced more than 1)
            if self.last_frame_seq_processed > 0 and frame_seq > self.last_frame_seq_processed + 1:
                self.skipped_frames += (frame_seq - self.last_frame_seq_processed - 1)

            self.last_frame_seq_processed = frame_seq

            # Process frame through MotionDetector
            t_proc_start = time.time()
            self.detector.process_frame(
                frame=frame,
                frame_seq=frame_seq,
                camera_id=self.camera_id,
                analysis_fps=self.actual_analysis_fps,
            )
            proc_duration = time.time() - t_proc_start
            self.avg_latency_ms = (self.avg_latency_ms * 0.9) + (proc_duration * 1000.0 * 0.1)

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
    Global manager for multi-camera real-time motion analytics.
    Maintains per-camera analytics workers, coordinates start/stop lifecycle,
    and aggregates status across all cameras.
    """

    def __init__(self, camera_manager: Any, default_analysis_fps: float = 5.0):
        self.camera_manager = camera_manager
        self.default_analysis_fps = default_analysis_fps
        self.workers: Dict[str, CameraAnalyticsWorker] = {}
        self.is_running: bool = False
        self._lock = threading.Lock()

    def start_analytics(self, camera_ids: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Start analytics for connected cameras.
        If camera_ids is None, starts analytics for all registered cameras.
        Auto-connects registered cameras if they are currently idle.
        """
        with self._lock:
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
                    self.workers[cid] = CameraAnalyticsWorker(
                        camera_id=cid,
                        camera_manager=self.camera_manager,
                        target_fps=self.default_analysis_fps,
                    )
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
        """Stop all running analytics workers cleanly."""
        with self._lock:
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
        # Validate camera existence
        cam_info = self.camera_manager.get_camera(camera_id)
        if not cam_info:
            raise KeyError(f"Camera '{camera_id}' not found.")

        with self._lock:
            worker = self.workers.get(camera_id)
            if worker and worker.is_alive():
                return worker.get_latest_stats()

            # Return inactive default stats
            return {
                "camera_id": camera_id,
                "timestamp": datetime.datetime.now().isoformat(),
                "motion_detected": False,
                "motion_state": "NO_MOTION",
                "motion_percentage": 0.0,
                "motion_pixel_count": 0,
                "motion_contour_count": 0,
                "largest_motion_region": None,
                "analysis_fps": 0.0,
                "frame_sequence_number": 0,
                "status": "INACTIVE",
                "error_message": None,
            }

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

            # Fallback placeholder JPEG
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
