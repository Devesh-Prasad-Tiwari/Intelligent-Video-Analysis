"""
api/camera_manager.py
=====================
Stage 12.1 – Live Surveillance Camera Management Foundation

Provides:
  - SQLite persistence for CCTV / IP camera configurations in reviews.db.
  - Input validation and secure RTSP URL password masking.
  - Independent StreamManager and CameraStreamWorker lifecycle.
  - Automatic reconnection with exponential backoff on temporary disconnection.
  - Graceful shutdown and resource cleanup for cv2.VideoCapture.
"""

from __future__ import annotations

import datetime
import logging
import os
import pathlib
import re
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import cv2
import numpy as np
from pydantic import BaseModel, Field, field_validator

log = logging.getLogger(__name__)

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "reviews.db"


# ─────────────────────────────────────────────────────────────────────────────
# Security Helpers: RTSP Password Masking & Validation
# ─────────────────────────────────────────────────────────────────────────────

def mask_stream_url(url: Optional[str]) -> str:
    """
    Mask password in RTSP / HTTP URLs for safe API responses and logging.
    Example:
      rtsp://admin:secret123@192.168.1.10:554/live -> rtsp://admin:****@192.168.1.10:554/live
    """
    if not url:
        return ""
    # Mask credentials pattern: ://<user>:<password>@ -> ://<user>:****@
    masked = re.sub(r"://([^:@\s]+):([^@\s]+)@", r"://\1:****@", url)
    return masked


def validate_camera_id(cid: str) -> str:
    """Validate camera ID slug format (alphanumeric, hyphen, underscore; 2-64 chars)."""
    if not cid or not isinstance(cid, str):
        raise ValueError("camera_id is required and must be a string.")
    cid = cid.strip()
    if not re.match(r"^[a-zA-Z0-9_\-]{2,64}$", cid):
        raise ValueError(
            "camera_id must be 2-64 characters and contain only letters, numbers, hyphens, and underscores."
        )
    return cid


def validate_stream_url(url: str) -> str:
    """Validate stream URL format. Accepts rtsp://, rtsps://, http://, https://, or video paths."""
    if not url or not isinstance(url, str):
        raise ValueError("Stream URL is required.")
    url = url.strip()
    # Check supported schemes or local file paths for simulation
    lower = url.lower()
    valid_schemes = ("rtsp://", "rtsps://", "http://", "https://")
    if not any(lower.startswith(s) for s in valid_schemes):
        # Allow existing local video file paths for simulated camera streaming
        p = pathlib.Path(url)
        if not (p.exists() or lower.endswith((".mp4", ".avi", ".mkv"))):
            raise ValueError(
                "rtsp_url must begin with rtsp://, rtsps://, http://, https:// or specify a valid video file."
            )
    return url


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic Schemas
# ─────────────────────────────────────────────────────────────────────────────

class CameraRegisterRequest(BaseModel):
    camera_id: str = Field(..., description="Unique alphanumeric identifier (e.g. CAM_PERIMETER_NORTH)")
    camera_name: str = Field(..., min_length=1, max_length=100, description="Human-readable camera label")
    rtsp_url: str = Field(..., min_length=4, max_length=500, description="RTSP or HTTP stream URL")
    location_description: Optional[str] = Field(None, max_length=250, description="Physical location or zone")

    @field_validator("camera_id")
    @classmethod
    def check_camera_id(cls, v: str) -> str:
        return validate_camera_id(v)

    @field_validator("rtsp_url")
    @classmethod
    def check_rtsp_url(cls, v: str) -> str:
        return validate_stream_url(v)


class CameraUpdateRequest(BaseModel):
    camera_name: Optional[str] = Field(None, min_length=1, max_length=100)
    rtsp_url: Optional[str] = Field(None, min_length=4, max_length=500)
    location_description: Optional[str] = Field(None, max_length=250)

    @field_validator("rtsp_url")
    @classmethod
    def check_rtsp_url(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            return validate_stream_url(v)
        return v


class CameraInfo(BaseModel):
    camera_id: str
    camera_name: str
    rtsp_url: str  # Masked when returned via API
    location_description: Optional[str] = None
    status: str = "disconnected"  # "disconnected" | "connecting" | "connected" | "error"
    connection_timestamp: Optional[str] = None
    last_seen: Optional[str] = None
    resolution: Optional[str] = None
    fps: Optional[float] = None
    created_at: str
    error_message: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────────────
# Database Persistence: CameraRepository
# ─────────────────────────────────────────────────────────────────────────────

class CameraRepository:
    """SQLite repository for camera registry."""

    def __init__(self, db_path: pathlib.Path = DB_PATH):
        self.db_path = db_path
        self._ensure_table()

    def _ensure_table(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cameras (
                    camera_id TEXT PRIMARY KEY,
                    camera_name TEXT NOT NULL,
                    rtsp_url TEXT NOT NULL,
                    location_description TEXT,
                    status TEXT NOT NULL DEFAULT 'disconnected',
                    connection_timestamp TEXT,
                    last_seen TEXT,
                    resolution TEXT,
                    fps REAL,
                    created_at TEXT NOT NULL
                )
            """)
            conn.commit()

    def list_cameras(self) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute("""
                SELECT camera_id, camera_name, rtsp_url, location_description,
                       status, connection_timestamp, last_seen, resolution, fps, created_at
                FROM cameras ORDER BY created_at ASC
            """)
            return [dict(r) for r in cur.fetchall()]

    def get_camera(self, camera_id: str) -> Optional[Dict[str, Any]]:
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute("""
                SELECT camera_id, camera_name, rtsp_url, location_description,
                       status, connection_timestamp, last_seen, resolution, fps, created_at
                FROM cameras WHERE camera_id = ?
            """, (camera_id,))
            row = cur.fetchone()
            return dict(row) if row else None

    def add_camera(self, req: CameraRegisterRequest) -> Dict[str, Any]:
        now_str = datetime.datetime.now().isoformat()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                INSERT INTO cameras (
                    camera_id, camera_name, rtsp_url, location_description,
                    status, created_at
                ) VALUES (?, ?, ?, ?, 'disconnected', ?)
            """, (
                req.camera_id,
                req.camera_name,
                req.rtsp_url,
                req.location_description,
                now_str,
            ))
            conn.commit()
        return self.get_camera(req.camera_id)  # type: ignore

    def update_camera(self, camera_id: str, req: CameraUpdateRequest) -> Optional[Dict[str, Any]]:
        existing = self.get_camera(camera_id)
        if not existing:
            return None

        fields: List[str] = []
        vals: List[Any] = []

        if req.camera_name is not None:
            fields.append("camera_name = ?")
            vals.append(req.camera_name)
        if req.rtsp_url is not None:
            fields.append("rtsp_url = ?")
            vals.append(req.rtsp_url)
        if req.location_description is not None:
            fields.append("location_description = ?")
            vals.append(req.location_description)

        if not fields:
            return existing

        vals.append(camera_id)
        query = f"UPDATE cameras SET {', '.join(fields)} WHERE camera_id = ?"
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(query, vals)
            conn.commit()

        return self.get_camera(camera_id)

    def delete_camera(self, camera_id: str) -> bool:
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            cur.execute("DELETE FROM cameras WHERE camera_id = ?", (camera_id,))
            conn.commit()
            return cur.rowcount > 0

    def update_status(
        self,
        camera_id: str,
        status: str,
        connection_timestamp: Optional[str] = None,
        last_seen: Optional[str] = None,
        resolution: Optional[str] = None,
        fps: Optional[float] = None,
    ) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                UPDATE cameras
                SET status = ?,
                    connection_timestamp = COALESCE(?, connection_timestamp),
                    last_seen = COALESCE(?, last_seen),
                    resolution = COALESCE(?, resolution),
                    fps = COALESCE(?, fps)
                WHERE camera_id = ?
            """, (status, connection_timestamp, last_seen, resolution, fps, camera_id))
            conn.commit()


# ─────────────────────────────────────────────────────────────────────────────
# Independent Camera Stream Worker
# ─────────────────────────────────────────────────────────────────────────────

class CameraStreamWorker:
    """
    Manages an independent capture loop and reconnection lifecycle for one camera.
    A failure or timeout on this camera will never crash or block other cameras.
    """

    def __init__(
        self,
        camera_id: str,
        rtsp_url: str,
        repository: CameraRepository,
        open_timeout_ms: int = 4000,
        read_timeout_ms: int = 4000,
        max_reconnect_delay_sec: float = 30.0,
    ):
        self.camera_id = camera_id
        self.raw_url = rtsp_url
        self.repository = repository
        self.open_timeout_ms = open_timeout_ms
        self.read_timeout_ms = read_timeout_ms
        self.max_reconnect_delay_sec = max_reconnect_delay_sec

        # Worker status
        self.status = "disconnected"  # "disconnected" | "connecting" | "connected" | "error"
        self.error_message: Optional[str] = None
        self.connection_timestamp: Optional[str] = None
        self.last_seen: Optional[str] = None
        self.resolution: Optional[str] = None
        self.fps: Optional[float] = None

        # Thread management
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self.latest_frame: Optional[np.ndarray] = None

        # Reconnect telemetry
        self.reconnect_count: int = 0
        self.total_frames_received: int = 0

    def start(self) -> None:
        """Start worker thread."""
        with self._lock:
            if self._thread and self._thread.is_alive():
                log.info("Worker for camera '%s' already running.", self.camera_id)
                return
            self._stop_event.clear()
            self.status = "connecting"
            self.error_message = None
            self.repository.update_status(self.camera_id, status="connecting")
            self._thread = threading.Thread(
                target=self._run_lifecycle,
                name=f"CameraWorker-{self.camera_id}",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout_sec: float = 2.0) -> None:
        """Signal thread to stop and release capture resources."""
        self._stop_event.set()
        if self._cap:
            try:
                self._cap.release()
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout_sec)
        self.status = "disconnected"
        self.repository.update_status(self.camera_id, status="disconnected")

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        """Safely open VideoCapture with timeout properties if supported."""
        try:
            cap = cv2.VideoCapture(self.raw_url)
            if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.open_timeout_ms)
            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.read_timeout_ms)
            return cap
        except Exception as e:
            self.error_message = f"VideoCapture open failed: {e}"
            return None

    def _run_lifecycle(self) -> None:
        """Continuous stream reading loop with automatic reconnection."""
        backoff_sec = 2.0

        while not self._stop_event.is_set():
            log.info("Attempting connection to camera '%s' (masked URL: %s)...",
                     self.camera_id, mask_stream_url(self.raw_url))
            self.status = "connecting"
            self.repository.update_status(self.camera_id, status="connecting")

            cap = self._open_capture()
            if not cap or not cap.isOpened():
                self.status = "error"
                self.error_message = "Failed to establish stream connection (timeout or invalid RTSP stream)."
                self.repository.update_status(self.camera_id, status="error")
                if cap:
                    cap.release()
                if self._stop_event.is_set():
                    break
                # Backoff before reconnect attempt
                self.reconnect_count += 1
                time.sleep(min(backoff_sec, self.max_reconnect_delay_sec))
                backoff_sec = min(backoff_sec * 1.5, self.max_reconnect_delay_sec)
                continue

            # Read test frame to verify actual frame delivery
            ret, frame = cap.read()
            if not ret or frame is None:
                self.status = "error"
                self.error_message = "Stream opened but failed to read initial video frame."
                self.repository.update_status(self.camera_id, status="error")
                cap.release()
                if self._stop_event.is_set():
                    break
                self.reconnect_count += 1
                time.sleep(min(backoff_sec, self.max_reconnect_delay_sec))
                backoff_sec = min(backoff_sec * 1.5, self.max_reconnect_delay_sec)
                continue

            # Connection verified
            self._cap = cap
            h, w = frame.shape[:2]
            try:
                raw_fps = cap.get(cv2.CAP_PROP_FPS)
                fps_val = float(raw_fps) if raw_fps is not None else 25.0
            except (TypeError, ValueError):
                fps_val = 25.0
            if fps_val <= 0 or fps_val > 120:
                fps_val = 25.0

            self.resolution = f"{w}x{h}"
            self.fps = round(float(fps_val), 1)
            self.connection_timestamp = datetime.datetime.now().isoformat()
            self.last_seen = self.connection_timestamp
            self.status = "connected"
            self.error_message = None
            backoff_sec = 2.0  # Reset backoff on successful connection

            self.repository.update_status(
                self.camera_id,
                status="connected",
                connection_timestamp=self.connection_timestamp,
                last_seen=self.last_seen,
                resolution=self.resolution,
                fps=self.fps,
            )
            log.info("Camera '%s' CONNECTED (%s, %.1f fps).", self.camera_id, self.resolution, self.fps)

            # Continuous frame capture loop
            consecutive_read_failures = 0
            while not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret or frame is None:
                    consecutive_read_failures += 1
                    if consecutive_read_failures >= 5:
                        log.warning("Camera '%s' lost frame signal (5 consecutive failures). Reconnecting...", self.camera_id)
                        break
                    time.sleep(0.05)
                    continue

                consecutive_read_failures = 0
                self.latest_frame = frame
                self.total_frames_received += 1
                now_str = datetime.datetime.now().isoformat()
                self.last_seen = now_str

                # Regulate frame rate (~25-30 fps) to avoid burning CPU
                time.sleep(0.02)

            # Release capture before reconnecting or exiting
            try:
                cap.release()
            except Exception:
                pass
            self._cap = None

            if self._stop_event.is_set():
                break

            # If stopped due to signal loss, mark error and attempt reconnect
            self.status = "error"
            self.error_message = "Signal lost during live streaming. Attempting automatic reconnection..."
            self.repository.update_status(self.camera_id, status="error", last_seen=self.last_seen)
            self.reconnect_count += 1
            time.sleep(min(backoff_sec, self.max_reconnect_delay_sec))
            backoff_sec = min(backoff_sec * 1.5, self.max_reconnect_delay_sec)

        self.status = "disconnected"
        self.repository.update_status(self.camera_id, status="disconnected")
        log.info("Lifecycle loop ended for camera '%s'.", self.camera_id)

    def get_telemetry(self) -> Dict[str, Any]:
        """Return real-time status and metrics."""
        return {
            "camera_id": self.camera_id,
            "status": self.status,
            "error_message": self.error_message,
            "connection_timestamp": self.connection_timestamp,
            "last_seen": self.last_seen,
            "resolution": self.resolution,
            "fps": self.fps,
            "total_frames_received": self.total_frames_received,
            "reconnect_count": self.reconnect_count,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Stream Manager: Coordinator of Independent Cameras
# ─────────────────────────────────────────────────────────────────────────────

class CameraStreamManager:
    """
    Manages active camera workers, prevents duplicate connections,
    and guarantees graceful shutdown.
    """

    def __init__(self, repository: Optional[CameraRepository] = None):
        self.repository = repository or CameraRepository()
        self.workers: Dict[str, CameraStreamWorker] = {}
        self._lock = threading.Lock()

    def get_registered_cameras(self) -> List[Dict[str, Any]]:
        """List all cameras with masked URLs and live status overlay."""
        db_cameras = self.repository.list_cameras()
        results: List[Dict[str, Any]] = []

        with self._lock:
            for cam in db_cameras:
                cid = cam["camera_id"]
                cam_copy = dict(cam)
                # Mask credentials
                cam_copy["rtsp_url"] = mask_stream_url(cam["rtsp_url"])

                # Overlay live worker telemetry if active
                worker = self.workers.get(cid)
                if worker:
                    cam_copy["status"] = worker.status
                    cam_copy["error_message"] = worker.error_message
                    if worker.last_seen:
                        cam_copy["last_seen"] = worker.last_seen
                    if worker.resolution:
                        cam_copy["resolution"] = worker.resolution
                    if worker.fps:
                        cam_copy["fps"] = worker.fps
                    if worker.connection_timestamp:
                        cam_copy["connection_timestamp"] = worker.connection_timestamp
                results.append(cam_copy)

        return results

    def get_camera_status(self, camera_id: str) -> Optional[Dict[str, Any]]:
        """Get live status of single camera with masked URL."""
        cam = self.repository.get_camera(camera_id)
        if not cam:
            return None

        cam_copy = dict(cam)
        cam_copy["rtsp_url"] = mask_stream_url(cam["rtsp_url"])

        with self._lock:
            worker = self.workers.get(camera_id)
            if worker:
                cam_copy["status"] = worker.status
                cam_copy["error_message"] = worker.error_message
                cam_copy["last_seen"] = worker.last_seen
                cam_copy["resolution"] = worker.resolution
                cam_copy["fps"] = worker.fps
                cam_copy["connection_timestamp"] = worker.connection_timestamp
                cam_copy["reconnect_count"] = worker.reconnect_count
                cam_copy["total_frames_received"] = worker.total_frames_received

        return cam_copy

    def connect_camera(self, camera_id: str) -> Dict[str, Any]:
        """
        Connect to a camera RTSP stream.
        Rejects duplicate connections.
        """
        with self._lock:
            # Check if camera exists in registry
            cam = self.repository.get_camera(camera_id)
            if not cam:
                raise KeyError(f"Camera '{camera_id}' not found in registry.")

            # Prevent duplicate connection
            worker = self.workers.get(camera_id)
            if worker and worker.status in ("connected", "connecting"):
                return {
                    "status": "already_connected",
                    "camera_id": camera_id,
                    "message": f"Camera '{camera_id}' is already {worker.status}.",
                    "masked_url": mask_stream_url(cam["rtsp_url"]),
                }

            # Stop existing dead worker if present
            if worker:
                worker.stop()

            # Instantiate and launch independent worker
            new_worker = CameraStreamWorker(
                camera_id=camera_id,
                rtsp_url=cam["rtsp_url"],
                repository=self.repository,
            )
            self.workers[camera_id] = new_worker
            new_worker.start()

            return {
                "status": "connecting",
                "camera_id": camera_id,
                "message": f"Connection initiated for camera '{camera_id}'.",
                "masked_url": mask_stream_url(cam["rtsp_url"]),
            }

    def disconnect_camera(self, camera_id: str) -> Dict[str, Any]:
        """Safely disconnect a camera and release resources."""
        with self._lock:
            cam = self.repository.get_camera(camera_id)
            if not cam:
                raise KeyError(f"Camera '{camera_id}' not found in registry.")

            worker = self.workers.pop(camera_id, None)
            if worker:
                worker.stop()

            self.repository.update_status(camera_id, status="disconnected")

            return {
                "status": "disconnected",
                "camera_id": camera_id,
                "message": f"Camera '{camera_id}' disconnected.",
            }

    def delete_camera(self, camera_id: str) -> bool:
        """Disconnect and permanently remove camera from registry."""
        with self._lock:
            worker = self.workers.pop(camera_id, None)
            if worker:
                worker.stop()
            return self.repository.delete_camera(camera_id)

    def shutdown(self) -> None:
        """Graceful shutdown: disconnect all active streams."""
        log.info("Shutting down CameraStreamManager and disconnecting all active streams...")
        with self._lock:
            for cid, worker in list(self.workers.items()):
                try:
                    worker.stop()
                except Exception as e:
                    log.warning("Error stopping worker for camera '%s': %s", cid, e)
            self.workers.clear()


# Global Singleton Stream Manager
camera_stream_manager = CameraStreamManager()
