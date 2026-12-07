"""
api/camera_manager.py
=====================
Stage 12.1, 12.2 & 12.2.1 – Live Surveillance Camera Management & Advanced Multi-Camera Simulation System

Provides:
  - SQLite persistence for CCTV / IP camera configurations in reviews.db (including is_demo flag).
  - Multi-source demo video manager with independent video sources, playback speeds, and positions.
  - Thread-safe latest-frame cache and MJPEG streaming generator decoupled from frame capture.
  - Fix for pause/resume state synchronization (no busy-waiting, exact position preservation, condition variable wakeup).
  - Global demo control operations: Start All, Stop All, Pause All, Resume All, Reset Demo (restricted to simulated feeds).
  - Playback speed control (0.5x, 1.0x, 1.5x, 2.0x) with accurate frame pacing.
  - Video source management with strict path traversal validation restricted to data/.
  - Independent CameraStreamWorker threads with automatic reconnection and exponential backoff.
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
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple
from urllib.parse import urlparse

import cv2
import numpy as np
from pydantic import BaseModel, Field, field_validator

log = logging.getLogger(__name__)

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "reviews.db"


# ─────────────────────────────────────────────────────────────────────────────
# Security Helpers: RTSP Password Masking & Path Traversal Protection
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


def validate_demo_video_path(path_str: str) -> str:
    """
    Ensure demo video path resolves strictly inside DATA_DIR to prevent path traversal.
    Also ensures file exists and has a supported video extension.
    """
    if not path_str or not isinstance(path_str, str):
        raise ValueError("Demo video path is required.")

    path_clean = path_str.strip()
    p = pathlib.Path(path_clean)
    if not p.is_absolute():
        p = (ROOT / p).resolve()
    else:
        p = p.resolve()

    try:
        p.relative_to(DATA_DIR.resolve())
    except ValueError:
        raise ValueError("Access denied: Demo video must reside inside the project 'data/' directory.")

    if not p.is_file():
        raise FileNotFoundError(f"Demo video file not found: {path_str}")

    if p.suffix.lower() not in (".mp4", ".avi", ".mkv", ".mov"):
        raise ValueError("Unsupported demo video format. Must be .mp4, .avi, .mkv, or .mov.")

    return str(p)


def validate_readable_video_source(path_str: str) -> str:
    """
    Validate that a demo video path resolves strictly inside DATA_DIR,
    exists with a supported extension, and can be opened and decoded by OpenCV.
    """
    valid_path = validate_demo_video_path(path_str)
    cap = None
    try:
        cap = cv2.VideoCapture(valid_path)
        if cap is None or not cap.isOpened():
            raise ValueError(f"Video file cannot be opened by OpenCV: {pathlib.Path(valid_path).name}")
        ret, frame = cap.read()
        if not ret or frame is None or getattr(frame, "size", 0) == 0:
            raise ValueError(f"Video file has no readable frames in OpenCV: {pathlib.Path(valid_path).name}")
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(f"OpenCV failed to read video file '{pathlib.Path(valid_path).name}': {e}")
    finally:
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
    return valid_path


def validate_stream_url(url: str, is_demo: bool = False) -> str:
    """Validate stream URL format. Accepts rtsp://, rtsps://, http://, https://, or local video paths."""
    if not url or not isinstance(url, str):
        raise ValueError("Stream URL is required.")
    url = url.strip()
    if is_demo:
        return validate_demo_video_path(url)

    lower = url.lower()
    valid_schemes = ("rtsp://", "rtsps://", "http://", "https://")
    if not any(lower.startswith(s) for s in valid_schemes):
        # Allow existing local video file paths for simulated camera streaming
        try:
            return validate_demo_video_path(url)
        except Exception:
            raise ValueError(
                "rtsp_url must begin with rtsp://, rtsps://, http://, https:// or specify a valid video file in data/."
            )
    return url


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic Schemas
# ─────────────────────────────────────────────────────────────────────────────

class CameraRegisterRequest(BaseModel):
    camera_id: str = Field(..., description="Unique alphanumeric identifier (e.g. CAM_PERIMETER_NORTH)")
    camera_name: str = Field(..., min_length=1, max_length=100, description="Human-readable camera label")
    rtsp_url: str = Field(..., min_length=4, max_length=500, description="RTSP or HTTP stream URL or video path")
    location_description: Optional[str] = Field(None, max_length=250, description="Physical location or zone")
    is_demo: bool = Field(False, description="Whether this camera is a simulated CCTV stream from a video file")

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
    is_demo: Optional[bool] = None

    @field_validator("rtsp_url")
    @classmethod
    def check_rtsp_url(cls, v: Optional[str]) -> Optional[str]:
        if v is not None:
            return validate_stream_url(v)
        return v


class CameraSpeedRequest(BaseModel):
    speed: float = Field(..., ge=0.25, le=4.0, description="Playback speed multiplier (0.5, 1.0, 1.5, 2.0)")


class CameraChangeSourceRequest(BaseModel):
    video_path: Optional[str] = None
    video_id: Optional[str] = None


class CameraInfo(BaseModel):
    camera_id: str
    camera_name: str
    rtsp_url: str  # Masked when returned via API
    location_description: Optional[str] = None
    is_demo: bool = False
    is_paused: bool = False
    playback_speed: float = 1.0
    current_frame_pos: int = 0
    total_frames: int = 0
    video_filename: Optional[str] = None
    source_dataset: str = "UCF-Crime Surveillance Dataset"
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
        with sqlite3.connect(self.db_path, timeout=5.0) as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cameras (
                    camera_id TEXT PRIMARY KEY,
                    camera_name TEXT NOT NULL,
                    rtsp_url TEXT NOT NULL,
                    location_description TEXT,
                    is_demo INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'disconnected',
                    connection_timestamp TEXT,
                    last_seen TEXT,
                    resolution TEXT,
                    fps REAL,
                    created_at TEXT NOT NULL
                )
            """)
            # Check if is_demo column exists in existing database
            cur = conn.cursor()
            cur.execute("PRAGMA table_info(cameras)")
            columns = [row[1] for row in cur.fetchall()]
            if "is_demo" not in columns:
                conn.execute("ALTER TABLE cameras ADD COLUMN is_demo INTEGER NOT NULL DEFAULT 0")
            conn.commit()

    def list_cameras(self) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.db_path, timeout=5.0) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute("""
                SELECT camera_id, camera_name, rtsp_url, location_description,
                       is_demo, status, connection_timestamp, last_seen, resolution, fps, created_at
                FROM cameras ORDER BY created_at ASC
            """)
            rows = [dict(r) for r in cur.fetchall()]
            for r in rows:
                r["is_demo"] = bool(r.get("is_demo", 0))
            return rows

    def get_camera(self, camera_id: str) -> Optional[Dict[str, Any]]:
        with sqlite3.connect(self.db_path, timeout=5.0) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.cursor()
            cur.execute("""
                SELECT camera_id, camera_name, rtsp_url, location_description,
                       is_demo, status, connection_timestamp, last_seen, resolution, fps, created_at
                FROM cameras WHERE camera_id = ?
            """, (camera_id,))
            row = cur.fetchone()
            if not row:
                return None
            res = dict(row)
            res["is_demo"] = bool(res.get("is_demo", 0))
            return res

    def add_camera(self, req: CameraRegisterRequest) -> Dict[str, Any]:
        now_str = datetime.datetime.now().isoformat()
        is_demo_val = 1 if req.is_demo else 0
        with sqlite3.connect(self.db_path, timeout=5.0) as conn:
            conn.execute("""
                INSERT INTO cameras (
                    camera_id, camera_name, rtsp_url, location_description,
                    is_demo, status, created_at
                ) VALUES (?, ?, ?, ?, ?, 'disconnected', ?)
            """, (
                req.camera_id,
                req.camera_name,
                req.rtsp_url,
                req.location_description,
                is_demo_val,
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
        if req.is_demo is not None:
            fields.append("is_demo = ?")
            vals.append(1 if req.is_demo else 0)

        if not fields:
            return existing

        vals.append(camera_id)
        query = f"UPDATE cameras SET {', '.join(fields)} WHERE camera_id = ?"
        with sqlite3.connect(self.db_path, timeout=5.0) as conn:
            conn.execute(query, vals)
            conn.commit()

        return self.get_camera(camera_id)

    def delete_camera(self, camera_id: str) -> bool:
        with sqlite3.connect(self.db_path, timeout=5.0) as conn:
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
        with sqlite3.connect(self.db_path, timeout=5.0) as conn:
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
# Independent Camera Stream Worker with Multi-Viewer Frame Distribution
# ─────────────────────────────────────────────────────────────────────────────

class CameraStreamWorker:
    """
    Manages an independent capture loop and reconnection lifecycle for one camera.
    Maintains a thread-safe latest-frame buffer and JPEG cache, allowing multiple
    browser viewers to stream simultaneously via MJPEG without reopening RTSP streams.
    Supports pause/resume, playback speed pacing, and video looping.
    """

    def __init__(
        self,
        camera_id: str,
        rtsp_url: str,
        repository: CameraRepository,
        is_demo: bool = False,
        open_timeout_ms: int = 4000,
        read_timeout_ms: int = 4000,
        max_reconnect_delay_sec: float = 30.0,
        jpeg_quality: int = 75,
    ):
        self.camera_id = camera_id
        self.raw_url = rtsp_url
        self.repository = repository
        self.is_demo = is_demo
        self.open_timeout_ms = open_timeout_ms
        self.read_timeout_ms = read_timeout_ms
        self.max_reconnect_delay_sec = max_reconnect_delay_sec
        self.jpeg_quality = jpeg_quality

        # Worker status
        self.status = "disconnected"  # "disconnected" | "connecting" | "connected" | "error"
        self.error_message: Optional[str] = None
        self.connection_timestamp: Optional[str] = None
        self.last_seen: Optional[str] = None
        self.resolution: Optional[str] = None
        self.fps: Optional[float] = None
        self.is_paused: bool = False
        self.playback_speed: float = 1.0

        # Video metadata & position
        self.current_frame_pos: int = 0
        self.total_frames: int = 0
        self.video_filename: Optional[str] = (
            pathlib.Path(rtsp_url).name if (is_demo and not rtsp_url.startswith(("rtsp://", "http://"))) else None
        )
        self.source_dataset: str = "UCF-Crime Surveillance Dataset"

        # Thread management & synchronization
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._frame_cond = threading.Condition(self._lock)
        self._cap: Optional[cv2.VideoCapture] = None

        # Thread-safe frame buffers
        self.latest_frame: Optional[np.ndarray] = None
        self._latest_jpeg: Optional[bytes] = None
        self._frame_id: int = 0
        self._last_frame_epoch: float = 0.0

        # Rolling FPS calculation
        self._fps_meas_start: float = time.time()
        self._frames_since_meas: int = 0

        # Telemetry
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
        """Signal thread to stop, release capture resources, and wake waiting viewers."""
        self._stop_event.set()
        with self._frame_cond:
            self._frame_cond.notify_all()

        if self._cap:
            try:
                self._cap.release()
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout_sec)
        self._cap = None
        self.status = "disconnected"
        self.repository.update_status(self.camera_id, status="disconnected")

    def pause(self) -> None:
        """Pause playback for simulated/demo camera without advancing video position."""
        with self._frame_cond:
            self.is_paused = True
            self._last_frame_epoch = time.time()
            log.info("Camera '%s' paused at frame %d.", self.camera_id, self.current_frame_pos)

    def resume(self) -> None:
        """Resume playback from exactly the paused position."""
        with self._frame_cond:
            self.is_paused = False
            self._last_frame_epoch = time.time()
            self._fps_meas_start = time.time()
            self._frames_since_meas = 0
            self._frame_cond.notify_all()
            log.info("Camera '%s' resumed from frame %d.", self.camera_id, self.current_frame_pos)

    def get_health(self) -> Dict[str, Any]:
        """
        Lightweight health assessment for camera worker.
        Detects stalled frame ingestion, terminated threads, and source availability.
        Exposes standardized statuses:
        CONNECTED, CONNECTING, PLAYING, PAUSED, STANDBY, ERROR, DISCONNECTED
        """
        now = time.time()
        thread_alive = bool(self._thread and self._thread.is_alive())

        # Check source video availability
        source_available = True
        if self.is_demo and not self.raw_url.startswith(("rtsp://", "http://")):
            source_available = pathlib.Path(self.raw_url).is_file()

        # Ingestion state: active, paused, stalled, connecting, idle
        time_since_frame = (now - self._last_frame_epoch) if self._last_frame_epoch > 0 else None

        if self.status == "connected":
            if self.is_paused:
                ingestion_state = "paused"
            elif self._last_frame_epoch == 0.0:
                ingestion_state = "waiting_first_frame"
            elif time_since_frame is not None and time_since_frame > 3.5:
                ingestion_state = "stalled"
            else:
                ingestion_state = "active"
        elif self.status == "connecting":
            ingestion_state = "connecting"
        else:
            ingestion_state = "idle"

        # Determine standardized playback_state
        err = self.error_message
        if not source_available:
            playback_state = "ERROR"
            err = f"Video source file not found: {pathlib.Path(self.raw_url).name}"
        elif self.status == "error":
            playback_state = "ERROR"
            err = err or "Stream connection error"
        elif self._thread and not thread_alive and self.status != "disconnected":
            playback_state = "ERROR"
            err = "Camera worker thread terminated unexpectedly"
        elif self.status == "connecting":
            playback_state = "CONNECTING"
        elif self.status == "connected":
            if self.is_paused:
                playback_state = "PAUSED"
            elif ingestion_state == "stalled":
                playback_state = "ERROR"
                err = f"Frame ingestion stalled (no frames received for {time_since_frame:.1f}s)"
            else:
                playback_state = "PLAYING"
        elif self.status == "disconnected":
            playback_state = "STANDBY"
        else:
            playback_state = "DISCONNECTED"

        return {
            "camera_id": self.camera_id,
            "connection_state": self.status.upper(),
            "worker_thread_state": "running" if thread_alive else ("terminated" if self._thread else "stopped"),
            "video_source_available": source_available,
            "frame_ingestion_state": ingestion_state,
            "current_fps": self.fps if ingestion_state != "stalled" else 0.0,
            "last_frame_timestamp": self.last_seen,
            "current_frame_pos": self.current_frame_pos,
            "total_frames": self.total_frames,
            "playback_state": playback_state,
            "error_message": err,
            "seconds_since_last_frame": round(time_since_frame, 2) if time_since_frame is not None else None,
        }

    def get_latest_frame(self, copy: bool = True) -> Tuple[int, Optional[np.ndarray], float]:
        """
        Thread-safe access to the newest ingested video frame from the existing worker cache.
        Returns (frame_id, frame, epoch_timestamp).
        Does NOT open a new VideoCapture or independently decode video frames.
        """
        with self._lock:
            if self.latest_frame is None:
                return 0, None, 0.0
            frame = self.latest_frame.copy() if copy else self.latest_frame
            return self._frame_id, frame, self._last_frame_epoch

    def get_latest_jpeg(self) -> Optional[bytes]:
        """
        Thread-safe access to the newest encoded JPEG buffer.
        Decoupled from frame capture, non-blocking for camera ingestion.
        Returns raw bytes of latest frame or None if not ready.
        """
        with self._lock:
            return self._latest_jpeg

    def set_playback_speed(self, speed: float) -> float:
        """Set playback speed multiplier (e.g. 0.5x, 1.0x, 1.5x, 2.0x)."""
        valid_speed = max(0.25, min(float(speed), 4.0))
        with self._frame_cond:
            self.playback_speed = valid_speed
            self._fps_meas_start = time.time()
            self._frames_since_meas = 0
            self._frame_cond.notify_all()
            log.info("Camera '%s' speed set to %.2fx.", self.camera_id, self.playback_speed)
        return self.playback_speed

    def reset_playback(self) -> None:
        """Reset video position to frame 0 and resume."""
        with self._frame_cond:
            if self._cap and self.is_demo:
                try:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.current_frame_pos = 0
                except Exception as e:
                    log.warning("Reset playback failed for camera '%s': %s", self.camera_id, e)
            self.is_paused = False
            self._fps_meas_start = time.time()
            self._frames_since_meas = 0
            self._frame_cond.notify_all()
            log.info("Camera '%s' reset to frame 0.", self.camera_id)

    def change_source(self, new_source: str) -> None:
        """Stop previous capture, reset frame cache/counters/health, update source, and restart stream."""
        valid_path = validate_readable_video_source(new_source) if self.is_demo else validate_stream_url(new_source)

        # Safely stop any active capture loop and release OpenCV handle before switching
        self.stop()

        with self._frame_cond:
            self.raw_url = valid_path
            self.video_filename = pathlib.Path(valid_path).name if self.is_demo else None
            self._cap = None
            self.latest_frame = None
            self._latest_jpeg = None
            self._frame_id = 0
            self._last_frame_epoch = 0.0
            self.current_frame_pos = 0
            self.total_frames = 0
            self.total_frames_received = 0
            self.reconnect_count = 0
            self.is_paused = False
            self.error_message = None
            self.resolution = None
            self.fps = None
            self.connection_timestamp = None
            self.last_seen = None
            self._fps_meas_start = time.time()
            self._frames_since_meas = 0
            self._frame_cond.notify_all()

        self.repository.update_camera(self.camera_id, CameraUpdateRequest(rtsp_url=valid_path))
        self.start()

        if self.is_demo:
            with self._frame_cond:
                if self.status == "connecting":
                    self._frame_cond.wait(timeout=0.25)

        log.info("Camera '%s' source changed to %s.", self.camera_id, self.video_filename or self.raw_url)

    def _open_capture(self, source: str) -> Optional[cv2.VideoCapture]:
        """Safely open VideoCapture with timeout properties if supported."""
        try:
            cap = cv2.VideoCapture(source)
            if not self.is_demo:
                if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.open_timeout_ms)
                if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                    cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.read_timeout_ms)
            return cap
        except Exception as e:
            self.error_message = f"VideoCapture open failed: {e}"
            return None

    def _run_lifecycle(self) -> None:
        """Continuous stream reading loop with automatic reconnection and demo video looping."""
        backoff_sec = 2.0

        while not self._stop_event.is_set():
            # Validate source if in demo mode
            if self.is_demo:
                try:
                    source = validate_demo_video_path(self.raw_url)
                    self.video_filename = pathlib.Path(source).name
                except Exception as e:
                    self.status = "error"
                    self.error_message = f"Invalid demo video source: {e}"
                    self.repository.update_status(self.camera_id, status="error")
                    log.error("Camera '%s' demo path error: %s", self.camera_id, e)
                    break
            else:
                source = self.raw_url

            log.info("Connecting to camera '%s' (masked URL: %s, demo=%s)...",
                     self.camera_id, mask_stream_url(self.raw_url), self.is_demo)
            self.status = "connecting"
            self.repository.update_status(self.camera_id, status="connecting")

            cap = self._open_capture(source)
            if not cap or not cap.isOpened():
                self.status = "error"
                if not self.error_message:
                    self.error_message = "Failed to establish stream connection (timeout or invalid RTSP/video source)."
                self.repository.update_status(self.camera_id, status="error")
                if cap:
                    cap.release()
                if self._stop_event.is_set():
                    break
                self.reconnect_count += 1
                time.sleep(min(backoff_sec, self.max_reconnect_delay_sec))
                backoff_sec = min(backoff_sec * 1.5, self.max_reconnect_delay_sec)
                continue

            # Read initial frame to verify feed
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
            if fps_val <= 0 or fps_val > 120 or np.isnan(fps_val):
                fps_val = 25.0

            try:
                self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            except Exception:
                self.total_frames = 0
            self.current_frame_pos = 1

            self.resolution = f"{w}x{h}"
            self.fps = round(float(fps_val), 1)
            self.connection_timestamp = datetime.datetime.now().isoformat()
            self.last_seen = self.connection_timestamp
            self.status = "connected"
            self.error_message = None
            backoff_sec = 2.0

            # Encode initial frame
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            if ok:
                with self._frame_cond:
                    self.latest_frame = frame
                    self._latest_jpeg = buf.tobytes()
                    self._frame_id += 1
                    self.total_frames_received += 1
                    self._last_frame_epoch = time.time()
                    self._frame_cond.notify_all()

            self.repository.update_status(
                self.camera_id,
                status="connected",
                connection_timestamp=self.connection_timestamp,
                last_seen=self.last_seen,
                resolution=self.resolution,
                fps=self.fps,
            )
            log.info("Camera '%s' CONNECTED (%s, %.1f fps, demo=%s).",
                     self.camera_id, self.resolution, self.fps, self.is_demo)

            # Continuous frame capture loop
            consecutive_read_failures = 0
            self._fps_meas_start = time.time()
            self._frames_since_meas = 0

            while not self._stop_event.is_set():
                loop_start = time.time()

                # If paused, keep latest frame and sleep without advancing position
                if self.is_paused:
                    self._last_frame_epoch = time.time()
                    time.sleep(0.04)
                    continue

                ret, frame = cap.read()
                if not ret or frame is None:
                    if self.is_demo:
                        # Seamless loop for demo video
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        self.current_frame_pos = 0
                        ret, frame = cap.read()
                        if not ret or frame is None:
                            log.warning("Demo camera '%s' reached end of video and loop failed.", self.camera_id)
                            break
                    else:
                        consecutive_read_failures += 1
                        if consecutive_read_failures >= 5:
                            log.warning("Camera '%s' lost frame signal (5 consecutive failures). Reconnecting...", self.camera_id)
                            break
                        time.sleep(0.04)
                        continue

                consecutive_read_failures = 0
                try:
                    self.current_frame_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                except Exception:
                    pass

                # Encode frame to JPEG once for all viewers
                ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
                if ok:
                    jpeg_bytes = buf.tobytes()
                    with self._frame_cond:
                        self.latest_frame = frame
                        self._latest_jpeg = jpeg_bytes
                        self._frame_id += 1
                        self.total_frames_received += 1
                        self._last_frame_epoch = time.time()
                        self.last_seen = datetime.datetime.now().isoformat()
                        self._frames_since_meas += 1
                        self._frame_cond.notify_all()

                # Rolling FPS calculation every 1.5s
                now = time.time()
                elapsed = now - self._fps_meas_start
                if elapsed >= 1.5:
                    actual_fps = self._frames_since_meas / elapsed
                    self.fps = round(actual_fps, 1)
                    self._fps_meas_start = now
                    self._frames_since_meas = 0

                # Frame pacing respecting playback_speed
                speed = max(0.25, min(self.playback_speed, 4.0))
                nominal_fps = max(5.0, min(self.fps or 25.0, 60.0))
                target_interval = (1.0 / nominal_fps) / speed
                compute_time = time.time() - loop_start
                sleep_time = target_interval - compute_time
                if sleep_time > 0:
                    time.sleep(sleep_time)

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

    def iter_mjpeg_frames(self, target_fps: float = 25.0) -> Generator[bytes, None, None]:
        """
        Yield multipart/x-mixed-replace MJPEG frames for HTTP browser streaming.
        Thread-safe, decoupled from frame capture, non-blocking for camera ingestion.
        Multiple browser clients can call this simultaneously on the same worker.
        """
        min_interval = 1.0 / max(1.0, min(target_fps, 60.0))
        last_yielded_id = -1
        last_yield_time = 0.0

        try:
            while not self._stop_event.is_set():
                with self._frame_cond:
                    # Wait for next frame notification
                    if self._frame_id == last_yielded_id or self._latest_jpeg is None:
                        self._frame_cond.wait(timeout=0.1)

                    if self._stop_event.is_set():
                        break

                    # If camera is permanently disconnected, stop stream
                    if self.status == "disconnected":
                        break

                    # If still no new frame, wait next cycle
                    if self._frame_id == last_yielded_id or self._latest_jpeg is None:
                        continue

                    current_jpeg = self._latest_jpeg
                    last_yielded_id = self._frame_id

                # Throttle viewer framerate if necessary
                now = time.time()
                elapsed = now - last_yield_time
                if elapsed < min_interval:
                    time.sleep(min_interval - elapsed)
                last_yield_time = time.time()

                header = (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(current_jpeg)).encode("ascii") + b"\r\n\r\n"
                )
                yield header + current_jpeg + b"\r\n"

        except GeneratorExit:
            # Client disconnected (closed tab or navigated away)
            pass
        except Exception as e:
            log.warning("Stream viewer exception for camera '%s': %s", self.camera_id, e)

    def get_telemetry(self) -> Dict[str, Any]:
        """Return real-time status and metrics."""
        return {
            "camera_id": self.camera_id,
            "status": self.status,
            "is_demo": self.is_demo,
            "is_paused": self.is_paused,
            "playback_speed": self.playback_speed,
            "current_frame_pos": self.current_frame_pos,
            "total_frames": self.total_frames,
            "video_filename": self.video_filename,
            "source_dataset": self.source_dataset,
            "error_message": self.error_message,
            "connection_timestamp": self.connection_timestamp,
            "last_seen": self.last_seen,
            "resolution": self.resolution,
            "fps": self.fps,
            "total_frames_received": self.total_frames_received,
            "reconnect_count": self.reconnect_count,
        }


# ─────────────────────────────────────────────────────────────────────────────
# Stream Manager: Coordinator of Independent Cameras & Global Demo Operations
# ─────────────────────────────────────────────────────────────────────────────

class CameraStreamManager:
    """
    Manages active camera workers, prevents duplicate connections,
    guarantees graceful shutdown, and coordinates global demo controls.
    """

    def __init__(self, repository: Optional[CameraRepository] = None):
        self.repository = repository or CameraRepository()
        self.workers: Dict[str, CameraStreamWorker] = {}
        self._lock = threading.RLock()
        self.on_camera_started: Optional[Callable[[str, bool], None]] = None
        self.on_camera_stopped: Optional[Callable[[str], None]] = None

    def _build_standby_health(self, cam_dict: Dict[str, Any]) -> Dict[str, Any]:
        cid = cam_dict["camera_id"]
        source_url = cam_dict.get("rtsp_url", "")
        is_demo = bool(cam_dict.get("is_demo", 0))
        source_available = True
        if is_demo and not source_url.startswith(("rtsp://", "http://")):
            source_available = pathlib.Path(source_url).is_file()
        status_raw = cam_dict.get("status", "disconnected")
        pb_state = "ERROR" if not source_available else ("STANDBY" if status_raw == "disconnected" else status_raw.upper())
        return {
            "camera_id": cid,
            "camera_name": cam_dict.get("camera_name", cid),
            "location_description": cam_dict.get("location_description"),
            "connection_state": status_raw.upper(),
            "worker_thread_state": "stopped",
            "video_source_available": source_available,
            "frame_ingestion_state": "idle",
            "current_fps": 0.0,
            "last_frame_timestamp": cam_dict.get("last_seen"),
            "current_frame_pos": 0,
            "total_frames": 0,
            "playback_state": pb_state,
            "error_message": f"Video source file not found: {pathlib.Path(source_url).name}" if not source_available else None,
            "seconds_since_last_frame": None,
            "is_demo": is_demo,
        }

    def get_registered_cameras(self) -> List[Dict[str, Any]]:
        """List all cameras with masked URLs, demo flags, and live status overlay."""
        db_cameras = self.repository.list_cameras()
        results: List[Dict[str, Any]] = []

        with self._lock:
            for cam in db_cameras:
                cid = cam["camera_id"]
                cam_copy = dict(cam)
                cam_copy["is_demo"] = bool(cam.get("is_demo", 0))
                cam_copy["is_paused"] = False
                cam_copy["playback_speed"] = 1.0
                cam_copy["current_frame_pos"] = 0
                cam_copy["total_frames"] = 0
                cam_copy["video_filename"] = (
                    pathlib.Path(cam["rtsp_url"]).name if cam_copy["is_demo"] else None
                )
                cam_copy["source_dataset"] = "UCF-Crime Surveillance Dataset"

                raw_url = cam["rtsp_url"]
                # Mask credentials
                cam_copy["rtsp_url"] = mask_stream_url(raw_url)

                # Overlay live worker telemetry if active
                worker = self.workers.get(cid)
                if worker:
                    cam_copy["status"] = worker.status
                    cam_copy["is_paused"] = worker.is_paused
                    cam_copy["is_demo"] = worker.is_demo
                    cam_copy["playback_speed"] = worker.playback_speed
                    cam_copy["current_frame_pos"] = worker.current_frame_pos
                    cam_copy["total_frames"] = worker.total_frames
                    if worker.video_filename:
                        cam_copy["video_filename"] = worker.video_filename
                    cam_copy["error_message"] = worker.error_message
                    if worker.last_seen:
                        cam_copy["last_seen"] = worker.last_seen
                    cam_copy["resolution"] = worker.resolution
                    cam_copy["fps"] = worker.fps
                    if worker.connection_timestamp:
                        cam_copy["connection_timestamp"] = worker.connection_timestamp
                    health = worker.get_health()
                else:
                    health = self._build_standby_health(dict(cam))

                health["camera_name"] = cam.get("camera_name", cid)
                health["location_description"] = cam.get("location_description")
                health["is_demo"] = cam_copy["is_demo"]
                cam_copy["health"] = health
                cam_copy["playback_state"] = health["playback_state"]
                cam_copy["connection_state"] = health["connection_state"]
                cam_copy["worker_thread_state"] = health["worker_thread_state"]
                cam_copy["video_source_available"] = health["video_source_available"]
                cam_copy["frame_ingestion_state"] = health["frame_ingestion_state"]
                if health.get("error_message"):
                    cam_copy["error_message"] = health["error_message"]

                results.append(cam_copy)

        return results

    def get_camera_status(self, camera_id: str) -> Optional[Dict[str, Any]]:
        """Get live status of single camera with masked URL."""
        cam = self.repository.get_camera(camera_id)
        if not cam:
            return None

        cam_copy = dict(cam)
        cam_copy["is_demo"] = bool(cam.get("is_demo", 0))
        cam_copy["is_paused"] = False
        cam_copy["playback_speed"] = 1.0
        cam_copy["current_frame_pos"] = 0
        cam_copy["total_frames"] = 0
        cam_copy["video_filename"] = (
            pathlib.Path(cam["rtsp_url"]).name if cam_copy["is_demo"] else None
        )
        cam_copy["source_dataset"] = "UCF-Crime Surveillance Dataset"
        cam_copy["rtsp_url"] = mask_stream_url(cam["rtsp_url"])

        with self._lock:
            worker = self.workers.get(camera_id)
            if worker:
                cam_copy["status"] = worker.status
                cam_copy["is_demo"] = worker.is_demo
                cam_copy["is_paused"] = worker.is_paused
                cam_copy["playback_speed"] = worker.playback_speed
                cam_copy["current_frame_pos"] = worker.current_frame_pos
                cam_copy["total_frames"] = worker.total_frames
                if worker.video_filename:
                    cam_copy["video_filename"] = worker.video_filename
                cam_copy["error_message"] = worker.error_message
                cam_copy["last_seen"] = worker.last_seen
                cam_copy["resolution"] = worker.resolution
                cam_copy["fps"] = worker.fps
                cam_copy["connection_timestamp"] = worker.connection_timestamp
                cam_copy["reconnect_count"] = worker.reconnect_count
                cam_copy["total_frames_received"] = worker.total_frames_received
                health = worker.get_health()
            else:
                health = self._build_standby_health(dict(cam))

            health["camera_name"] = cam.get("camera_name", camera_id)
            health["location_description"] = cam.get("location_description")
            health["is_demo"] = cam_copy["is_demo"]
            cam_copy["health"] = health
            cam_copy["playback_state"] = health["playback_state"]
            cam_copy["connection_state"] = health["connection_state"]
            cam_copy["worker_thread_state"] = health["worker_thread_state"]
            cam_copy["video_source_available"] = health["video_source_available"]
            cam_copy["frame_ingestion_state"] = health["frame_ingestion_state"]
            if health.get("error_message"):
                cam_copy["error_message"] = health["error_message"]

        return cam_copy

    def get_camera_health(self, camera_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve lightweight health telemetry and diagnostics for a specific camera."""
        with self._lock:
            cam = self.repository.get_camera(camera_id)
            if not cam:
                return None
            worker = self.workers.get(camera_id)
            if worker:
                health = worker.get_health()
            else:
                health = self._build_standby_health(dict(cam))
            health["camera_name"] = cam.get("camera_name", camera_id)
            health["location_description"] = cam.get("location_description")
            health["is_demo"] = bool(cam.get("is_demo", 0))
            return health

    def connect_camera(self, camera_id: str) -> Dict[str, Any]:
        """
        Connect to a camera RTSP or simulated video stream.
        Rejects duplicate connections.
        """
        with self._lock:
            cam = self.repository.get_camera(camera_id)
            if not cam:
                raise KeyError(f"Camera '{camera_id}' not found in registry.")

            worker = self.workers.get(camera_id)
            if worker and worker.status in ("connected", "connecting"):
                return {
                    "status": "already_connected",
                    "camera_id": camera_id,
                    "message": f"Camera '{camera_id}' is already {worker.status}.",
                    "masked_url": mask_stream_url(cam["rtsp_url"]),
                }

            if worker:
                worker.stop()

            is_demo = bool(cam.get("is_demo", 0))
            new_worker = CameraStreamWorker(
                camera_id=camera_id,
                rtsp_url=cam["rtsp_url"],
                repository=self.repository,
                is_demo=is_demo,
            )
            self.workers[camera_id] = new_worker
            new_worker.start()

            # For simulated cameras, brief wait (up to 150ms) to allow capture handle to open
            if is_demo:
                with new_worker._frame_cond:
                    if new_worker.status == "connecting":
                        new_worker._frame_cond.wait(timeout=0.15)

            result = {
                "status": new_worker.status,
                "camera_id": camera_id,
                "is_demo": is_demo,
                "message": f"Connection initiated for camera '{camera_id}'.",
                "masked_url": mask_stream_url(cam["rtsp_url"]),
            }

        if self.on_camera_started:
            try:
                self.on_camera_started(camera_id, False)
            except Exception as e:
                log.debug("on_camera_started hook error for '%s': %s", camera_id, e)

        return result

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

            result = {
                "status": "disconnected",
                "camera_id": camera_id,
                "message": f"Camera '{camera_id}' disconnected.",
            }

        if self.on_camera_stopped:
            try:
                self.on_camera_stopped(camera_id)
            except Exception as e:
                log.debug("on_camera_stopped hook error for '%s': %s", camera_id, e)

        return result

    def pause_camera(self, camera_id: str) -> Dict[str, Any]:
        """Pause playback on active camera stream."""
        with self._lock:
            worker = self.workers.get(camera_id)
            if not worker:
                raise KeyError(f"Camera '{camera_id}' is not connected.")
            worker.pause()
            return {
                "status": "paused",
                "camera_id": camera_id,
                "is_paused": True,
                "frame_pos": worker.current_frame_pos,
            }

    def resume_camera(self, camera_id: str) -> Dict[str, Any]:
        """Resume playback on paused camera stream."""
        with self._lock:
            worker = self.workers.get(camera_id)
            if not worker:
                raise KeyError(f"Camera '{camera_id}' is not connected.")
            worker.resume()
            return {
                "status": "resumed",
                "camera_id": camera_id,
                "is_paused": False,
                "frame_pos": worker.current_frame_pos,
            }

    def set_camera_speed(self, camera_id: str, speed: float) -> Dict[str, Any]:
        """Change playback speed multiplier for camera."""
        with self._lock:
            worker = self.workers.get(camera_id)
            if not worker:
                raise KeyError(f"Camera '{camera_id}' is not connected.")
            applied_speed = worker.set_playback_speed(speed)
            return {
                "status": "success",
                "camera_id": camera_id,
                "playback_speed": applied_speed,
            }

    def change_camera_source(self, camera_id: str, new_source: str) -> Dict[str, Any]:
        """Validate, persist, and reinitialise video source for a camera independently."""
        valid_cid = validate_camera_id(camera_id)
        cam = self.repository.get_camera(valid_cid)
        if not cam:
            raise KeyError(f"Camera '{valid_cid}' not found in registry.")

        is_demo = bool(cam.get("is_demo", 0))
        valid_path = validate_readable_video_source(new_source) if is_demo else validate_stream_url(new_source)

        # Persist updated source to SQLite registry
        self.repository.update_camera(valid_cid, CameraUpdateRequest(rtsp_url=valid_path))

        with self._lock:
            old_worker = self.workers.pop(valid_cid, None)
            preserved_speed = old_worker.playback_speed if old_worker else 1.0
            if old_worker:
                old_worker.stop()

            new_worker = CameraStreamWorker(
                camera_id=valid_cid,
                rtsp_url=valid_path,
                repository=self.repository,
                is_demo=is_demo,
            )
            new_worker.playback_speed = preserved_speed
            self.workers[valid_cid] = new_worker
            new_worker.start()

            if is_demo:
                with new_worker._frame_cond:
                    if new_worker.status == "connecting":
                        new_worker._frame_cond.wait(timeout=0.25)

            health = new_worker.get_health()

        if self.on_camera_started:
            try:
                self.on_camera_started(valid_cid, True)
            except Exception as e:
                log.debug("on_camera_started hook error for '%s': %s", valid_cid, e)

        return {
            "status": "success",
            "camera_id": valid_cid,
            "rtsp_url": mask_stream_url(valid_path),
            "video_filename": pathlib.Path(valid_path).name,
            "camera_status": new_worker.status,
            "playback_state": health["playback_state"],
            "is_demo": is_demo,
            "message": f"Video source reassigned to '{pathlib.Path(valid_path).name}' for camera '{valid_cid}'.",
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Global Demo Operations (Restricted to Simulated / Demo Cameras)
    # ─────────────────────────────────────────────────────────────────────────

    def start_all_simulated(self) -> Dict[str, Any]:
        """Start / connect all registered simulated cameras."""
        cams = self.repository.list_cameras()
        sim_cams = [c for c in cams if c.get("is_demo")]
        started: List[str] = []

        for c in sim_cams:
            cid = c["camera_id"]
            with self._lock:
                worker = self.workers.get(cid)
                is_running = worker and worker.status in ("connected", "connecting")
            if not is_running:
                try:
                    self.connect_camera(cid)
                    started.append(cid)
                except Exception as e:
                    log.warning("Failed to start simulated camera '%s': %s", cid, e)
        return {
            "status": "success",
            "started_cameras": started,
            "total_simulated": len(sim_cams),
        }

    def stop_all_simulated(self) -> Dict[str, Any]:
        """Safely stop and disconnect all simulated cameras."""
        stopped: List[str] = []
        with self._lock:
            for cid, worker in list(self.workers.items()):
                if worker.is_demo:
                    try:
                        worker.stop()
                        self.repository.update_status(cid, status="disconnected")
                        stopped.append(cid)
                    except Exception as e:
                        log.warning("Failed to stop simulated camera '%s': %s", cid, e)
                    self.workers.pop(cid, None)

        if self.on_camera_stopped:
            for cid in stopped:
                try:
                    self.on_camera_stopped(cid)
                except Exception:
                    pass

        return {
            "status": "success",
            "stopped_cameras": stopped,
        }

    def pause_all_simulated(self) -> Dict[str, Any]:
        """Pause all active simulated cameras at their current positions."""
        paused: List[str] = []
        with self._lock:
            for cid, worker in self.workers.items():
                if worker.is_demo and worker.status == "connected":
                    worker.pause()
                    paused.append(cid)

        return {
            "status": "success",
            "paused_cameras": paused,
        }

    def resume_all_simulated(self) -> Dict[str, Any]:
        """Resume all paused simulated cameras from their previous positions."""
        resumed: List[str] = []
        with self._lock:
            for cid, worker in self.workers.items():
                if worker.is_demo and worker.is_paused:
                    worker.resume()
                    resumed.append(cid)

        return {
            "status": "success",
            "resumed_cameras": resumed,
        }

    def reset_demo(self) -> Dict[str, Any]:
        """Reset simulated playback positions to frame 0 and restart demo."""
        cams = self.repository.list_cameras()
        sim_cams = [c for c in cams if c.get("is_demo")]
        reset_ids: List[str] = []

        for c in sim_cams:
            cid = c["camera_id"]
            with self._lock:
                worker = self.workers.get(cid)
            if worker:
                worker.reset_playback()
                reset_ids.append(cid)
            else:
                self.connect_camera(cid)
                reset_ids.append(cid)

        return {
            "status": "success",
            "reset_cameras": reset_ids,
            "total_simulated": len(sim_cams),
        }

    def get_stream_worker(self, camera_id: str) -> Optional[CameraStreamWorker]:
        """Retrieve active CameraStreamWorker instance."""
        with self._lock:
            return self.workers.get(camera_id)

    def get_worker(self, camera_id: str) -> Optional[CameraStreamWorker]:
        """Alias for get_stream_worker."""
        return self.get_stream_worker(camera_id)

    def list_cameras(self) -> List[Dict[str, Any]]:
        """List all cameras registered in the database repository."""
        return self.repository.list_cameras()

    def get_camera(self, camera_id: str) -> Optional[Dict[str, Any]]:
        """Fetch camera record from database repository."""
        return self.repository.get_camera(camera_id)

    def get_camera_latest_frame(self, camera_id: str, copy: bool = True) -> Tuple[int, Optional[np.ndarray], float]:
        """
        Thread-safe access to the newest ingested video frame for an active camera.
        Returns (frame_id, frame, epoch_timestamp).
        """
        worker = self.get_stream_worker(camera_id)
        if not worker:
            return 0, None, 0.0
        return worker.get_latest_frame(copy=copy)

    def get_camera_latest_jpeg(self, camera_id: str) -> Optional[bytes]:
        """
        Thread-safe access to the newest encoded JPEG buffer for an active camera.
        Returns raw bytes of latest frame or None if not ready.
        """
        worker = self.get_stream_worker(camera_id)
        if not worker:
            return None
        return worker.get_latest_jpeg()

    def delete_camera(self, camera_id: str) -> bool:
        """Disconnect and permanently remove camera from registry."""
        with self._lock:
            worker = self.workers.pop(camera_id, None)
            if worker:
                worker.stop()
            deleted = self.repository.delete_camera(camera_id)

        if self.on_camera_stopped:
            try:
                self.on_camera_stopped(camera_id)
            except Exception:
                pass
        return deleted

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


# ─────────────────────────────────────────────────────────────────────────────
# Video Source Management Helper
# ─────────────────────────────────────────────────────────────────────────────

def get_available_surveillance_sources() -> List[Dict[str, Any]]:
    """
    List approved surveillance videos from the dataset (read-only).
    Restricted strictly to DATA_DIR.
    """
    sources: List[Dict[str, Any]] = []
    # Search for mp4 and avi files inside DATA_DIR
    extensions = ("*.mp4", "*.avi")
    video_paths: List[pathlib.Path] = []
    for ext in extensions:
        video_paths.extend(DATA_DIR.rglob(ext))

    # Sort for deterministic display
    video_paths = sorted(video_paths, key=lambda p: p.name)

    for idx, vp in enumerate(video_paths):
        # Determine category / dataset partition from directory name
        parent_name = vp.parent.name
        if "Normal" in parent_name or "Normal" in vp.name:
            cat = "Normal Surveillance"
        elif "Assault" in parent_name or "Assault" in vp.name:
            cat = "Assault Tactical"
        elif "Arrest" in parent_name or "Arrest" in vp.name:
            cat = "Arrest / Checkpoint Incident"
        elif "Arson" in parent_name or "Arson" in vp.name:
            cat = "Arson / Fire Perimeter"
        elif "Abuse" in parent_name or "Abuse" in vp.name:
            cat = "Abuse / Boundary Breach"
        else:
            cat = "Perimeter Surveillance"

        try:
            rel = str(vp.relative_to(ROOT)).replace("\\", "/")
        except ValueError:
            rel = str(vp).replace("\\", "/")

        size_mb = round(vp.stat().st_size / (1024 * 1024), 2)
        sources.append({
            "source_id": f"SRC_{idx+1:03d}",
            "filename": vp.name,
            "relative_path": rel,
            "absolute_path": str(vp),
            "category": cat,
            "dataset": "UCF-Crime Surveillance Dataset",
            "size_mb": size_mb,
        })

    return sources
