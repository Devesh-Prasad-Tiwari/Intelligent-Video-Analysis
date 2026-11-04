"""
api/live_monitor.py
===================
Stage 9 – Live Real-Time Surveillance Monitor

Provides:
  - LiveMonitor: Continuous video ingestion (RTSP, Webcam, Real-time File simulation).
  - 30 s rolling LiveFrameBuffer.
  - Scores latest 8 s window every 4 s (or adapted stride).
  - Motion energy z-score tracking against a rolling 10-minute baseline (2-minute warm-up).
  - Alert logic: ConsecutiveAlertManager triggers when high-activity rule fires for
    2 consecutive windows, enforced by a 60 s cooldown.
  - On alert:
      * Saves clip (+-10 s around trigger) re-encoded with FFmpeg (H.264, yuv420p, faststart)
      * Saves thumbnail JPEG image
      * Inserts row in SQLite (data/reviews.db -> alerts table)
      * Dispatches WebSocket alert to connected UI clients
      * Sends Telegram notification (if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set, token never logged)
  - Real-time latency measurement with adaptive stride / frame reduction if latency > stride.
"""

from __future__ import annotations

import collections
import datetime
import json
import logging
import os
import pathlib
import sqlite3
import subprocess
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch

from api.analyzer import AnalysisEngine, get_ffmpeg_cmd
from api.stream_buffer import (
    AdaptiveStrideManager,
    ConsecutiveAlertManager,
    LiveFrameBuffer,
)

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "reviews.db"
ALERTS_DIR = ROOT / "outputs" / "alerts"
ALERTS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_MOTION_Z_THRESHOLD = 2.5


def send_telegram_alert(
    message: str,
    photo_path: Optional[pathlib.Path] = None,
) -> bool:
    """
    Send an alert notification via Telegram Bot API if configured in .env.
    Gracefully skips if tokens are unset. Token is never logged.
    """
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")

    if not token or not chat_id:
        log.info("Telegram notification skipped: TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID unset.")
        return False

    try:
        import requests

        if photo_path and photo_path.exists():
            url = f"https://api.telegram.org/bot{token}/sendPhoto"
            with open(photo_path, "rb") as f_img:
                resp = requests.post(
                    url,
                    data={"chat_id": chat_id, "caption": message, "parse_mode": "Markdown"},
                    files={"photo": f_img},
                    timeout=10,
                )
        else:
            url = f"https://api.telegram.org/bot{token}/sendMessage"
            resp = requests.post(
                url,
                json={"chat_id": chat_id, "text": message, "parse_mode": "Markdown"},
                timeout=10,
            )

        if resp.status_code == 200:
            log.info("Telegram alert sent successfully.")
            return True
        else:
            log.warning("Telegram alert response status: %d", resp.status_code)
            return False
    except Exception as e:
        log.warning("Telegram alert delivery exception occurred: %s", type(e).__name__)
        return False


class LiveMonitor:
    """
    Background worker thread running live ingestion, scoring, and alerting.
    """

    def __init__(self, analyzer: Optional[AnalysisEngine] = None):
        self.analyzer = analyzer or AnalysisEngine()
        self.frame_buffer = LiveFrameBuffer(buffer_seconds=30.0, max_fps=30.0)
        self.alert_manager = ConsecutiveAlertManager(consecutive_required=2, cooldown_seconds=60.0)
        self.stride_manager = AdaptiveStrideManager(target_stride_sec=4.0, default_frames=8)

        # Threading state
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        # Monitoring parameters
        self.is_running = False
        self.source = ""
        self.camera_id = "CAM_BORDER_01"
        self.motion_z_threshold = DEFAULT_MOTION_Z_THRESHOLD
        self.cooldown_sec = 60.0
        self.warmup_sec = 120.0
        self.baseline_window_sec = 600.0  # 10 minutes

        # Rolling motion history for this camera: list of (timestamp_sec, motion_energy)
        self.motion_history: List[Tuple[float, float]] = []
        self.start_time: float = 0.0

        # Latest telemetry
        self.latest_frame_bgr: Optional[np.ndarray] = None
        self.latest_score: float = 0.0  # Activity score (motion z-score)
        self.latest_motion_energy: float = 0.0
        self.latest_baseline_mean: float = 0.0
        self.latest_baseline_std: float = 0.0
        self.latest_group: int = 0
        self.latest_reason: str = "Calibrating baseline"
        self.latest_is_alert: bool = False
        self.in_warmup: bool = True
        self.last_latency_sec: float = 0.0
        self.stream_fps: float = 30.0
        self.total_frames_received: int = 0
        self.total_windows_scored: int = 0
        self.total_alerts: int = 0
        self.recent_alerts: List[Dict[str, Any]] = []

        # WebSocket broadcast callback
        self.ws_broadcast_callback: Optional[Callable[[Dict[str, Any]], None]] = None

    def set_ws_callback(self, callback: Callable[[Dict[str, Any]], None]) -> None:
        self.ws_broadcast_callback = callback

    def start(
        self,
        source: str,
        camera_id: str = "CAM_BORDER_01",
        motion_z_threshold: Optional[float] = None,
        cooldown_sec: float = 60.0,
    ) -> None:
        """Start the live monitor in a background thread."""
        with self._lock:
            if self.is_running:
                log.warning("Live monitor is already running. Stopping previous session...")
                self.stop()

            self.source = source
            self.camera_id = camera_id
            self.motion_z_threshold = motion_z_threshold if motion_z_threshold is not None else DEFAULT_MOTION_Z_THRESHOLD
            self.cooldown_sec = cooldown_sec

            self.alert_manager = ConsecutiveAlertManager(
                consecutive_required=2,
                cooldown_seconds=self.cooldown_sec,
            )
            self.stride_manager = AdaptiveStrideManager(target_stride_sec=4.0, default_frames=8)
            self.frame_buffer.clear()
            self.motion_history.clear()
            self.start_time = time.time()
            self.in_warmup = True

            self._stop_event.clear()
            self.is_running = True
            self._thread = threading.Thread(target=self._run_loop, daemon=True, name="LiveMonitorThread")
            self._thread.start()
            log.info("LiveMonitor started on camera '%s' with source '%s'.", self.camera_id, self.source)

    def stop(self) -> None:
        """Stop the background monitor thread."""
        with self._lock:
            if not self.is_running:
                return
            log.info("Stopping LiveMonitor on camera '%s'...", self.camera_id)
            self._stop_event.set()
            self.is_running = False

        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        log.info("LiveMonitor stopped.")

    def get_status(self) -> Dict[str, Any]:
        """Return current live monitor telemetry."""
        with self._lock:
            return {
                "is_running": self.is_running,
                "camera_id": self.camera_id,
                "source": self.source,
                "fps": round(self.stream_fps, 2),
                "buffer_seconds": round(self.frame_buffer.current_buffer_duration(), 1),
                "buffer_frames": len(self.frame_buffer),
                "latest_score": round(self.latest_score, 2),
                "latest_motion_energy": round(self.latest_motion_energy, 4),
                "latest_baseline_mean": round(self.latest_baseline_mean, 4),
                "latest_baseline_std": round(self.latest_baseline_std, 4),
                "latest_group": self.latest_group,
                "latest_is_alert": self.latest_is_alert,
                "latest_reason": self.latest_reason,
                "in_warmup": self.in_warmup,
                "last_latency_sec": round(self.last_latency_sec, 4),
                "current_stride_sec": self.stride_manager.current_stride_sec,
                "current_frames": self.stride_manager.current_frames,
                "consecutive_alert_count": self.alert_manager.consecutive_count,
                "is_in_cooldown": self.alert_manager.is_in_cooldown(time.time()),
                "cooldown_remaining_sec": round(self.alert_manager.remaining_cooldown(time.time()), 1),
                "total_alerts": self.total_alerts,
                "recent_alerts": self.recent_alerts[-5:],
                "motion_z_threshold": self.motion_z_threshold,
                "last_adaptation": self.stride_manager.last_adaptation_reason,
            }

    def _open_capture(self) -> Tuple[Optional[cv2.VideoCapture], bool]:
        """Open video stream or file."""
        src = self.source
        is_file = False

        if src.isdigit():
            cap = cv2.VideoCapture(int(src))
        else:
            p = pathlib.Path(src)
            if p.exists() and p.is_file():
                cap = cv2.VideoCapture(str(p))
                is_file = True
            else:
                cap = cv2.VideoCapture(src)

        if not cap.isOpened():
            log.error("Could not open video stream/source: %s", src)
            return None, False

        return cap, is_file

    def _run_loop(self) -> None:
        """Main capture & scoring loop."""
        cap, is_file = self._open_capture()
        if not cap:
            self.is_running = False
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if fps <= 0 or fps > 120:
            fps = 30.0
        self.stream_fps = fps

        frame_duration = 1.0 / fps
        last_score_time = time.time()

        try:
            while not self._stop_event.is_set():
                loop_t0 = time.time()
                ret, frame = cap.read()

                if not ret or frame is None:
                    if is_file:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    else:
                        log.warning("Stream read failed. Reconnecting in 1s...")
                        time.sleep(1.0)
                        cap.release()
                        cap, _ = self._open_capture()
                        if not cap:
                            break
                        continue

                curr_time = time.time()
                with self._lock:
                    self.latest_frame_bgr = frame.copy()
                    self.total_frames_received += 1
                    self.frame_buffer.append(curr_time, frame)

                current_stride = self.stride_manager.current_stride_sec
                if (curr_time - last_score_time) >= current_stride:
                    buf_dur = self.frame_buffer.current_buffer_duration()
                    if buf_dur >= 4.0:
                        self._score_latest_window(curr_time)
                        last_score_time = curr_time

                if is_file:
                    elapsed = time.time() - loop_t0
                    sleep_time = max(0.0, frame_duration - elapsed)
                    if sleep_time > 0:
                        time.sleep(sleep_time)
                else:
                    time.sleep(0.001)

        except Exception as e:
            log.exception("Live monitor loop exception: %s", e)
        finally:
            if cap:
                cap.release()
            self.is_running = False
            log.info("Live monitor loop terminated.")

    def _score_latest_window(self, trigger_time: float) -> None:
        """Extract 8s window from buffer, compute motion energy vs rolling baseline, and classify with models/v1e."""
        t0 = time.time()
        window_frames_with_t = self.frame_buffer.get_window(duration_sec=8.0)
        if len(window_frames_with_t) < 8:
            return

        frames = [item[1] for item in window_frames_with_t]

        # 1. Motion energy computation (mean absolute frame difference at 5 fps, 160x90)
        step_motion = max(1, len(frames) // 40)
        motion_indices = list(range(0, len(frames), step_motion))
        motion_grays = [
            cv2.resize(cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32)
            for i in motion_indices
        ]

        if len(motion_grays) >= 2:
            diffs = [np.mean(np.abs(motion_grays[i + 1] - motion_grays[i])) for i in range(len(motion_grays) - 1)]
            window_motion = float(np.mean(diffs))
        else:
            window_motion = 0.0

        # Update rolling baseline for this camera (last 10 minutes / 600s)
        self.motion_history.append((trigger_time, window_motion))
        self.motion_history = [(t, m) for t, m in self.motion_history if t >= trigger_time - self.baseline_window_sec]

        # Check warm-up (2 minutes / 120s with no alerts)
        elapsed_since_start = trigger_time - self.start_time
        in_warmup = elapsed_since_start < self.warmup_sec

        baseline_vals = [m for _, m in self.motion_history]
        mu = float(np.mean(baseline_vals)) if baseline_vals else 0.0
        sigma = float(np.std(baseline_vals)) if baseline_vals else 0.0

        if in_warmup:
            rule_fired = False
            z_score = 0.0
            reason = f"Warm-up period ({int(elapsed_since_start)}/120s) - calibrating baseline"
        else:
            z_score = float((window_motion - mu) / (sigma + 1e-6)) if sigma > 1e-4 else 0.0
            rule_fired = bool(z_score >= self.motion_z_threshold)
            if rule_fired:
                reason = f"Activity z-score {z_score:.2f} >= {self.motion_z_threshold:.1f} (motion: {window_motion:.2f}, baseline μ: {mu:.2f}, σ: {sigma:.2f})"
            else:
                reason = f"Normal activity (z: {z_score:.2f} < {self.motion_z_threshold:.1f})"

        # 2. Consecutive alert evaluation (2 consecutive windows + 60s cooldown)
        should_alert, alert_msg = self.alert_manager.record_window(trigger_time, rule_fired)

        # 3. CLIP ViT-B/32 embedding & models/v1e cluster assignment (embeddings only)
        n_clip_frames = self.stride_manager.current_frames
        clip_indices = np.linspace(0, len(frames) - 1, n_clip_frames, dtype=int)
        clip_pil_list = []
        for idx in clip_indices:
            rgb = cv2.cvtColor(frames[idx], cv2.COLOR_BGR2RGB)
            clip_pil_list.append(Image.fromarray(rgb))

        tensors = torch.stack([self.analyzer.clip_preprocess(im) for im in clip_pil_list]).to(self.analyzer.device)
        with torch.no_grad():
            emb = self.analyzer.clip_model.encode_image(tensors)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            emb_mean = emb.mean(dim=0, keepdim=True)
            emb_mean = emb_mean / emb_mean.norm(dim=-1, keepdim=True)
            emb_512 = emb_mean.cpu().numpy()  # (1, 512)

            sims = (emb @ emb_mean.T).squeeze(-1).cpu().numpy()
            best_clip_idx = clip_indices[int(np.argmax(sims))]
            key_frame_bgr = frames[best_clip_idx]

        # Model v1e prediction
        scaled_emb = self.analyzer.scaler.transform(emb_512)
        grp = int(self.analyzer.kmeans.predict(scaled_emb)[0])

        # 4. Measure latency & check adaptive stride
        latency = time.time() - t0
        self.last_latency_sec = latency
        self.total_windows_scored += 1
        new_stride, new_frames, adapt_msg = self.stride_manager.record_latency(latency)
        if adapt_msg:
            log.warning("LIVE MONITOR ADAPTATION: %s", adapt_msg)

        with self._lock:
            self.latest_score = z_score
            self.latest_motion_energy = window_motion
            self.latest_baseline_mean = mu
            self.latest_baseline_std = sigma
            self.latest_group = grp
            self.latest_is_alert = rule_fired
            self.in_warmup = in_warmup
            self.latest_reason = f"{reason} | {alert_msg}"

        # 5. Execute Alert Actions if 2 consecutive windows confirmed
        if should_alert:
            self._handle_alert_event(trigger_time, grp, z_score, reason, key_frame_bgr)

    def _handle_alert_event(
        self,
        trigger_time: float,
        group_id: int,
        score: float,
        reason: str,
        thumbnail_bgr: np.ndarray,
    ) -> None:
        """Save clip (+-10s) encoded as H.264/yuv420p/+faststart, save thumbnail, write SQLite, dispatch WebSocket, notify Telegram."""
        now_dt = datetime.datetime.now()
        dt_str = now_dt.strftime("%Y-%m-%d_%H-%M-%S")
        safe_cam = self.camera_id.replace(" ", "_")

        clip_filename = f"{dt_str}_{safe_cam}_alert.mp4"
        thumb_filename = f"{dt_str}_{safe_cam}_alert.jpg"

        clip_path = ALERTS_DIR / clip_filename
        thumb_path = ALERTS_DIR / thumb_filename
        temp_clip_path = ALERTS_DIR / f"temp_{clip_filename}"

        # Save thumbnail
        cv2.imwrite(str(thumb_path), thumbnail_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        # Extract +- 10s frames from buffer (up to 20s total)
        clip_frames_with_t = self.frame_buffer.get_clip_frames(
            center_time_sec=trigger_time,
            before_sec=10.0,
            after_sec=10.0,
        )

        # Write intermediate frames using OpenCV
        if clip_frames_with_t:
            h, w = clip_frames_with_t[0][1].shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out_writer = cv2.VideoWriter(str(temp_clip_path), fourcc, self.stream_fps, (w, h))
            for _, f_mat in clip_frames_with_t:
                out_writer.write(f_mat)
            out_writer.release()
        else:
            h, w = thumbnail_bgr.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out_writer = cv2.VideoWriter(str(temp_clip_path), fourcc, self.stream_fps, (w, h))
            out_writer.write(thumbnail_bgr)
            out_writer.release()

        # Re-encode with FFmpeg to ensure H.264, yuv420p, and +faststart for native browser playback
        ffmpeg_exe = get_ffmpeg_cmd()
        cmd = [
            ffmpeg_exe, "-y",
            "-i", str(temp_clip_path),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "ultrafast",
            "-crf", "23",
            "-an",
            "-movflags", "+faststart",
            str(clip_path),
        ]
        try:
            subprocess.run(cmd, capture_output=True, check=True)
            temp_clip_path.unlink(missing_ok=True)
        except Exception as e:
            log.warning("FFmpeg re-encoding failed, retaining OpenCV output: %s", e)
            if temp_clip_path.exists():
                temp_clip_path.replace(clip_path)

        # Insert row into SQLite
        rel_clip_path = f"outputs/alerts/{clip_filename}"
        rel_thumb_path = f"outputs/alerts/{thumb_filename}"

        alert_id = None
        with sqlite3.connect(DB_PATH) as conn:
            cur = conn.cursor()
            cur.execute("""
                INSERT INTO alerts (timestamp, camera_id, group_id, score, clip_path, thumbnail_path, acknowledged, reason)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?)
            """, (dt_str, self.camera_id, group_id, score, rel_clip_path, rel_thumb_path, reason))
            alert_id = cur.lastrowid
            conn.commit()

        self.total_alerts += 1
        alert_record = {
            "id": alert_id,
            "timestamp": dt_str,
            "camera_id": self.camera_id,
            "group_id": group_id,
            "score": round(score, 2),
            "clip_path": rel_clip_path,
            "thumbnail_path": rel_thumb_path,
            "reason": reason,
            "acknowledged": False,
        }

        with self._lock:
            self.recent_alerts.append(alert_record)

        log.info("ALERT TRIGGERED on %s at %s! Group: %d, Activity Score (z): %.2f", self.camera_id, dt_str, group_id, score)

        # Dispatch WebSocket message to connected UI clients
        if self.ws_broadcast_callback:
            try:
                self.ws_broadcast_callback({
                    "event": "alert",
                    "data": alert_record,
                })
            except Exception as e:
                log.warning("WebSocket broadcast error: %s", e)

        # Send Telegram notification (token is never logged)
        tg_msg = (
            f"🚨 *BORDER SURVEILLANCE ACTIVITY ALERT*\n\n"
            f"• *Camera:* `{self.camera_id}`\n"
            f"• *Time:* `{dt_str}`\n"
            f"• *Discovered Group:* Group {group_id:02d}\n"
            f"• *Activity Score (Motion z-score):* `{score:.2f}` (Threshold: {self.motion_z_threshold:.2f})\n"
            f"• *Alert Reason:* {reason}\n"
            f"• *Condition:* Confirmed over 2 consecutive 8s windows (60s cooldown active).\n\n"
            f"_Notice: Activity alerts mean unusually high motion compared with this camera's recent baseline. "
            f"They are not validated detections of incidents._"
        )
        send_telegram_alert(tg_msg, photo_path=thumb_path)
