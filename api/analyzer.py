"""
api/analyzer.py
===============
Stage 8 – Video Upload Analysis Engine (Backend Pipeline)

Pipeline:
  1. Segments video into 8 s windows with 50% overlap (4 s stride).
  2. Extracts visual features:
       - 8 frames per window for CLIP ViT-B/32 (512-d normalized embedding).
       - Motion energy (mean absolute frame difference at 5 fps, 160x90 resolution).
  3. Predicts cluster assignment using models/v1e (embeddings-only KMeans k=10).
  4. Computes within-video motion energy percentiles ("Activity score").
  5. Outputs:
       - Timeline of all windows with group assignment, motion energy, and activity score.
       - Merged clips per group cut using FFmpeg (H.264, yuv420p, faststart).
       - One key image per group (frame nearest window's mean embedding).
       - Ranked 'most active windows' list (within-video percentile of motion energy).
       - Saves all artifacts under outputs/<upload_id>/.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import shutil
import subprocess
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import open_clip
import pandas as pd
from PIL import Image
from scipy.stats import rankdata
import torch

from api.stream_buffer import WindowOverlapManager

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models" / "v1e"
OUTPUTS_DIR = ROOT / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def get_ffmpeg_cmd() -> str:
    """Find system ffmpeg or imageio-ffmpeg bundled binary."""
    cmd = shutil.which("ffmpeg")
    if cmd:
        return cmd
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


class AnalysisEngine:
    """
    Video analyzer loaded with frozen models/v1e/ bundle (embeddings-only ViT-B/32).
    """

    def __init__(self, device_str: Optional[str] = None):
        self.bundle_path = MODELS_DIR / "model_bundle.joblib"
        if not self.bundle_path.exists():
            raise FileNotFoundError(f"Model bundle not found: {self.bundle_path}")

        log.info("Loading frozen v1e model bundle from %s...", self.bundle_path)
        self.bundle = joblib.load(self.bundle_path)
        self.kmeans = self.bundle["model"]
        self.centroids = self.bundle["centroids"]
        self.scaler = self.bundle["artifacts"]["scaler"]

        # PyTorch CLIP setup
        self.device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
        log.info("Loading CLIP ViT-B/32 on %s...", self.device)
        self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai", device=self.device
        )
        self.clip_model.eval()

    def analyze_video(
        self,
        video_path: pathlib.Path,
        upload_id: Optional[str] = None,
        progress_cb: Optional[Callable[[int, str], None]] = None,
    ) -> Dict[str, Any]:
        """
        Run complete end-to-end analysis on an input video.
        """
        t0 = time.time()
        video_path = pathlib.Path(video_path).resolve()
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        if upload_id is None:
            upload_id = f"upload_{int(time.time())}_{uuid.uuid4().hex[:6]}"

        dest_dir = OUTPUTS_DIR / upload_id
        clips_dir = dest_dir / "clips"
        key_frames_dir = dest_dir / "key_frames"
        dest_dir.mkdir(parents=True, exist_ok=True)
        clips_dir.mkdir(parents=True, exist_ok=True)
        key_frames_dir.mkdir(parents=True, exist_ok=True)

        try:
            if progress_cb:
                progress_cb(5, "Reading video metadata and window boundaries...")

            # 1. Video metadata & windowing
            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video file: {video_path}")

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            duration_sec = total_frames / fps if fps > 0 else 0.0
            cap.release()

            overlap_mgr = WindowOverlapManager(window_sec=8.0, overlap_ratio=0.5)
            raw_windows = overlap_mgr.generate_windows(total_frames=total_frames, fps=fps)
            n_win = len(raw_windows)

            if n_win == 0:
                return {
                    "upload_id": upload_id,
                    "video_path": str(video_path),
                    "error": "Video duration too short to form an 8s window",
                }

            # 2. Extract features per window
            win_embeddings = []
            win_key_frames = []      # (frame_idx, PIL Image)
            win_motions = []

            flow_step = max(1, int(round(fps / 5.0)))  # ~5 fps

            for w_idx, (s_f, e_f, s_sec, e_sec) in enumerate(raw_windows):
                if progress_cb:
                    pct = 10 + int(55.0 * (w_idx + 1) / n_win)
                    progress_cb(pct, f"Extracting features for window {w_idx + 1}/{n_win} ({s_sec:.1f}s–{e_sec:.1f}s)...")

                w_cap = cv2.VideoCapture(str(video_path))
                clip_indices = np.linspace(s_f, e_f - 1, 8, dtype=int).tolist()

                # Read CLIP frames
                clip_frames_pil = []
                for c_idx in clip_indices:
                    w_cap.set(cv2.CAP_PROP_POS_FRAMES, c_idx)
                    ret, frame = w_cap.read()
                    if ret and frame is not None:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        clip_frames_pil.append((c_idx, Image.fromarray(rgb)))
                    else:
                        clip_frames_pil.append((c_idx, Image.new("RGB", (224, 224))))

                # Sample frames for motion energy (5 fps, 160x90 grayscale)
                motion_indices = list(range(s_f, e_f, flow_step))
                motion_grays = []
                for m_idx in motion_indices:
                    w_cap.set(cv2.CAP_PROP_POS_FRAMES, m_idx)
                    ret, frame = w_cap.read()
                    if ret and frame is not None:
                        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        motion_grays.append(cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA).astype(np.float32))
                w_cap.release()

                # Compute motion energy (mean absolute frame difference)
                if len(motion_grays) >= 2:
                    diffs = [np.mean(np.abs(motion_grays[i + 1] - motion_grays[i])) for i in range(len(motion_grays) - 1)]
                    m_energy = float(np.mean(diffs))
                else:
                    m_energy = 0.0
                win_motions.append(m_energy)

                # CLIP embedding
                tensors = torch.stack([self.clip_preprocess(img) for _, img in clip_frames_pil]).to(self.device)
                with torch.no_grad():
                    f_embs = self.clip_model.encode_image(tensors)
                    f_embs = f_embs / f_embs.norm(dim=-1, keepdim=True)
                    mean_emb = f_embs.mean(dim=0, keepdim=True)
                    mean_emb = mean_emb / mean_emb.norm(dim=-1, keepdim=True)
                    mean_emb_np = mean_emb.cpu().numpy()[0]  # (512,)

                    # Frame nearest window's mean embedding
                    cos_sims = (f_embs @ mean_emb.T).squeeze(-1).cpu().numpy()
                    best_idx = int(np.argmax(cos_sims))
                    win_key_frames.append(clip_frames_pil[best_idx])

                win_embeddings.append(mean_emb_np)

            # 3. Standardization & Clustering with models/v1e (512-d embeddings only)
            if progress_cb:
                progress_cb(70, "Predicting cluster assignments with models/v1e...")

            X_emb = np.stack(win_embeddings)
            X_emb_scaled = self.scaler.transform(X_emb)
            group_preds = self.kmeans.predict(X_emb_scaled)

            # Distance to assigned centroid in embedding space
            distances = []
            for i, grp in enumerate(group_preds):
                centroid = self.centroids[grp]
                d = float(np.linalg.norm(X_emb_scaled[i] - centroid))
                distances.append(d)

            # 4. Compute within-video percentile of motion energy ("Activity score")
            ranks = rankdata(win_motions, method="average")
            percentiles = (ranks / len(win_motions)) * 100.0

            timeline = []
            group_windows: Dict[int, List[int]] = {}

            for w_idx in range(n_win):
                s_f, e_f, s_sec, e_sec = raw_windows[w_idx]
                grp = int(group_preds[w_idx])
                m_val = float(win_motions[w_idx])
                pct_val = float(percentiles[w_idx])
                dist_val = float(distances[w_idx])

                reason = f"Motion energy {m_val:.2f} ({pct_val:.1f}th percentile in video)"

                rec = {
                    "window_idx": w_idx,
                    "start_frame": s_f,
                    "end_frame": e_f,
                    "start_sec": s_sec,
                    "end_sec": e_sec,
                    "group_id": grp,
                    "motion_energy": round(m_val, 4),
                    "activity_score": round(pct_val, 1),
                    "distance_to_centroid": round(dist_val, 4),
                    "reason": reason,
                }
                timeline.append(rec)
                group_windows.setdefault(grp, []).append(w_idx)

            # 5. Merged Clips per Group & Key Image per Group
            if progress_cb:
                progress_cb(80, "Cutting merged continuous group clips via FFmpeg...")

            ffmpeg_exe = get_ffmpeg_cmd()
            group_clips = {}
            group_key_images = {}

            for grp, w_indices in group_windows.items():
                grp_intervals = [(raw_windows[idx][2], raw_windows[idx][3]) for idx in w_indices]
                merged_intervals = WindowOverlapManager.merge_overlapping_intervals(grp_intervals)

                # Choose representative key frame: window in this group closest to centroid
                best_w_in_grp = min(w_indices, key=lambda idx: distances[idx])
                key_f_idx, key_img_pil = win_key_frames[best_w_in_grp]

                key_img_path = key_frames_dir / f"group_{grp:02d}_key.jpg"
                key_img_pil.save(key_img_path, format="JPEG", quality=90)
                group_key_images[grp] = {
                    "file_path": f"outputs/{upload_id}/key_frames/group_{grp:02d}_key.jpg",
                    "frame_idx": key_f_idx,
                    "timestamp_sec": round(key_f_idx / fps, 2),
                }

                # Cut merged clip using ffmpeg
                longest_interval = max(merged_intervals, key=lambda iv: iv[1] - iv[0])
                clip_start, clip_end = longest_interval
                clip_filename = f"group_{grp:02d}.mp4"
                clip_path = clips_dir / clip_filename

                cmd = [
                    ffmpeg_exe, "-y",
                    "-ss", f"{clip_start:.3f}",
                    "-to", f"{clip_end:.3f}",
                    "-i", str(video_path),
                    "-c:v", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-preset", "fast",
                    "-crf", "23",
                    "-an",
                    "-movflags", "+faststart",
                    str(clip_path),
                ]
                try:
                    subprocess.run(cmd, capture_output=True, check=True)
                    group_clips[grp] = {
                        "clip_path": f"outputs/{upload_id}/clips/{clip_filename}",
                        "start_sec": clip_start,
                        "end_sec": clip_end,
                        "duration_sec": round(clip_end - clip_start, 2),
                        "total_merged_intervals": len(merged_intervals),
                    }
                except Exception as e:
                    log.warning("FFmpeg clip cutting failed for group %d: %s", grp, e)
                    group_clips[grp] = {
                        "error": str(e),
                        "start_sec": clip_start,
                        "end_sec": clip_end,
                    }

            # 6. Ranked "Most Active Windows" list (by activity_score / motion energy descending)
            ranked_active = sorted(
                timeline,
                key=lambda r: (r["activity_score"], r["motion_energy"]),
                reverse=True,
            )

            analysis_time = time.time() - t0
            time_per_min = (analysis_time / (duration_sec / 60.0)) if duration_sec > 0 else 0.0

            summary = {
                "upload_id": upload_id,
                "video_name": video_path.name,
                "video_path": str(video_path),
                "video_stream_url": f"/api/analyze/{upload_id}/video",
                "duration_sec": round(duration_sec, 2),
                "total_frames": total_frames,
                "fps": round(fps, 2),
                "total_windows": n_win,
                "peak_motion_energy": round(float(np.max(win_motions)), 4) if win_motions else 0.0,
                "mean_motion_energy": round(float(np.mean(win_motions)), 4) if win_motions else 0.0,
                "analysis_time_sec": round(analysis_time, 2),
                "time_per_minute_video_sec": round(time_per_min, 2),
                "timeline": timeline,
                "ranked_active_windows": ranked_active[:10],
                "group_clips": group_clips,
                "group_key_images": group_key_images,
            }

            # Save to disk
            with open(dest_dir / "timeline.json", "w", encoding="utf-8") as f:
                json.dump(timeline, f, indent=2)

            with open(dest_dir / "analysis_summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)

            with open(dest_dir / "most_active.json", "w", encoding="utf-8") as f:
                json.dump(ranked_active, f, indent=2)

            if progress_cb:
                progress_cb(100, "Analysis complete.")

            log.info(
                "Analysis complete for %s (upload_id: %s) in %.2fs (%.2fs/min video).",
                video_path.name, upload_id, analysis_time, time_per_min,
            )
            return summary

        except Exception as err:
            log.error("Analysis failed for %s (upload_id: %s): %s. Cleaning up partial output...", video_path.name, upload_id, err)
            shutil.rmtree(dest_dir, ignore_errors=True)
            raise
