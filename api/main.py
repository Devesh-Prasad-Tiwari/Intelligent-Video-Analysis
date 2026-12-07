"""
api/main.py
===========
Stage 6 – FastAPI Backend for Border Surveillance Scene Structure Discovery

Endpoints:
  - GET  /groups                     : List all discovered activity groups (reviewer view; purity-free)
  - GET  /groups/{id}/representative : Metadata & playback bounds for representative clip
  - GET  /groups/{id}/members        : Member segments belonging to group
  - GET  /metrics                    : Comprehensive model evaluation metrics, benchmark comparison, & limitations
  - POST /groups/{id}/split          : Sub-cluster broad group into 2-4 subgroups with Agglomerative clustering
  - POST /reviews                    : Record reviewer action (relevant, irrelevant, flag_followup, rename) in SQLite
  - GET  /reviews                    : Fetch review history
  - GET  /videos/{video_id}/stream   : Stream video file for playback

Usage:
------
    uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
"""

from __future__ import annotations

import datetime
import json
import logging
import math
import pathlib
import re
import shutil
import sqlite3
import threading
import time
from typing import Any, Optional
import urllib.parse
import uuid

import cv2

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, File, UploadFile, WebSocket, WebSocketDisconnect, APIRouter, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering

from api.analyzer import AnalysisEngine, OUTPUTS_DIR
from api.live_monitor import LiveMonitor, ALERTS_DIR
from api.camera_manager import (
    camera_stream_manager,
    CameraRegisterRequest,
    CameraUpdateRequest,
    CameraSpeedRequest,
    CameraChangeSourceRequest,
    mask_stream_url,
    validate_camera_id,
    validate_demo_video_path,
    validate_readable_video_source,
    get_available_surveillance_sources,
)
from api.motion_detector import MotionAnalyticsManager, MotionDetector

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

import sys
ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
DB_PATH = DATA_DIR / "reviews.db"

app = FastAPI(
    title="Surveillance Scene Structure Discovery API",
    description="SIH26187 Stage 6 & 11 – FastAPI Backend & Web App for Unsupervised CCTV Grouping",
    version="1.0.0",
)

motion_analytics_manager = MotionAnalyticsManager(camera_stream_manager)


def _on_camera_stream_started(camera_id: str, source_changed: bool = False) -> None:
    """Automatically attach/reset real-time motion & anomaly analytics when a stream starts or switches."""
    motion_analytics_manager.ensure_camera_analytics(camera_id, reset_state=source_changed)


def _on_camera_stream_stopped(camera_id: str) -> None:
    """Stop camera analytics worker when camera stream disconnects or is deleted."""
    motion_analytics_manager.stop_camera_analytics(camera_id)


camera_stream_manager.on_camera_started = _on_camera_stream_started
camera_stream_manager.on_camera_stopped = _on_camera_stream_stopped

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

api_router = APIRouter()


# ─────────────────────────────────────────────────────────────────────────────
# SQLite Database Setup
# ─────────────────────────────────────────────────────────────────────────────

def init_db() -> None:
    """Initialize SQLite database for reviewer actions with WAL mode and concurrency tuning."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH, timeout=5.0) as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                group_id INTEGER NOT NULL,
                action TEXT NOT NULL,
                custom_name TEXT,
                notes TEXT,
                timestamp TEXT NOT NULL
            )
        """)
        # Automatic migration: migrate legacy 'flag_unusual' to 'flag_followup'
        conn.execute("UPDATE reviews SET action = 'flag_followup' WHERE action = 'flag_unusual'")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS subgroups (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                parent_group_id INTEGER NOT NULL,
                subgroup_index INTEGER NOT NULL,
                size INTEGER NOT NULL,
                representative_segment_id TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                group_id INTEGER NOT NULL,
                score REAL NOT NULL,
                clip_path TEXT NOT NULL,
                thumbnail_path TEXT NOT NULL,
                acknowledged INTEGER NOT NULL DEFAULT 0,
                acknowledged_at TEXT,
                reason TEXT
            )
        """)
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


# ─────────────────────────────────────────────────────────────────────────────
# Data Loading, WebSockets & In-Memory State
# ─────────────────────────────────────────────────────────────────────────────

class ConnectionManager:
    """Manages active WebSocket connections for live alert broadcasting."""
    def __init__(self):
        self.active_connections: list[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        if websocket in self.active_connections:
            self.active_connections.remove(websocket)

    async def broadcast(self, message: dict):
        for connection in list(self.active_connections):
            try:
                await connection.send_json(message)
            except Exception:
                pass


ws_manager = ConnectionManager()


class AppState:
    manifest_df: pd.DataFrame
    segments_df: pd.DataFrame
    cluster_profiles: pd.DataFrame
    umap_df: pd.DataFrame
    model_bundle: dict[str, Any]
    test_feature_matrix: np.ndarray
    test_segment_ids: np.ndarray
    test_predictions: np.ndarray
    test_distances: np.ndarray
    motion_energy_df: Optional[pd.DataFrame] = None
    pattern_summaries: Dict[int, Dict[str, Any]] = {}
    analyzer: Optional[AnalysisEngine] = None
    live_monitor: Optional[LiveMonitor] = None

state = AppState()
main_event_loop: Optional[Any] = None

def get_analyzer() -> AnalysisEngine:
    if state.analyzer is None:
        state.analyzer = AnalysisEngine()
    return state.analyzer

def get_live_monitor() -> LiveMonitor:
    if state.live_monitor is None:
        state.live_monitor = LiveMonitor(analyzer=get_analyzer())
        import asyncio
        def _sync_ws_broadcast(msg: dict):
            global main_event_loop
            if main_event_loop and main_event_loop.is_running():
                try:
                    asyncio.run_coroutine_threadsafe(ws_manager.broadcast(msg), main_event_loop)
                except Exception as e:
                    log.warning("Async WS broadcast error: %s", e)
        state.live_monitor.set_ws_callback(_sync_ws_broadcast)
    return state.live_monitor


class AnalysisJobState:
    is_running: bool = False
    upload_id: Optional[str] = None
    video_name: Optional[str] = None
    status: str = "idle"  # "idle" | "running" | "completed" | "failed"
    progress: int = 0
    stage: str = "Idle"
    error: Optional[str] = None
    result: Optional[dict[str, Any]] = None
    started_at: Optional[str] = None
    finished_at: Optional[str] = None

analysis_job = AnalysisJobState()

def _run_analysis_worker(video_path: pathlib.Path, upload_id: str):
    global analysis_job
    try:
        def on_progress(pct: int, msg: str):
            analysis_job.progress = pct
            analysis_job.stage = msg

        analyzer = get_analyzer()
        summary = analyzer.analyze_video(video_path=video_path, upload_id=upload_id, progress_cb=on_progress)
        analysis_job.result = summary
        analysis_job.status = "completed"
        analysis_job.stage = "Analysis complete."
        analysis_job.progress = 100
        analysis_job.finished_at = datetime.datetime.now().isoformat()
    except Exception as ex:
        log.error("Background analysis job failed: %s", ex)
        analysis_job.status = "failed"
        analysis_job.error = str(ex)
        analysis_job.stage = f"Failed: {ex}"
        analysis_job.finished_at = datetime.datetime.now().isoformat()
    finally:
        analysis_job.is_running = False


@app.on_event("startup")
def startup_event() -> None:
    global main_event_loop
    import asyncio
    try:
        main_event_loop = asyncio.get_running_loop()
    except RuntimeError:
        try:
            main_event_loop = asyncio.get_event_loop()
        except RuntimeError:
            main_event_loop = None

    init_db()

    # Load data files
    manifest_path = DATA_DIR / "manifest.csv"
    segments_path = DATA_DIR / "segments.csv"
    profiles_path = DATA_DIR / "cluster_profiles.csv"
    umap_path = DATA_DIR / "umap_2d.csv"
    model_path = MODELS_DIR / "v1e" / "model_bundle.joblib"
    if not model_path.exists():
        model_path = MODELS_DIR / "chosen_model.joblib"

    if not manifest_path.exists() or not segments_path.exists() or not model_path.exists():
        log.error("Required data files missing during startup!")
        return

    state.manifest_df = pd.read_csv(manifest_path).set_index("video_id")
    state.segments_df = pd.read_csv(segments_path).set_index("segment_id")
    state.cluster_profiles = pd.read_csv(profiles_path) if profiles_path.exists() else pd.DataFrame()
    state.umap_df = pd.read_csv(umap_path) if umap_path.exists() else pd.DataFrame()
    state.model_bundle = joblib.load(model_path)

    # Load features for sub-clustering
    try:
        from clustering.cluster import assign_to_centroids, load_feature_matrix, preprocess_features
        ids, X = load_feature_matrix(state.model_bundle["feature_set"])
        seg_split = [state.segments_df.loc[sid, "split"] for sid in ids]
        train_mask = np.array([s == "train" for s in seg_split])
        test_mask = ~train_mask

        _, X_te, _ = preprocess_features(X, train_mask, state.model_bundle["feature_set"], use_pca=state.model_bundle["use_pca"])
        cents = state.model_bundle["centroids"]
        act_ids = state.model_bundle["active_cluster_ids"]
        te_preds, dists = assign_to_centroids(X_te, cents, act_ids)

        state.test_feature_matrix = X_te
        state.test_segment_ids = ids[test_mask]
        state.test_predictions = te_preds
        state.test_distances = dists
        log.info("Startup complete: loaded %d test segments across %d clusters.", len(state.test_segment_ids), len(act_ids))
    except Exception as e:
        log.warning("Could not pre-load feature matrices: %s", e)

    # Load motion energy and compute data-driven cluster pattern summaries
    try:
        from clustering.interpretability import compute_cluster_pattern_summaries
        motion_path = DATA_DIR / "features" / "motion_energy.csv"
        if motion_path.exists():
            state.motion_energy_df = pd.read_csv(motion_path).set_index("segment_id")
        else:
            state.motion_energy_df = None

        if hasattr(state, "test_predictions") and hasattr(state, "test_segment_ids"):
            state.pattern_summaries = compute_cluster_pattern_summaries(
                state.test_segment_ids,
                state.test_predictions,
                state.test_distances,
                state.motion_energy_df,
                state.segments_df,
                state.cluster_profiles,
            )
            log.info("Computed data-driven pattern summaries for %d activity groups.", len(state.pattern_summaries))
        else:
            state.pattern_summaries = {}
    except Exception as e:
        log.warning("Could not compute cluster pattern summaries: %s", e)
        state.pattern_summaries = {}

# Trigger initialization immediately on import
startup_event()


@app.on_event("shutdown")
def shutdown_event() -> None:
    """Graceful shutdown: release all active camera streams and analytics workers."""
    motion_analytics_manager.stop_analytics()
    camera_stream_manager.shutdown()


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic Schemas
# ─────────────────────────────────────────────────────────────────────────────

class ReviewActionRequest(BaseModel):
    group_id: int
    action: str = Field(..., description="'relevant', 'irrelevant', 'flag_followup', or 'rename'")
    custom_name: Optional[str] = None
    notes: Optional[str] = None


class SplitGroupRequest(BaseModel):
    n_subgroups: int = Field(2, ge=2, le=4, description="Number of subgroups (2 to 4)")


# ─────────────────────────────────────────────────────────────────────────────
# API Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@api_router.get("/status")
def status_info():
    return {
        "status": "online",
        "project": "SIH26187 - Border Surveillance Scene Structure Discovery",
        "version": "1.0.0",
        "docs_url": "/docs",
    }


@api_router.get("/health")
def health():
    return {
        "status": "healthy",
        "model": state.model_bundle.get("config_id", "A_kmeans_k10") if hasattr(state, "model_bundle") else "unloaded",
    }


@api_router.get("/groups")
def get_groups():
    """
    List all discovered activity groups (reviewer view).
    IMPORTANT: Purity-free display — ground-truth labels are excluded from this endpoint.
    """
    if state.cluster_profiles.empty:
        raise HTTPException(status_code=404, detail="Cluster profiles not available.")

    # Fetch latest reviews and custom renames from reviews DB
    latest_reviews = {}
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT group_id, action, custom_name, notes, timestamp FROM reviews ORDER BY id ASC")
        for gid, action, custom_name, notes, timestamp in cursor.fetchall():
            latest_reviews[gid] = {
                "action": action,
                "custom_name": custom_name,
                "notes": notes,
                "timestamp": timestamp,
            }

    results = []
    for _, row in state.cluster_profiles.iterrows():
        gid = int(row["cluster_id"])
        rep_sid = str(row["representative_segment_id"])
        meta = state.segments_df.loc[rep_sid]
        vid_meta = state.manifest_df.loc[meta["video_id"]]
        fps = float(vid_meta["fps"])

        rev = latest_reviews.get(gid)
        display_name = (rev.get("custom_name") if rev and rev.get("custom_name") else None) or f"Activity Group {gid:02d}"

        pct_val = float(row["pct_of_dataset"])
        is_broad = bool(pct_val > 25.0)

        ps = (getattr(state, "pattern_summaries", {}) or {}).get(gid)

        results.append({
            "group_id": gid,
            "display_name": display_name,
            "size": int(row["size"]),
            "pct_of_dataset": pct_val,
            "n_source_videos": int(row["n_source_videos"]),
            "is_broad_group": is_broad,
            "mean_distance": float(row["mean_distance"]),
            "pattern_summary": ps,
            "review": rev or {
                "action": "unreviewed",
                "custom_name": None,
                "notes": None,
                "timestamp": None,
            },
            "representative": {
                "segment_id": rep_sid,
                "video_id": meta["video_id"],
                "start_frame": int(meta["start_frame"]),
                "end_frame": int(meta["end_frame"]),
                "start_sec": round(int(meta["start_frame"]) / fps, 2),
                "end_sec": round(int(meta["end_frame"]) / fps, 2),
                "fps": fps,
                "stream_url": f"/videos/{meta['video_id']}/stream",
            }
        })
    return {"total_groups": len(results), "groups": results}


@api_router.get("/groups/{group_id}/pattern_summary")
def get_group_pattern_summary(group_id: int):
    """
    Retrieve transparent, data-driven pattern summary and empirical statistics for an activity group.
    """
    if not (0 <= group_id <= 9):
        raise HTTPException(status_code=400, detail="Invalid group identifier. Must be 0..9.")
    summaries = getattr(state, "pattern_summaries", {}) or {}
    ps = summaries.get(group_id)
    if not ps:
        raise HTTPException(status_code=404, detail=f"Pattern summary for group {group_id} not available.")
    return {
        "group_id": group_id,
        "pattern_summary": ps,
    }


@api_router.get("/groups/{group_id}/subgroups")
def get_group_subgroups(group_id: int):
    """Retrieve saved subgroups for a broad group that was previously split."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute("SELECT * FROM subgroups WHERE parent_group_id = ? ORDER BY id ASC", (group_id,))
        rows = [dict(r) for r in cur.fetchall()]

    enriched = []
    for r in rows:
        medoid_sid = str(r["representative_segment_id"])
        meta = state.segments_df.loc[medoid_sid] if (hasattr(state, "segments_df") and medoid_sid in state.segments_df.index) else None
        fps = 30.0
        start_sec, end_sec = 0.0, 0.0
        vid_id = ""
        if meta is not None:
            vid_id = meta["video_id"]
            vid_meta = state.manifest_df.loc[vid_id] if vid_id in state.manifest_df.index else None
            if vid_meta is not None:
                fps = float(vid_meta["fps"])
            start_sec = round(int(meta["start_frame"]) / fps, 2)
            end_sec = round(int(meta["end_frame"]) / fps, 2)

        enriched.append({
            "id": r["id"],
            "subgroup_index": r["subgroup_index"],
            "subgroup_id": f"{group_id}.{r['subgroup_index'] + 1}",
            "size": r["size"],
            "representative": {
                "segment_id": medoid_sid,
                "video_id": vid_id,
                "start_sec": start_sec,
                "end_sec": end_sec,
                "fps": fps,
                "stream_url": f"/videos/{vid_id}/stream" if vid_id else None,
            },
            "created_at": r["created_at"],
        })
    return {"parent_group_id": group_id, "total_subgroups": len(enriched), "subgroups": enriched}


@api_router.get("/umap")
def get_umap_data():
    """Retrieve precomputed UMAP 2D coordinates for visual clustering map (purity-free)."""
    if state.umap_df.empty:
        raise HTTPException(status_code=404, detail="UMAP coordinates not available.")
    records = []
    for _, row in state.umap_df.iterrows():
        sid = str(row["segment_id"])
        split_val = str(state.segments_df.loc[sid]["split"]) if sid in state.segments_df.index else "test"
        records.append({
            "segment_id": sid,
            "video_id": str(row["video_id"]),
            "cluster_id": int(row["cluster_id"]),
            "split": split_val,
            "x": float(row["x"]),
            "y": float(row["y"]),
            "umap_x": float(row["x"]),
            "umap_y": float(row["y"]),
            "is_representative": bool(row.get("is_representative", False)),
            "distance_to_centroid": round(float(row.get("distance_to_centroid", 0.0)), 4),
        })
    return {"total_points": len(records), "points": records}


@api_router.get("/segments/{segment_id}/thumbnail")
def get_segment_thumbnail(segment_id: str):
    """
    Safely retrieve or generate and cache a 160x90 JPEG thumbnail for a segment.
    """
    if not re.match(r"^[a-zA-Z0-9_\-]+$", segment_id):
        raise HTTPException(status_code=400, detail="Invalid segment ID format.")

    thumbs_dir = OUTPUTS_DIR / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    thumb_path = thumbs_dir / f"{segment_id}.jpg"

    if thumb_path.exists() and thumb_path.stat().st_size > 0:
        return FileResponse(thumb_path, media_type="image/jpeg")

    # Look up segment
    if segment_id not in state.segments_df.index:
        raise HTTPException(status_code=404, detail=f"Segment {segment_id} not found.")

    seg_row = state.segments_df.loc[segment_id]
    vid_id = seg_row["video_id"]
    if vid_id not in state.manifest_df.index:
        raise HTTPException(status_code=404, detail=f"Video {vid_id} not found in manifest.")

    vid_row = state.manifest_df.loc[vid_id]
    video_path = pathlib.Path(vid_row["path"])
    if not video_path.exists():
        raise HTTPException(status_code=404, detail=f"Video file missing on disk: {video_path.name}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise HTTPException(status_code=500, detail="Could not open video file.")

    start_f = int(seg_row.get("start_frame", 0))
    end_f = int(seg_row.get("end_frame", start_f + 240))
    mid_frame = int((start_f + end_f) / 2)

    ret = False
    frame = None
    try:
        for target_f in (mid_frame, start_f, 0):
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, target_f))
            ret, frame = cap.read()
            if ret and frame is not None and getattr(frame, "size", 0) > 0:
                break
    finally:
        cap.release()

    if not ret or frame is None:
        raise HTTPException(status_code=500, detail="Failed to decode video frame for thumbnail.")

    # Resize to 160x90 and write atomically to avoid partial reads during rapid hover
    thumb = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    tmp_thumb_path = thumbs_dir / f".tmp_{segment_id}_{uuid.uuid4().hex[:8]}.jpg"
    ok = cv2.imwrite(str(tmp_thumb_path), thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok or not tmp_thumb_path.exists():
        raise HTTPException(status_code=500, detail="Failed to encode thumbnail JPEG.")
    tmp_thumb_path.replace(thumb_path)

    return FileResponse(thumb_path, media_type="image/jpeg")


@api_router.get("/videos/samples")
def get_sample_videos():
    """List held-out test split surveillance videos for demonstration."""
    if state.manifest_df.empty:
        raise HTTPException(status_code=404, detail="Manifest data not loaded.")
    test_vids = state.manifest_df[state.manifest_df["split"] == "test"].copy()
    samples = []
    for vid, row in test_vids.iterrows():
        p = pathlib.Path(row["path"])
        samples.append({
            "video_id": vid,
            "filename": p.name,
            "path": str(p),
            "fps": float(row.get("fps", 30.0)),
            "total_frames": int(row.get("total_frames", 0)),
            "duration_sec": round(float(row.get("duration_sec", 0.0)), 1),
            "class_name": str(row.get("class", "Unknown")),
            "stream_url": f"/videos/{vid}/stream",
        })
    return {"total_samples": len(samples), "samples": samples}


@api_router.get("/groups/{group_id}/representative")
def get_group_representative(group_id: int):
    """Fetch representative clip details and playback bounds for group."""
    if state.cluster_profiles.empty:
        raise HTTPException(status_code=404, detail="Data not loaded.")

    sub = state.cluster_profiles[state.cluster_profiles["cluster_id"] == group_id]
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"Group {group_id} not found.")

    row = sub.iloc[0]
    rep_sid = str(row["representative_segment_id"])
    meta = state.segments_df.loc[rep_sid]
    vid_meta = state.manifest_df.loc[meta["video_id"]]
    fps = float(vid_meta["fps"])

    return {
        "group_id": group_id,
        "segment_id": rep_sid,
        "video_id": meta["video_id"],
        "video_path": str(vid_meta["path"]),
        "start_frame": int(meta["start_frame"]),
        "end_frame": int(meta["end_frame"]),
        "start_sec": round(int(meta["start_frame"]) / fps, 2),
        "end_sec": round(int(meta["end_frame"]) / fps, 2),
        "fps": fps,
        "is_broad_group": bool(row["is_broad_group"]),
        "stream_url": f"/videos/{meta['video_id']}/stream",
    }


@api_router.get("/groups/{group_id}/members")
def get_group_members(group_id: int):
    """Fetch all segment members belonging to a group."""
    if not hasattr(state, "test_predictions"):
        raise HTTPException(status_code=500, detail="Test features not initialized.")

    mask = (state.test_predictions == group_id)
    member_sids = state.test_segment_ids[mask]
    member_dists = state.test_distances[mask]

    members = []
    for sid, dist in zip(member_sids, member_dists):
        meta = state.segments_df.loc[sid]
        vid_meta = state.manifest_df.loc[meta["video_id"]]
        fps = float(vid_meta["fps"])
        members.append({
            "segment_id": sid,
            "video_id": meta["video_id"],
            "start_frame": int(meta["start_frame"]),
            "end_frame": int(meta["end_frame"]),
            "start_sec": round(int(meta["start_frame"]) / fps, 2),
            "end_sec": round(int(meta["end_frame"]) / fps, 2),
            "distance_to_centroid": round(float(dist), 4),
        })

    return {
        "group_id": group_id,
        "total_members": len(members),
        "members": members,
    }


@api_router.post("/groups/{group_id}/split")
def split_group(group_id: int, req: SplitGroupRequest):
    """
    Re-cluster a group's members into 2-4 subgroups using Agglomerative Clustering (Ward linkage)
    and compute representative medoids for each subgroup.
    """
    if not hasattr(state, "test_predictions"):
        raise HTTPException(status_code=500, detail="Test features not initialized.")

    mask = (state.test_predictions == group_id)
    n_members = int(np.sum(mask))
    if n_members < req.n_subgroups:
        raise HTTPException(status_code=400, detail=f"Cannot split {n_members} members into {req.n_subgroups} subgroups.")

    sub_X = state.test_feature_matrix[mask]
    sub_sids = state.test_segment_ids[mask]

    # Fit Agglomerative Clustering
    agg = AgglomerativeClustering(n_clusters=req.n_subgroups, linkage="ward")
    sub_labels = agg.fit_predict(sub_X)

    subgroups = []
    timestamp = datetime.datetime.now().isoformat()

    with sqlite3.connect(DB_PATH) as conn:
        for sub_idx in range(req.n_subgroups):
            s_mask = (sub_labels == sub_idx)
            s_X = sub_X[s_mask]
            s_sids = sub_sids[s_mask]
            s_size = int(len(s_sids))

            # Compute subgroup centroid and find medoid
            s_centroid = s_X.mean(axis=0, keepdims=True)
            dists = cdist(s_X, s_centroid, metric="euclidean").squeeze()
            medoid_idx = int(np.argmin(dists))
            medoid_sid = str(s_sids[medoid_idx])

            meta = state.segments_df.loc[medoid_sid]
            vid_meta = state.manifest_df.loc[meta["video_id"]]
            fps = float(vid_meta["fps"])

            # Store in DB
            conn.execute("""
                INSERT INTO subgroups (parent_group_id, subgroup_index, size, representative_segment_id, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (group_id, sub_idx, s_size, medoid_sid, timestamp))

            subgroups.append({
                "subgroup_id": f"{group_id}.{sub_idx + 1}",
                "size": s_size,
                "representative": {
                    "segment_id": medoid_sid,
                    "video_id": meta["video_id"],
                    "start_frame": int(meta["start_frame"]),
                    "end_frame": int(meta["end_frame"]),
                    "start_sec": round(int(meta["start_frame"]) / fps, 2),
                    "end_sec": round(int(meta["end_frame"]) / fps, 2),
                    "fps": fps,
                },
                "member_segment_ids": s_sids.tolist(),
            })
        conn.commit()

    return {
        "parent_group_id": group_id,
        "n_subgroups": req.n_subgroups,
        "subgroups": subgroups,
    }


@api_router.post("/reviews")
def create_review_action(req: ReviewActionRequest):
    """Record reviewer action in SQLite database."""
    timestamp = datetime.datetime.now().isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO reviews (group_id, action, custom_name, notes, timestamp)
            VALUES (?, ?, ?, ?, ?)
        """, (req.group_id, req.action, req.custom_name, req.notes, timestamp))
        conn.commit()
    rec = req.model_dump() if hasattr(req, "model_dump") else req.dict()
    return {"status": "success", "recorded_action": rec, "timestamp": timestamp}


@api_router.get("/reviews")
def get_reviews():
    """Retrieve all recorded reviewer actions."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT id, group_id, action, custom_name, notes, timestamp FROM reviews ORDER BY id DESC")
        rows = [dict(r) for r in cursor.fetchall()]
    return {"total_reviews": len(rows), "reviews": rows}


def sanitize_json_nan(obj):
    """Recursively replace float NaN and Inf with None for standard JSON compliance."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    elif isinstance(obj, dict):
        return {k: sanitize_json_nan(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [sanitize_json_nan(v) for v in obj]
    return obj


@api_router.get("/metrics")
def get_metrics():
    """
    Full scientific evaluation metrics, benchmark comparisons, and limitations note.
    Ground-truth labels are rendered exclusively here.
    """
    bundle = state.model_bundle
    headline_json = DATA_DIR / "stage10_v1e_headline_metrics.json"
    h_data = {}
    if headline_json.exists():
        with open(headline_json, "r", encoding="utf-8") as f:
            h_data = json.load(f)

    hm = h_data.get("headline_metrics", {})
    matched_k = h_data.get("matched_k_table", [])
    confusion_mat = h_data.get("confusion_matrix", {})
    per_class = h_data.get("per_class_stats", {})

    stage4f_path = DATA_DIR / "stage4f_evaluation_report.json"
    stage4f_data = {}
    if stage4f_path.exists():
        with open(stage4f_path, "r", encoding="utf-8") as f:
            stage4f_data = json.load(f)

    stage4g_path = DATA_DIR / "stage4g_evaluation_report.json"
    stage4g_data = {}
    if stage4g_path.exists():
        with open(stage4g_path, "r", encoding="utf-8") as f:
            stage4g_data = json.load(f)

    # Ensure baseline rows in matched_k table
    baseline_lookup = {
        5: {"Method": "Baseline (Motion Energy Quantiles)", "Test Purity": "0.2727", "Test ARI": "0.0159", "Review Reduction": "99.17%", "Role": "Baseline Reference"},
        10: {"Method": "Baseline (Motion Energy Quantiles)", "Test Purity": "0.3190", "Test ARI": "0.0191", "Review Reduction": "98.35%", "Role": "Baseline Reference"},
        20: {"Method": "Baseline (Motion Energy Quantiles)", "Test Purity": "0.3355", "Test ARI": "0.0116", "Review Reduction": "96.69%", "Role": "Baseline Reference"},
        30: {"Method": "Baseline (Motion Energy Quantiles)", "Test Purity": "0.3686", "Test ARI": "0.0092", "Review Reduction": "95.04%", "Role": "Baseline Reference"},
    }
    has_baseline = any("Baseline" in row.get("Method", "") for row in matched_k)
    if not has_baseline:
        new_matched_k = []
        for k_val in [5, 10, 20, 30]:
            k_rows = [r for r in matched_k if r.get("k") == k_val]
            if k_val in baseline_lookup:
                b_row = {"k": k_val, **baseline_lookup[k_val]}
                new_matched_k.append(b_row)
            new_matched_k.extend(k_rows)
        matched_k = new_matched_k

    # Dynamic cluster profiles stats (source of truth for broad group and largest group share)
    total_segments = int(state.cluster_profiles["size"].sum()) if (hasattr(state, "cluster_profiles") and not state.cluster_profiles.empty) else 605
    if hasattr(state, "cluster_profiles") and not state.cluster_profiles.empty:
        max_idx = state.cluster_profiles["size"].idxmax()
        largest_row = state.cluster_profiles.loc[max_idx]
        largest_gid = int(largest_row["cluster_id"])
        largest_clips = int(largest_row["size"])
        largest_share = float(largest_row["pct_of_dataset"])
        broad_count = int((state.cluster_profiles["pct_of_dataset"] > 25.0).sum())
    else:
        largest_gid = 8
        largest_clips = 96
        largest_share = 15.87
        broad_count = 0

    resp = {
        "model_selection": {
            "configuration_id": bundle.get("config_id", "A_kmeans_k10"),
            "feature_set": bundle.get("feature_set", "A"),
            "method": bundle.get("method", "kmeans"),
            "k": bundle.get("k", 10),
            "use_pca": bundle.get("use_pca", False),
            "headline_model": "models/v1e (Embeddings-only A, KMeans k=10)",
        },
        "performance": {
            "test_purity": hm.get("test_purity", 0.5405),
            "test_purity_95ci": hm.get("test_purity_ci_95", [0.5055, 0.6759]),
            "test_ari": hm.get("test_ari", 0.1814),
            "test_ari_95ci": hm.get("test_ari_ci_95", [0.1464, 0.3161]),
            "baseline_k10_purity": 0.3190,
            "baseline_k10_purity_95ci": [0.2842, 0.4228],
            "baseline_k10_ari": 0.0191,
            "baseline_k10_ari_95ci": [0.0193, 0.0591],
            "random_k10_purity": 0.2694,
            "random_k10_purity_95ci": [0.2505, 0.3742],
            "random_k10_ari": -0.0001,
            "random_k10_ari_95ci": [-0.0050, 0.0180],
            "review_reduction_pct": hm.get("review_reduction_pct", 98.35),
            "largest_group_share_pct": largest_share,
            "largest_group_id": largest_gid,
            "largest_group_clips": largest_clips,
            "broad_groups_count": broad_count,
            "broad_group_threshold_pct": 25.0,
            "total_segments": total_segments,
            "v1e_10seeds_purity": f"{hm.get('seeds_10_purity_mean', 0.5357)} ± {hm.get('seeds_10_purity_std', 0.0289)}",
            "v1e_10seeds_ari": f"{hm.get('seeds_10_ari_mean', 0.1808)} ± {hm.get('seeds_10_ari_std', 0.0246)}",
            "kmeans_10seeds_purity": f"{hm.get('seeds_10_purity_mean', 0.5357)} ± {hm.get('seeds_10_purity_std', 0.0289)}",
            "kmeans_10seeds_ari": f"{hm.get('seeds_10_ari_mean', 0.1808)} ± {hm.get('seeds_10_ari_std', 0.0246)}",
            "anomaly_only_purity": hm.get("anomaly_only_purity", 0.5425),
            "anomaly_only_ari": hm.get("anomaly_only_ari", 0.1465),
            "anomaly_only_n_clusters": 9,
            "anomaly_only_n_segments": 494,
        },
        "matched_k_table": matched_k,
        "confusion_matrix": confusion_mat,
        "per_class_stats": per_class,
        "ablation_v1_cw05": {
            "config_id": "C_w0.5_kmeans_k10",
            "test_purity": 0.5587,
            "test_ari": 0.2126,
            "paired_bootstrap_pur_diff_ci": [-0.0578, 0.0700],
            "paired_bootstrap_ari_diff_ci": [-0.0521, 0.1177],
            "note": "Gain of optical flow over embeddings alone is not statistically significant at 95% confidence (CI includes 0), while adding ~0.85s latency.",
        },
        "motion_triggered_clip_recorder_pilot": {
            "notice": "Observed event recall is not distinguishable from random alerts at the same rate; this feature is a recording/triage aid, not a validated detector.",
            "event_recall_observed": "14.3% (3/21 events)",
            "random_control_recall": "5.7% (95% interval [0.0%, 19.0%])",
            "inside_events_rate": "13.14 / hr",
            "outside_events_rate": "4.88 / hr",
            "rate_ratio": "2.69x",
            "pooled_false_alert_rate": "11.04 / active hr (95% CI [2.12, 20.67])",
            "stage4f_details": stage4f_data,
            "stage4g_details": stage4g_data,
        },
        "limitations": [
            "Label noise lowers the metrics: video-level labels mean non-event segments inherit category, capping purity and ARI.",
            "Scene appearance may raise the metrics: CLIP features may group by static background or room lighting.",
            "Flow's gain is not statistically established: paired bootstrap CI includes 0.",
            "Assault and Arrest are weakly separated due to visual similarities in close physical human scuffles.",
            "Motion alerts are an automated clip recording aid, not an automated incident detector.",
        ],
    }
    return sanitize_json_nan(resp)


def _resolve_video_file_by_name(name_or_id: str) -> Optional[pathlib.Path]:
    """
    Safely resolve a video file across:
    1. Direct upload path or prefixed upload filename in DATA_DIR / 'uploads'
    2. Video ID or filename match in state.manifest_df
    3. Direct recursive search in DATA_DIR / 'raw'
    """
    if not name_or_id:
        return None

    clean_name = pathlib.Path(name_or_id).name
    clean_name = urllib.parse.unquote(clean_name)

    # 1. Look in data/uploads
    uploads_dir = DATA_DIR / "uploads"
    if uploads_dir.exists():
        direct = (uploads_dir / clean_name).resolve()
        if direct.exists() and direct.is_file():
            return direct
        # Match upload pattern: e.g. up_*_filename
        for f in uploads_dir.glob(f"*_{clean_name}"):
            if f.is_file():
                return f.resolve()
        for f in uploads_dir.glob(f"*{clean_name}*"):
            if f.is_file() and f.suffix.lower() in [".mp4", ".avi", ".mkv"]:
                return f.resolve()

    # 2. Look in manifest_df
    if hasattr(state, "manifest_df") and state.manifest_df is not None and not state.manifest_df.empty:
        # Check by video_id
        if clean_name in state.manifest_df.index:
            cand = pathlib.Path(state.manifest_df.loc[clean_name, "path"]).resolve()
            if cand.exists() and cand.is_file():
                return cand
        # Check by filename in path column
        for _, row in state.manifest_df.iterrows():
            row_p = pathlib.Path(str(row.get("path", "")))
            if row_p.name == clean_name:
                cand = row_p.resolve()
                if cand.exists() and cand.is_file():
                    return cand

    # 3. Look in data/raw
    raw_dir = DATA_DIR / "raw"
    if raw_dir.exists():
        matches = list(raw_dir.rglob(clean_name))
        if matches and matches[0].is_file():
            return matches[0].resolve()

    return None


@api_router.api_route("/videos/{video_id}/stream", methods=["GET", "HEAD"])
def stream_video(video_id: str):
    """Serve local mp4 video file with HTTP Range and HEAD support."""
    target_path: Optional[pathlib.Path] = None
    if hasattr(state, "manifest_df") and state.manifest_df is not None and video_id in state.manifest_df.index:
        cand = pathlib.Path(state.manifest_df.loc[video_id, "path"]).resolve()
        if cand.exists() and cand.is_file():
            target_path = cand

    if target_path is None:
        target_path = _resolve_video_file_by_name(video_id)

    if target_path is None or not target_path.exists():
        raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found.")

    return FileResponse(
        target_path,
        media_type="video/mp4",
        headers={"Accept-Ranges": "bytes"}
    )


@api_router.api_route("/uploads/{filename}/stream", methods=["GET", "HEAD"])
def stream_uploaded_video(filename: str):
    """Serve uploaded or raw video file from uploads/manifest with HTTP Range and HEAD support."""
    target_path = _resolve_video_file_by_name(filename)
    if target_path is None or not target_path.exists():
        raise HTTPException(status_code=404, detail=f"Uploaded video file '{filename}' not found.")
    return FileResponse(
        target_path,
        media_type="video/mp4",
        headers={"Accept-Ranges": "bytes"}
    )


@api_router.api_route("/analyze/{upload_id}/video", methods=["GET", "HEAD"])
@api_router.api_route("/analyze/{upload_id}/stream", methods=["GET", "HEAD"])
def stream_analyzed_video(upload_id: str):
    """
    Serve analyzed surveillance video with HTTP Range and HEAD support for a given analysis run (upload_id).
    Resolves the video from analysis summary, uploads directory, or manifest.
    """
    if not re.match(r"^[a-zA-Z0-9_\-]+$", upload_id):
        raise HTTPException(status_code=400, detail="Invalid upload ID format.")

    summary_file = OUTPUTS_DIR / upload_id / "analysis_summary.json"
    target_path: Optional[pathlib.Path] = None

    if summary_file.exists():
        try:
            with open(summary_file, "r", encoding="utf-8") as f:
                summary_data = json.load(f)
            raw_path = summary_data.get("video_path")
            if raw_path:
                cand = pathlib.Path(raw_path).resolve()
                if cand.exists() and cand.is_file():
                    target_path = cand
            if target_path is None and summary_data.get("video_name"):
                target_path = _resolve_video_file_by_name(summary_data["video_name"])
        except Exception as e:
            log.warning("Could not read analysis_summary.json for %s: %s", upload_id, e)

    # Check active job if summary file not yet on disk or incomplete
    if target_path is None and analysis_job.upload_id == upload_id and analysis_job.video_name:
        target_path = _resolve_video_file_by_name(analysis_job.video_name)

    # Check uploads directory for upload_id prefix
    if target_path is None:
        uploads_dir = DATA_DIR / "uploads"
        if uploads_dir.exists():
            for f in uploads_dir.glob(f"{upload_id}_*"):
                if f.is_file():
                    target_path = f.resolve()
                    break

    if target_path is None or not target_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Video file for analysis run '{upload_id}' not found on server."
        )

    return FileResponse(
        target_path,
        media_type="video/mp4",
        headers={"Accept-Ranges": "bytes"}
    )


@api_router.post("/analyze/start")
async def start_analysis_job(
    file: Optional[UploadFile] = File(None),
    video_path: Optional[str] = Query(None),
    video_id: Optional[str] = Query(None),
):
    """
    Launch video analysis as a managed background job (one job at a time).
    Enforces 500 MB upload limit and validates allowed extensions (.mp4, .avi).
    """
    global analysis_job
    if analysis_job.is_running:
        raise HTTPException(
            status_code=409,
            detail="An analysis job is already currently running. Please wait for it to complete."
        )

    target_path: Optional[pathlib.Path] = None
    upload_id = f"up_{int(time.time())}_{uuid.uuid4().hex[:6]}"

    if file is not None and file.filename:
        # Check extension
        ext = pathlib.Path(file.filename).suffix.lower()
        if ext not in [".mp4", ".avi"]:
            raise HTTPException(status_code=400, detail="Unsupported video format. Only .mp4 and .avi files are supported.")

        uploads_dir = DATA_DIR / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        # Sanitize filename (alphanumeric, underscore, hyphen, dot only)
        raw_name = pathlib.Path(file.filename).name
        safe_name = re.sub(r"[^a-zA-Z0-9_\-\.]", "_", raw_name)
        saved_filename = f"{upload_id}_{safe_name}"
        target_path = uploads_dir / saved_filename

        # Stream save while enforcing 500 MB maximum size limit
        MAX_UPLOAD_BYTES = 500 * 1024 * 1024
        total_read = 0
        with open(target_path, "wb") as f_out:
            while chunk := await file.read(1024 * 1024):
                total_read += len(chunk)
                if total_read > MAX_UPLOAD_BYTES:
                    f_out.close()
                    target_path.unlink(missing_ok=True)
                    raise HTTPException(status_code=413, detail="File size exceeds the 500 MB maximum limit.")
                f_out.write(chunk)

    elif video_id is not None:
        if video_id not in state.manifest_df.index:
            raise HTTPException(status_code=404, detail=f"Video ID '{video_id}' not found in manifest.")
        target_path = pathlib.Path(state.manifest_df.loc[video_id, "path"])
    elif video_path is not None:
        target_path = pathlib.Path(video_path)
    else:
        raise HTTPException(status_code=400, detail="Must provide an uploaded video file, video_id, or video_path.")

    if not target_path.exists():
        raise HTTPException(status_code=404, detail=f"Target video file not found: {target_path}")

    # Initialize job state
    analysis_job.is_running = True
    analysis_job.status = "running"
    analysis_job.upload_id = upload_id
    analysis_job.video_name = target_path.name
    analysis_job.progress = 0
    analysis_job.stage = "Initializing video pipeline..."
    analysis_job.error = None
    analysis_job.result = None
    analysis_job.started_at = datetime.datetime.now().isoformat()
    analysis_job.finished_at = None

    # Start background thread
    t = threading.Thread(
        target=_run_analysis_worker,
        args=(target_path, upload_id),
        daemon=True,
    )
    t.start()

    return {
        "status": "started",
        "upload_id": upload_id,
        "video_name": target_path.name,
    }


@api_router.get("/analyze/status")
def get_analysis_status():
    """Retrieve progress and telemetry for the current or most recent analysis job."""
    return {
        "is_running": analysis_job.is_running,
        "status": analysis_job.status,
        "progress": analysis_job.progress,
        "stage": analysis_job.stage,
        "upload_id": analysis_job.upload_id,
        "video_name": analysis_job.video_name,
        "error": analysis_job.error,
        "started_at": analysis_job.started_at,
        "finished_at": analysis_job.finished_at,
        "result": analysis_job.result,
    }


@api_router.get("/analyze/{upload_id}")
def get_analysis_by_id(upload_id: str):
    """Fetch complete analysis summary JSON for a specific upload run."""
    if not re.match(r"^[a-zA-Z0-9_\-]+$", upload_id):
        raise HTTPException(status_code=400, detail="Invalid upload ID format.")
    summary_file = OUTPUTS_DIR / upload_id / "analysis_summary.json"
    if not summary_file.exists():
        raise HTTPException(status_code=404, detail=f"Analysis run '{upload_id}' not found.")
    with open(summary_file, "r", encoding="utf-8") as f:
        return json.load(f)


@api_router.post("/analyze")
async def analyze_video_endpoint(
    file: Optional[UploadFile] = File(None),
    video_path: Optional[str] = Query(None),
    video_id: Optional[str] = Query(None),
):
    """
    Stage 8 Upload Analysis Endpoint.
    Accepts an uploaded video file, video_path, or local video_id.
    Segments into 8s windows (50% overlap), extracts CLIP ViT-B/32 visual embeddings,
    assigns clusters using models/v1e, computes motion energy and within-video
    activity score (percentile), cuts merged clips per group with ffmpeg, extracts key images,
    and returns ranked active windows.
    """
    target_path: Optional[pathlib.Path] = None
    upload_id = f"up_{int(time.time())}_{uuid.uuid4().hex[:6]}"

    if file is not None and file.filename:
        # Save uploaded file into uploads directory
        uploads_dir = DATA_DIR / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        # Sanitize filename
        safe_name = pathlib.Path(file.filename).name.replace(" ", "_")
        saved_filename = f"{upload_id}_{safe_name}"
        target_path = uploads_dir / saved_filename
        with open(target_path, "wb") as f_out:
            content = await file.read()
            f_out.write(content)
    elif video_id is not None:
        if video_id not in state.manifest_df.index:
            raise HTTPException(status_code=404, detail=f"Video ID '{video_id}' not found in manifest.")
        target_path = pathlib.Path(state.manifest_df.loc[video_id, "path"])
    elif video_path is not None:
        target_path = pathlib.Path(video_path)
    else:
        raise HTTPException(status_code=400, detail="Must provide an uploaded video file, video_id, or video_path.")

    if not target_path.exists():
        raise HTTPException(status_code=404, detail=f"Target video file not found: {target_path}")

    try:
        analyzer = get_analyzer()
        summary = analyzer.analyze_video(
            video_path=target_path,
            upload_id=upload_id,
        )
        return summary
    except Exception as e:
        log.exception("Analysis failed: %s", e)
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")


@api_router.api_route("/outputs/{upload_id}/{file_path:path}", methods=["GET", "HEAD"])
def serve_output_file(upload_id: str, file_path: str):
    """
    Serve generated analysis artifacts (clips, key frames, JSON summaries) with HTTP Range and HEAD support.
    """
    full_path = (OUTPUTS_DIR / upload_id / file_path).resolve()
    if not str(full_path).startswith(str(OUTPUTS_DIR.resolve())):
        raise HTTPException(status_code=403, detail="Forbidden file path access.")
    if not full_path.exists():
        raise HTTPException(status_code=404, detail="File not found.")

    ext = full_path.suffix.lower()
    media_types = {
        ".mp4": "video/mp4",
        ".avi": "video/x-msvideo",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".json": "application/json",
    }
    media_type = media_types.get(ext, "application/octet-stream")
    headers = {"Accept-Ranges": "bytes"} if ext in [".mp4", ".avi"] else None
    return FileResponse(full_path, media_type=media_type, headers=headers)


@api_router.get("/analyses")
def list_analyses():
    """List all previous analysis runs saved under outputs/."""
    runs = []
    if OUTPUTS_DIR.exists():
        for d in sorted(OUTPUTS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if d.is_dir():
                summary_file = d / "analysis_summary.json"
                if summary_file.exists():
                    try:
                        import json
                        with open(summary_file, "r", encoding="utf-8") as f:
                            data = json.load(f)
                            runs.append({
                                "upload_id": d.name,
                                "video_name": data.get("video_name", d.name),
                                "duration_sec": data.get("duration_sec", 0),
                                "total_windows": data.get("total_windows", 0),
                                "total_unusual_windows": data.get("total_unusual_windows", 0),
                                "time_per_minute_video_sec": data.get("time_per_minute_video_sec", 0),
                                "created_at": datetime.datetime.fromtimestamp(d.stat().st_mtime).isoformat(),
                            })
                    except Exception:
                        runs.append({"upload_id": d.name})
    return {"total_runs": len(runs), "runs": runs}


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 9: LIVE MONITOR, WEBSOCKETS & ALERT NOTIFICATIONS
# ─────────────────────────────────────────────────────────────────────────────

@api_router.get("/alerts")
def get_alerts(acknowledged: Optional[bool] = None):
    """Fetch stored alert events from SQLite."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        if acknowledged is None:
            cur.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT 100")
        else:
            cur.execute("SELECT * FROM alerts WHERE acknowledged = ? ORDER BY id DESC LIMIT 100", (1 if acknowledged else 0,))
        rows = cur.fetchall()
        return [dict(r) for r in rows]


@api_router.post("/alerts/{alert_id}/acknowledge")
def acknowledge_alert(alert_id: int):
    """Mark alert as acknowledged by a reviewer."""
    now_str = datetime.datetime.now().isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.cursor()
        cur.execute("UPDATE alerts SET acknowledged = 1, acknowledged_at = ? WHERE id = ?", (now_str, alert_id))
        conn.commit()
        if cur.rowcount == 0:
            raise HTTPException(status_code=404, detail="Alert not found.")
    return {"status": "success", "alert_id": alert_id, "acknowledged_at": now_str}


@api_router.post("/live/start")
def start_live_monitor(
    source: str = Query(..., description="RTSP URL, webcam index (0), or local video path"),
    camera_id: str = Query("CAM_BORDER_01"),
    motion_z_threshold: Optional[float] = Query(None),
    cooldown_sec: float = Query(60.0),
):
    """Start real-time monitoring on a video stream or camera."""
    monitor = get_live_monitor()
    monitor.start(
        source=source,
        camera_id=camera_id,
        motion_z_threshold=motion_z_threshold,
        cooldown_sec=cooldown_sec,
    )
    return {"status": "started", "camera_id": camera_id, "source": source}


@api_router.post("/live/stop")
def stop_live_monitor():
    """Stop the running live monitor."""
    monitor = get_live_monitor()
    monitor.stop()
    return {"status": "stopped"}


@api_router.get("/live/status")
def get_live_status():
    """Get live monitor telemetry, buffer duration, scoring latency, and alerts."""
    monitor = get_live_monitor()
    return monitor.get_status()


@api_router.get("/live/feed")
def live_video_feed():
    """MJPEG live stream of latest incoming surveillance frames."""
    monitor = get_live_monitor()

    def frame_generator():
        while True:
            frame = monitor.latest_frame_bgr
            if frame is not None:
                ret, jpeg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ret:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n"
                    )
            time.sleep(0.033)  # ~30 fps

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@api_router.websocket("/ws/live")
async def websocket_live_endpoint(websocket: WebSocket):
    """WebSocket connection for real-time alert pop-ups and live status updates."""
    await ws_manager.connect(websocket)
    monitor = get_live_monitor()
    try:
        # Initial greeting with status
        await websocket.send_json({"event": "status", "data": monitor.get_status()})
        while True:
            data = await websocket.receive_text()
            # Handle client commands if any (e.g. ping)
            if data == "ping":
                await websocket.send_json({"event": "pong", "time": time.time()})
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception as e:
        log.warning("WebSocket handler exception: %s", e)
        ws_manager.disconnect(websocket)


# ─────────────────────────────────────────────────────────────────────────────
# Live Camera Management Endpoints (Stage 12.1)
# ─────────────────────────────────────────────────────────────────────────────

@api_router.get("/live/cameras")
def list_registered_cameras():
    """List all registered surveillance cameras with live status, health metrics, and masked URLs."""
    cams = camera_stream_manager.get_registered_cameras()
    total = len(cams)
    online = sum(1 for c in cams if c.get("status") == "connected" or c.get("playback_state") in ("PLAYING", "PAUSED"))
    offline = total - online
    playing = sum(1 for c in cams if c.get("playback_state") == "PLAYING" or (c.get("status") == "connected" and not c.get("is_paused")))
    paused = sum(1 for c in cams if c.get("playback_state") == "PAUSED" or (c.get("status") == "connected" and c.get("is_paused")))
    standby = sum(1 for c in cams if c.get("playback_state") in ("STANDBY", "DISCONNECTED") or c.get("status") == "disconnected")
    error = sum(1 for c in cams if c.get("playback_state") == "ERROR" or c.get("status") == "error")
    connecting = sum(1 for c in cams if c.get("playback_state") == "CONNECTING" or c.get("status") == "connecting")
    return {
        "total_cameras": total,
        "online_cameras": online,
        "offline_cameras": offline,
        "playing_cameras": playing,
        "paused_cameras": paused,
        "standby_cameras": standby,
        "error_cameras": error,
        "connecting_cameras": connecting,
        "cameras": cams,
    }


@api_router.post("/live/cameras", status_code=201)
def register_new_camera(req: CameraRegisterRequest):
    """Register a new IP / RTSP camera in SQLite registry."""
    existing = camera_stream_manager.repository.get_camera(req.camera_id)
    if existing:
        raise HTTPException(
            status_code=409,
            detail=f"Camera with ID '{req.camera_id}' is already registered.",
        )

    created = camera_stream_manager.repository.add_camera(req)
    created_copy = dict(created)
    created_copy["rtsp_url"] = mask_stream_url(created_copy["rtsp_url"])
    return {
        "status": "success",
        "message": f"Camera '{req.camera_id}' registered successfully.",
        "camera": created_copy,
    }


@api_router.put("/live/cameras/{camera_id}")
def update_camera_config(camera_id: str, req: CameraUpdateRequest):
    """Update camera configuration (name, location, or RTSP URL)."""
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    updated = camera_stream_manager.repository.update_camera(valid_cid, req)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found.")

    updated_copy = dict(updated)
    updated_copy["rtsp_url"] = mask_stream_url(updated_copy["rtsp_url"])
    return {
        "status": "success",
        "message": f"Camera '{valid_cid}' configuration updated.",
        "camera": updated_copy,
    }


@api_router.delete("/live/cameras/{camera_id}")
def delete_registered_camera(camera_id: str):
    """Safely disconnect and permanently remove camera from registry."""
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    deleted = camera_stream_manager.delete_camera(valid_cid)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found.")

    return {
        "status": "success",
        "message": f"Camera '{valid_cid}' removed from registry.",
    }


@api_router.post("/live/cameras/{camera_id}/connect")
def connect_camera_stream(camera_id: str):
    """Initiate connection to camera stream in independent worker thread."""
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        res = camera_stream_manager.connect_camera(valid_cid)
        return res
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found.")


@api_router.post("/live/cameras/{camera_id}/disconnect")
def disconnect_camera_stream(camera_id: str):
    """Safely disconnect camera stream and release resources."""
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        res = camera_stream_manager.disconnect_camera(valid_cid)
        return res
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found.")


@api_router.get("/live/cameras/{camera_id}/status")
def get_camera_stream_status(camera_id: str):
    """Get real-time connection status and telemetry for specific camera."""
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    st = camera_stream_manager.get_camera_status(valid_cid)
    if not st:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found.")
    return st


@api_router.get("/live/cameras/{camera_id}/health")
def get_camera_health(camera_id: str):
    """Retrieve lightweight health telemetry and diagnostics for a specific camera."""
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    health = camera_stream_manager.get_camera_health(valid_cid)
    if not health:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found.")
    return health


# ─────────────────────────────────────────────────────────────────────────────
# Real-Time CCTV Streaming & Simulated Demo Feeds (Stage 12.2)
# ─────────────────────────────────────────────────────────────────────────────

class DemoCameraRegisterRequest(BaseModel):
    camera_id: str = Field(..., description="Unique alphanumeric identifier (e.g. DEMO_CAM_01)")
    camera_name: str = Field(..., min_length=1, max_length=100, description="Human-readable camera label")
    video_path: Optional[str] = Field(None, description="Path to video file within data/")
    video_id: Optional[str] = Field(None, description="Video ID from held-out test split (e.g. v00001)")
    location_description: Optional[str] = Field(None, max_length=250, description="Location description")
    auto_connect: bool = Field(True, description="Whether to immediately connect and start stream")


@api_router.get("/live/cameras/{camera_id}/stream")
def stream_camera_mjpeg(camera_id: str):
    """
    Stream live CCTV video as multipart/x-mixed-replace MJPEG.
    Thread-safe latest-frame distribution supports multiple concurrent browser viewers.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    cam = camera_stream_manager.repository.get_camera(valid_cid)
    if not cam:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found in registry.")

    worker = camera_stream_manager.get_stream_worker(valid_cid)
    # If not connected or in error, initiate connection automatically
    if not worker or worker.status not in ("connected", "connecting"):
        camera_stream_manager.connect_camera(valid_cid)
        worker = camera_stream_manager.get_stream_worker(valid_cid)

    if not worker:
        raise HTTPException(status_code=503, detail=f"Camera '{valid_cid}' stream worker unavailable.")

    return StreamingResponse(
        worker.iter_mjpeg_frames(target_fps=25.0),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
            "Connection": "keep-alive",
        },
    )


@api_router.get("/live/cameras/{camera_id}/frame")
def get_camera_frame(camera_id: str):
    """
    Retrieve single latest JPEG frame snapshot from camera worker.
    Closes HTTP connection immediately to prevent browser connection exhaustion in dense grids.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    worker = camera_stream_manager.get_stream_worker(valid_cid)
    if not worker or worker.status not in ("connected", "connecting"):
        camera_stream_manager.connect_camera(valid_cid)
        worker = camera_stream_manager.get_stream_worker(valid_cid)

    if not worker:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' stream worker unavailable.")

    jpeg = worker.get_latest_jpeg()
    if jpeg is None:
        raise HTTPException(status_code=503, detail="No frame available yet.")

    return Response(
        content=jpeg,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )


@api_router.post("/live/cameras/{camera_id}/pause")
def pause_camera_stream(camera_id: str):
    """Pause playback on a simulated CCTV camera stream."""
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        return camera_stream_manager.pause_camera(valid_cid)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' is not actively streaming.")


@api_router.post("/live/cameras/{camera_id}/resume")
def resume_camera_stream(camera_id: str):
    """Resume playback on a paused CCTV camera stream."""
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        return camera_stream_manager.resume_camera(valid_cid)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' is not actively streaming.")


@api_router.post("/live/cameras/demo", status_code=201)
def register_demo_camera(req: DemoCameraRegisterRequest):
    """Register and optionally connect a simulated live CCTV camera using held-out surveillance video."""
    try:
        valid_cid = validate_camera_id(req.camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    resolved_path: Optional[str] = None
    if req.video_id and not state.manifest_df.empty:
        if req.video_id in state.manifest_df.index:
            resolved_path = str(state.manifest_df.loc[req.video_id, "path"])
        else:
            raise HTTPException(status_code=404, detail=f"Video ID '{req.video_id}' not found in manifest.")
    elif req.video_path:
        resolved_path = req.video_path
    else:
        # Default to first available test video
        if not state.manifest_df.empty:
            test_vids = state.manifest_df[state.manifest_df["split"] == "test"]
            if not test_vids.empty:
                resolved_path = str(test_vids.iloc[0]["path"])

    if not resolved_path:
        raise HTTPException(status_code=400, detail="No video file or video_id specified for simulated camera.")

    try:
        valid_path = validate_demo_video_path(resolved_path)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))

    # Check if already exists; if so, update
    existing = camera_stream_manager.repository.get_camera(valid_cid)
    if existing:
        camera_stream_manager.repository.update_camera(
            valid_cid,
            CameraUpdateRequest(
                camera_name=req.camera_name,
                rtsp_url=valid_path,
                location_description=req.location_description,
                is_demo=True,
            ),
        )
        saved = camera_stream_manager.repository.get_camera(valid_cid)
    else:
        saved = camera_stream_manager.repository.add_camera(
            CameraRegisterRequest(
                camera_id=valid_cid,
                camera_name=req.camera_name,
                rtsp_url=valid_path,
                location_description=req.location_description,
                is_demo=True,
            )
        )

    # Auto connect if requested
    if req.auto_connect:
        camera_stream_manager.connect_camera(valid_cid)

    saved_copy = dict(saved)
    saved_copy["is_demo"] = bool(saved_copy.get("is_demo", 0))
    saved_copy["rtsp_url"] = mask_stream_url(saved_copy["rtsp_url"])
    return {
        "status": "success",
        "message": f"Demo camera '{valid_cid}' registered and configured.",
        "camera": saved_copy,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Advanced Multi-Camera Simulation & Global Demo Controls (Stage 12.2.1)
# ─────────────────────────────────────────────────────────────────────────────

@api_router.get("/live/demo/sources")
def list_available_surveillance_sources():
    """List approved dataset surveillance videos available for simulated CCTV streaming."""
    sources = get_available_surveillance_sources()
    return {
        "status": "success",
        "total_sources": len(sources),
        "sources": sources,
    }


@api_router.post("/live/demo/start-all")
def start_all_demo_cameras():
    """Start and connect all registered simulated cameras."""
    return camera_stream_manager.start_all_simulated()


@api_router.post("/live/demo/stop-all")
def stop_all_demo_cameras():
    """Safely stop and disconnect all simulated cameras."""
    return camera_stream_manager.stop_all_simulated()


@api_router.post("/live/demo/pause-all")
def pause_all_demo_cameras():
    """Pause all active simulated cameras at their current positions."""
    return camera_stream_manager.pause_all_simulated()


@api_router.post("/live/demo/resume-all")
def resume_all_demo_cameras():
    """Resume all paused simulated cameras from their previous positions."""
    return camera_stream_manager.resume_all_simulated()


@api_router.post("/live/demo/reset")
def reset_demo_playback():
    """Reset simulated cameras to frame 0 and restart demo."""
    return camera_stream_manager.reset_demo()


@api_router.post("/live/cameras/{camera_id}/speed")
def change_camera_playback_speed(camera_id: str, req: CameraSpeedRequest):
    """Adjust playback speed multiplier (0.5x, 1.0x, 1.5x, 2.0x) for camera."""
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        return camera_stream_manager.set_camera_speed(valid_cid, req.speed)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' is not actively streaming.")


@api_router.post("/live/cameras/{camera_id}/source")
def change_camera_video_source(camera_id: str, req: CameraChangeSourceRequest):
    """Assign or change the video source for a simulated camera."""
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    cam = camera_stream_manager.repository.get_camera(valid_cid)
    if not cam:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found in registry.")

    resolved_path: Optional[str] = None
    if req.video_id and not state.manifest_df.empty:
        if req.video_id in state.manifest_df.index:
            resolved_path = str(state.manifest_df.loc[req.video_id, "path"])
        else:
            raise HTTPException(status_code=404, detail=f"Video ID '{req.video_id}' not found.")
    elif req.video_path and str(req.video_path).strip():
        resolved_path = req.video_path

    if not resolved_path:
        raise HTTPException(status_code=400, detail="video_path or video_id required.")

    try:
        valid_path = validate_readable_video_source(resolved_path)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        return camera_stream_manager.change_camera_source(valid_cid, valid_path)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found in registry.")
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(status_code=400, detail=str(e))


# ─────────────────────────────────────────────────────────────────────────────
# Stage 12.3.1 – Real-Time Per-Camera Motion Analytics Endpoints
# ─────────────────────────────────────────────────────────────────────────────

class AnalyticsStartRequest(BaseModel):
    camera_ids: Optional[list[str]] = None


@api_router.get("/live/analytics/status")
def get_motion_analytics_status():
    """Query global real-time motion analytics status and camera counts."""
    return motion_analytics_manager.get_status()


@api_router.get("/live/cameras/{camera_id}/analytics")
def get_camera_motion_analytics(camera_id: str):
    """Query real-time motion detection metrics for an individual camera."""
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        return motion_analytics_manager.get_camera_analytics(valid_cid)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found in registry.")


@api_router.post("/live/analytics/start")
def start_motion_analytics(req: Optional[AnalyticsStartRequest] = None):
    """Start real-time motion analytics across connected surveillance cameras."""
    cids = req.camera_ids if req else None
    return motion_analytics_manager.start_analytics(camera_ids=cids)


@api_router.post("/live/analytics/ensure")
def ensure_motion_analytics():
    """Ensure analytics workers are attached to all currently streaming cameras."""
    return motion_analytics_manager.ensure_connected_cameras_monitored()


@api_router.post("/live/analytics/stop")
def stop_motion_analytics():
    """Stop real-time motion analytics across all cameras."""
    return motion_analytics_manager.stop_analytics()


@api_router.get("/live/cameras/{camera_id}/analytics/preview")
def get_camera_analytics_preview(camera_id: str, type: str = Query("annotated", pattern="^(annotated|mask)$")):
    """
    Retrieve latest motion visualization preview JPEG (annotated bounding boxes or binary mask).
    Thread-safe, decoupled from camera capture loop.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        from fastapi.responses import Response
        jpeg_bytes = motion_analytics_manager.get_preview_jpeg(valid_cid, preview_type=type)
        return Response(
            content=jpeg_bytes,
            media_type="image/jpeg",
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found in registry.")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 12.3.2 – Motion Energy & Temporal Activity Analytics Endpoints
# ─────────────────────────────────────────────────────────────────────────────

class HistoryResetRequest(BaseModel):
    camera_id: Optional[str] = None


class BaselineResetRequest(BaseModel):
    simulated_only: bool = True


class TopologyRelationshipCreate(BaseModel):
    source_camera_id: str = Field(..., max_length=64)
    target_camera_id: str = Field(..., max_length=64)
    relationship_type: str = Field("ADJACENT_SECTOR", max_length=64)
    min_travel_time_seconds: float = Field(0.0, ge=0.0, le=3600.0)
    max_travel_time_seconds: float = Field(30.0, ge=0.0, le=3600.0)
    confidence: float = Field(0.8, ge=0.0, le=1.0)
    bidirectional: bool = False
    notes: Optional[str] = Field(None, max_length=256)


class TopologyRelationshipUpdate(BaseModel):
    relationship_type: Optional[str] = Field(None, max_length=64)
    min_travel_time_seconds: Optional[float] = Field(None, ge=0.0, le=3600.0)
    max_travel_time_seconds: Optional[float] = Field(None, ge=0.0, le=3600.0)
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    notes: Optional[str] = Field(None, max_length=256)


class CorrelationAcknowledgeRequest(BaseModel):
    acknowledged_by: Optional[str] = Field("Operator", max_length=64)


class ValidationConfigUpdate(BaseModel):
    temporal_matching_window: Optional[float] = Field(None, ge=5.0, le=120.0)
    expected_min_travel_time: Optional[float] = Field(None, ge=0.0, le=300.0)
    expected_max_travel_time: Optional[float] = Field(None, ge=5.0, le=600.0)
    correlation_confidence_threshold: Optional[float] = Field(None, ge=10.0, le=100.0)
    min_sequence_length: Optional[int] = Field(None, ge=1, le=10)
    sequence_expiration_timeout: Optional[float] = Field(None, ge=10.0, le=600.0)
    duplicate_suppression_window: Optional[float] = Field(None, ge=5.0, le=300.0)
    updated_by: Optional[str] = Field("Operator", max_length=64)


class ValidationConfigResetRequest(BaseModel):
    updated_by: Optional[str] = Field("Operator", max_length=64)


class ValidationRunRequest(BaseModel):
    scenarios: Optional[list[str]] = None
    executed_by: Optional[str] = Field("Operator", max_length=64)


class RobustnessRunRequest(BaseModel):
    intensity: Optional[float] = Field(0.5, ge=0.1, le=1.0)
    seed: Optional[int] = Field(42, ge=1)
    executed_by: Optional[str] = Field("Operator", max_length=64)


class RobustnessConfigUpdate(BaseModel):
    default_intensity: Optional[float] = Field(None, ge=0.1, le=1.0)
    default_seed: Optional[int] = Field(None, ge=1)
    auto_evaluate_on_startup: Optional[bool] = None


class ROICreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    polygon: list[list[float]] = Field(..., min_length=3, max_length=32)
    region_type: Optional[str] = Field("MONITORED")
    sensitivity: Optional[float] = Field(1.0, ge=0.1, le=2.0)
    enabled: Optional[bool] = Field(True)

ROICreateRequest.model_rebuild()


class ROIUpdateRequest(BaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=64)
    polygon: Optional[list[list[float]]] = Field(None, min_length=3, max_length=32)
    region_type: Optional[str] = Field(None)
    sensitivity: Optional[float] = Field(None, ge=0.1, le=2.0)
    enabled: Optional[bool] = None

ROIUpdateRequest.model_rebuild()


class ROIPreviewRequest(BaseModel):
    test_polygon: Optional[list[list[float]]] = None
    region_type: Optional[str] = Field("MONITORED")
    name: Optional[str] = Field("Preview Region")

ROIPreviewRequest.model_rebuild()


class ROIEventAcknowledgeRequest(BaseModel):
    acknowledged_by: Optional[str] = Field("operator", max_length=64)
    note: Optional[str] = Field(None, max_length=256)

ROIEventAcknowledgeRequest.model_rebuild()


class ROIBaselineResetRequest(BaseModel):
    reset_reason: Optional[str] = Field("Operator requested baseline recalibration", max_length=128)

ROIBaselineResetRequest.model_rebuild()


class ROIValidationRunRequest(BaseModel):
    seed: Optional[int] = Field(42, ge=1, le=100000)

ROIValidationRunRequest.model_rebuild()


@api_router.get("/live/cameras/{camera_id}/motion-energy")
def get_camera_motion_energy_endpoint(camera_id: str):
    """
    Retrieve current quantitative motion energy (0-100), intensity classification,
    and spatial region metrics for a single camera.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        return motion_analytics_manager.get_camera_motion_energy(valid_cid)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found in registry.")


@api_router.get("/live/cameras/{camera_id}/activity-history")
def get_camera_activity_history_endpoint(
    camera_id: str,
    window: int = Query(60, ge=1, le=300, description="History window in seconds (e.g. 5, 15, 30, 60)"),
):
    """
    Retrieve chronological historical activity samples (up to 300 samples / 60 seconds)
    for an individual camera.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        return motion_analytics_manager.get_camera_activity_history(valid_cid, window_seconds=window)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found in registry.")


@api_router.get("/live/cameras/{camera_id}/activity-summary")
def get_camera_activity_summary_endpoint(camera_id: str):
    """
    Retrieve comprehensive temporal activity statistics for a camera:
    moving averages (5s, 15s, 30s, 60s), activity trend, continuous movement duration,
    and variability statistics (mean, std, min, max, range).
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    try:
        return motion_analytics_manager.get_camera_activity_summary(valid_cid)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found in registry.")


@api_router.get("/live/analytics/system-summary")
def get_analytics_system_summary():
    """
    Retrieve multi-camera aggregate activity summary across all active surveillance feeds:
    average system energy, active movement count, increasing activity trends, and region totals.
    """
    return motion_analytics_manager.get_system_summary()


@api_router.post("/live/analytics/history/reset")
def reset_activity_history(req: Optional[HistoryResetRequest] = None):
    """
    Reset historical activity metrics for a specific camera or all cameras.
    Does NOT alter or disconnect physical RTSP streams or workers.
    """
    cid = req.camera_id if req else None
    if cid:
        try:
            valid_cid = validate_camera_id(cid)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        try:
            return motion_analytics_manager.reset_history(camera_id=valid_cid)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found in registry.")
    else:
        return motion_analytics_manager.reset_history(camera_id=None)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 12.3.3 – Adaptive Baseline Learning & Anomaly Detection Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@api_router.get("/live/cameras/{camera_id}/baseline")
def get_camera_baseline_endpoint(camera_id: str):
    """
    Returns learned adaptive baseline statistics for an individual camera feed:
    historical average (EMA), median, MAD, std dev, min/max, normal activity range,
    learning status, and confidence score.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    try:
        return motion_analytics_manager.get_camera_baseline(valid_cid)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found in registry.")


@api_router.get("/live/cameras/{camera_id}/anomaly")
def get_camera_anomaly_endpoint(camera_id: str):
    """
    Returns current statistical motion anomaly assessment for a camera:
    current motion energy, baseline stats, Robust Z-Score, anomaly level,
    temporal validation state (transient vs sustained), and natural language explanation.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    try:
        return motion_analytics_manager.get_camera_anomaly(valid_cid)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found in registry.")


@api_router.get("/live/cameras/{camera_id}/anomaly/history")
def get_camera_anomaly_history_endpoint(camera_id: str, limit: int = 100):
    """
    Returns historical anomaly assessment observations for a camera.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    try:
        return motion_analytics_manager.get_camera_anomaly_history(valid_cid, limit=limit)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found in registry.")


@api_router.get("/live/analytics/anomalies")
def get_active_anomalies_endpoint(limit: int = Query(50, ge=1, le=200), active_only: bool = Query(False)):
    """
    Returns active and recently observed statistical anomaly events across all surveillance cameras.
    Includes SQLite-backed recent events by default so short sustained bursts occurring between polls are preserved.
    """
    active = motion_analytics_manager.get_active_anomalies()
    if active_only:
        return {
            "timestamp": datetime.datetime.now().isoformat(),
            "events": active,
        }

    recent = motion_analytics_manager.get_recent_anomalies(limit=limit)
    seen_ids = {e["event_id"] for e in active if e.get("event_id")}
    merged = list(active)
    for evt in recent:
        eid = evt.get("event_id")
        if eid and eid not in seen_ids:
            seen_ids.add(eid)
            merged.append(evt)

    merged.sort(key=lambda x: x.get("start_timestamp", ""), reverse=True)
    return {
        "timestamp": datetime.datetime.now().isoformat(),
        "events": merged[:limit],
    }


@api_router.get("/live/analytics/anomalies/summary")
def get_anomalies_summary_endpoint():
    """
    Returns aggregate multi-camera anomaly statistics across all cameras:
    total analyzed cameras, normal cameras, deviating cameras, sustained deviations count,
    highest deviation camera, and active anomaly events count.
    """
    return motion_analytics_manager.get_anomaly_summary()


@api_router.post("/live/analytics/anomalies/{event_id}/acknowledge")
def acknowledge_anomaly_event_endpoint(event_id: str):
    """
    Acknowledges an active anomaly event.
    """
    if not event_id or len(event_id) > 128:
        raise HTTPException(status_code=400, detail="Invalid event identifier.")
    success = motion_analytics_manager.acknowledge_anomaly_event(event_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Anomaly event '{event_id}' not found.")
    return {"status": "ok", "event_id": event_id, "message": "Event acknowledged successfully."}


@api_router.post("/live/cameras/{camera_id}/baseline/reset")
def reset_camera_baseline_endpoint(camera_id: str):
    """
    Resets the learned statistical baseline and anomaly state for an individual camera.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    try:
        return motion_analytics_manager.reset_camera_baseline(valid_cid)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Camera '{valid_cid}' not found in registry.")


@api_router.post("/live/analytics/baselines/reset")
def reset_all_baselines_endpoint(req: Optional[BaselineResetRequest] = None):
    """
    Resets learned baselines across simulated surveillance feeds.
    By default (simulated_only=True), physical RTSP cameras are untouched.
    """
    simulated_only = req.simulated_only if req else True
    return motion_analytics_manager.reset_all_baselines(simulated_only=simulated_only)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 12.3.4 – Multi-Camera Spatial Correlation & Cross-Camera Activity Tracking
# ─────────────────────────────────────────────────────────────────────────────

@api_router.get("/live/analytics/correlation/summary")
def get_correlation_summary_endpoint():
    """
    Returns aggregate cross-camera correlation statistics:
    active sequences, completed sequences, high correlation count,
    top correlating camera pairs, and monitored topology counts.
    """
    return motion_analytics_manager.get_correlation_summary()


@api_router.get("/live/analytics/correlation/events")
def get_correlation_events_endpoint(
    status: Optional[str] = Query(None, description="Filter by status: POSSIBLE_SEQUENCE, INCOMPLETE_SEQUENCE, COMPLETED_SEQUENCE, EXPIRED_SEQUENCE"),
    limit: int = Query(50, ge=1, le=500),
):
    """
    Returns recent multi-camera correlation events and tracking sequences.
    """
    events = motion_analytics_manager.get_correlation_events(status=status, limit=limit)
    return {
        "timestamp": datetime.datetime.now().isoformat(),
        "total": len(events),
        "events": events,
    }


@api_router.get("/live/analytics/correlation/events/{event_id}")
def get_correlation_event_detail_endpoint(event_id: str):
    """
    Returns detailed sequence information, step-by-step camera hops,
    timing deltas, and score breakdowns for an individual correlation event.
    """
    if not event_id or len(event_id) > 128:
        raise HTTPException(status_code=400, detail="Invalid event identifier.")
    event = motion_analytics_manager.get_correlation_event(event_id)
    if not event:
        raise HTTPException(status_code=404, detail=f"Correlation event '{event_id}' not found.")
    return event


@api_router.get("/live/cameras/{camera_id}/correlations")
def get_camera_correlations_endpoint(
    camera_id: str,
    limit: int = Query(20, ge=1, le=100),
):
    """
    Returns recent correlation sequences involving a specific camera.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {
        "camera_id": valid_cid,
        "timestamp": datetime.datetime.now().isoformat(),
        "correlations": motion_analytics_manager.get_camera_correlations(valid_cid, limit=limit),
    }


@api_router.get("/live/analytics/correlation/topology")
def get_camera_topology_endpoint():
    """
    Returns the operator-defined camera adjacency topology graph,
    including nodes, directed edges, travel time windows, and confidence scores.
    """
    return motion_analytics_manager.get_camera_topology()


@api_router.post("/live/analytics/correlation/topology")
def add_camera_topology_relationship_endpoint(req: TopologyRelationshipCreate):
    """
    Adds or updates a directed spatial relationship between two cameras in the topology.
    """
    try:
        rel = motion_analytics_manager.add_topology_relationship(
            source_camera_id=req.source_camera_id,
            target_camera_id=req.target_camera_id,
            relationship_type=req.relationship_type,
            min_travel_time_seconds=req.min_travel_time_seconds,
            max_travel_time_seconds=req.max_travel_time_seconds,
            confidence=req.confidence,
            bidirectional=req.bidirectional,
            notes=req.notes or "",
        )
        return {"status": "ok", "relationship": rel}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@api_router.put("/live/analytics/correlation/topology/{relationship_id}")
def update_camera_topology_relationship_endpoint(relationship_id: str, req: TopologyRelationshipUpdate):
    """
    Updates parameters (travel time window, confidence, notes) of an existing topology relationship.
    """
    if not relationship_id or len(relationship_id) > 128:
        raise HTTPException(status_code=400, detail="Invalid relationship identifier.")
    updates = {k: v for k, v in (req.model_dump() if hasattr(req, "model_dump") else req.dict()).items() if v is not None}
    try:
        updated = motion_analytics_manager.update_topology_relationship(relationship_id, **updates)
        if not updated:
            raise HTTPException(status_code=404, detail=f"Relationship '{relationship_id}' not found.")
        return {"status": "ok", "relationship": updated}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@api_router.delete("/live/analytics/correlation/topology/{relationship_id}")
def delete_camera_topology_relationship_endpoint(relationship_id: str):
    """
    Removes a directed edge from the camera topology.
    """
    if not relationship_id or len(relationship_id) > 128:
        raise HTTPException(status_code=400, detail="Invalid relationship identifier.")
    success = motion_analytics_manager.delete_topology_relationship(relationship_id)
    if not success:
        raise HTTPException(status_code=404, detail=f"Relationship '{relationship_id}' not found.")
    return {"status": "ok", "relationship_id": relationship_id, "message": "Relationship deleted successfully."}


@api_router.post("/live/analytics/correlation/events/{event_id}/acknowledge")
def acknowledge_correlation_event_endpoint(event_id: str, req: Optional[CorrelationAcknowledgeRequest] = None):
    """
    Allows a human operator to acknowledge a multi-camera activity sequence.
    """
    if not event_id or len(event_id) > 128:
        raise HTTPException(status_code=400, detail="Invalid event identifier.")
    by = req.acknowledged_by if req and req.acknowledged_by else "Operator"
    success = motion_analytics_manager.acknowledge_correlation_event(event_id, acknowledged_by=by)
    if not success:
        raise HTTPException(status_code=404, detail=f"Correlation event '{event_id}' not found.")
    return {"status": "ok", "event_id": event_id, "acknowledged_by": by, "message": "Event acknowledged successfully."}


# ─────────────────────────────────────────────────────────────────────────────
# Stage 12.3.5 – Correlation Validation, Calibration & Operational Reliability
# ─────────────────────────────────────────────────────────────────────────────

@api_router.get("/live/analytics/validation/summary")
def get_validation_summary_endpoint():
    """
    Returns high-level synthetic correlation validation metrics:
    Precision, Recall, F1-Score, False Positive Rate, Average Detection Delay,
    Sequence Completion Rate, and execution metadata.
    """
    return motion_analytics_manager.get_validation_summary()


@api_router.get("/live/analytics/validation/results")
def get_validation_results_endpoint():
    """
    Returns full results of the latest synthetic validation run,
    including detailed per-scenario evaluations (TP/FP/TN/FN) and confusion matrix breakdown.
    """
    return motion_analytics_manager.get_validation_results()


@api_router.get("/live/analytics/validation/history")
def get_validation_history_endpoint(limit: int = Query(20, ge=1, le=100)):
    """
    Returns history of past synthetic validation runs from the SQLite database.
    """
    return {
        "timestamp": datetime.datetime.now().isoformat(),
        "history": motion_analytics_manager.get_validation_history(limit=limit),
    }


@api_router.post("/live/analytics/validation/run")
def run_validation_suite_endpoint(req: Optional[ValidationRunRequest] = None):
    """
    Executes the 8-scenario controlled synthetic validation suite on demand.
    Updates the benchmark performance metrics and persists the run to the database.
    """
    return motion_analytics_manager.run_validation_suite()


@api_router.get("/live/analytics/validation/config")
def get_validation_config_endpoint():
    """
    Returns the current correlation calibration configuration parameters.
    """
    return motion_analytics_manager.get_calibration_config()


@api_router.put("/live/analytics/validation/config")
def update_validation_config_endpoint(req: ValidationConfigUpdate):
    """
    Updates correlation calibration parameters with boundary validation,
    persisting changes to the SQLite database and updating the active engine.
    """
    updates = {k: v for k, v in (req.model_dump() if hasattr(req, "model_dump") else req.dict()).items() if v is not None and k != "updated_by"}
    by = req.updated_by or "Operator"
    try:
        updated = motion_analytics_manager.update_calibration_config(updates=updates, updated_by=by)
        return {"status": "ok", "config": updated}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@api_router.post("/live/analytics/validation/config/reset")
def reset_validation_config_endpoint(req: Optional[ValidationConfigResetRequest] = None):
    """
    Resets correlation calibration parameters back to system factory defaults.
    """
    by = req.updated_by if req and req.updated_by else "Operator"
    reset_cfg = motion_analytics_manager.reset_calibration_config(updated_by=by)
    return {"status": "ok", "message": "Calibration configuration reset to defaults.", "config": reset_cfg}


@api_router.get("/live/analytics/correlation/diagnostics")
def get_correlation_diagnostics_endpoint(
    source_id: Optional[str] = Query(None, description="Optional source camera ID filter"),
    target_id: Optional[str] = Query(None, description="Optional target camera ID filter"),
):
    """
    Evaluates and returns diagnostic explanations for pair-wise camera activity transitions,
    identifying root causes for false correlation rejections.
    """
    if source_id:
        try:
            source_id = validate_camera_id(source_id)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
    if target_id:
        try:
            target_id = validate_camera_id(target_id)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
    return motion_analytics_manager.get_correlation_diagnostics(source_id=source_id, target_id=target_id)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 12.3.6: Environmental Robustness & Operational Reliability Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@api_router.get("/live/analytics/robustness/summary")
def get_robustness_summary_endpoint():
    """
    Returns the latest environmental robustness evaluation summary,
    including overall pass/fail status, false motion/anomaly rates,
    recovery times, latency, and scientific disclaimer.
    """
    return motion_analytics_manager.get_robustness_summary()


@api_router.get("/live/analytics/robustness/scenarios")
def get_robustness_scenarios_endpoint():
    """
    Returns specifications and parameters for all 10 environmental perturbation scenarios.
    """
    return {
        "timestamp": datetime.datetime.now().isoformat(),
        "total_scenarios": 10,
        "scenarios": motion_analytics_manager.get_robustness_scenarios(),
    }


@api_router.get("/live/analytics/robustness/history")
def get_robustness_history_endpoint(limit: int = Query(10, ge=1, le=50)):
    """
    Returns historical environmental robustness evaluation runs persisted in SQLite.
    """
    return {
        "timestamp": datetime.datetime.now().isoformat(),
        "limit": limit,
        "history": motion_analytics_manager.get_robustness_history(limit=limit),
    }


@api_router.post("/live/analytics/robustness/run")
def run_robustness_suite_endpoint(req: Optional[RobustnessRunRequest] = None):
    """
    Executes the 10-scenario environmental robustness evaluation suite on demand.
    Computes baseline adaptation durations, recovery latencies, and updates SQLite run history.
    """
    intensity = req.intensity if req and req.intensity is not None else 0.5
    seed = req.seed if req and req.seed is not None else 42
    return motion_analytics_manager.run_robustness_suite(intensity=intensity, seed=seed)


@api_router.get("/live/analytics/robustness/diagnostics")
def get_environmental_diagnostics_endpoint(
    camera_id: Optional[str] = Query(None, description="Optional camera ID filter"),
):
    """
    Evaluates real-time environmental condition indicators (e.g., lighting disturbance,
    camera vibration, low light, frame delivery delay) for active camera feeds.
    """
    if camera_id:
        try:
            camera_id = validate_camera_id(camera_id)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
    return motion_analytics_manager.get_environmental_diagnostics(camera_id=camera_id)


@api_router.get("/live/analytics/robustness/camera-health")
def get_standardized_camera_health_endpoint():
    """
    Returns standardized operational health classification for all registered cameras:
    HEALTHY, DEGRADED, STALLED, RECONNECTING, DISCONNECTED.
    """
    return motion_analytics_manager.get_standardized_camera_health()


@api_router.get("/live/analytics/robustness/config")
def get_robustness_config_endpoint():
    """
    Returns current environmental robustness evaluation configuration parameters.
    """
    return motion_analytics_manager.get_robustness_config()


@api_router.put("/live/analytics/robustness/config")
def update_robustness_config_endpoint(req: RobustnessConfigUpdate):
    """
    Updates environmental robustness configuration settings.
    """
    updates = {k: v for k, v in (req.model_dump() if hasattr(req, "model_dump") else req.dict()).items() if v is not None}
    return motion_analytics_manager.update_robustness_config(updates=updates)


# ─────────────────────────────────────────────────────────────────────────────
# Stage 12.3.7: ROI Intelligence & Spatial Motion Filtering Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@api_router.get("/live/cameras/{camera_id}/rois")
def list_camera_rois_endpoint(camera_id: str, enabled_only: bool = Query(False)):
    """
    Retrieve all configured Regions of Interest (ROIs) for a camera.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    rois = motion_analytics_manager.list_camera_rois(valid_cid, enabled_only=enabled_only)
    return {
        "camera_id": valid_cid,
        "count": len(rois),
        "rois": rois,
    }


@api_router.post("/live/cameras/{camera_id}/rois", status_code=201)
def create_camera_roi_endpoint(camera_id: str, req: ROICreateRequest):
    """
    Create a new spatial ROI on a camera feed.
    Enforces normalized geometry [0.0, 1.0], minimum 3 vertices, non-self-intersection,
    and non-duplicate region names.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    try:
        roi = motion_analytics_manager.create_camera_roi(
            camera_id=valid_cid,
            name=req.name,
            polygon=req.polygon,
            region_type=req.region_type or "MONITORED",
            sensitivity=req.sensitivity if req.sensitivity is not None else 1.0,
            enabled=req.enabled if req.enabled is not None else True,
        )
        return roi
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create ROI: {e}")


@api_router.get("/live/cameras/{camera_id}/rois/analytics")
def get_camera_roi_analytics_endpoint(camera_id: str):
    """
    Retrieve real-time independent quantitative motion analytics for each configured ROI.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    analytics = motion_analytics_manager.get_camera_roi_analytics(valid_cid)
    return {
        "camera_id": valid_cid,
        "timestamp": datetime.datetime.now().isoformat(),
        "total_rois": len(analytics),
        "rois": analytics,
    }


@api_router.post("/live/cameras/{camera_id}/rois/preview")
def generate_roi_preview_endpoint(camera_id: str, req: Optional[ROIPreviewRequest] = None):
    """
    Generate a preview frame with ROI overlay for real-time visual feedback during editing.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    test_poly = req.test_polygon if req and req.test_polygon else None
    rtype = req.region_type if req and req.region_type else "MONITORED"
    rname = req.name if req and req.name else "Preview Region"

    try:
        jpeg_bytes = motion_analytics_manager.generate_roi_preview(
            camera_id=valid_cid,
            test_polygon=test_poly,
            region_type=rtype,
            name=rname,
        )
        if not jpeg_bytes:
            raise HTTPException(status_code=500, detail="Could not render preview frame.")
        return Response(content=jpeg_bytes, media_type="image/jpeg")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Preview rendering failed: {e}")


@api_router.get("/live/cameras/{camera_id}/rois/{roi_id}")
def get_camera_roi_endpoint(camera_id: str, roi_id: str):
    """
    Retrieve details and polygon definition of a specific ROI.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    roi = motion_analytics_manager.get_camera_roi(valid_cid, roi_id)
    if not roi:
        raise HTTPException(status_code=404, detail=f"ROI '{roi_id}' not found for camera '{valid_cid}'.")
    return roi


@api_router.put("/live/cameras/{camera_id}/rois/{roi_id}")
def update_camera_roi_endpoint(camera_id: str, roi_id: str, req: ROIUpdateRequest):
    """
    Update parameters or polygon coordinates of an existing ROI.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    updates = {k: v for k, v in (req.model_dump() if hasattr(req, "model_dump") else req.dict()).items() if v is not None}
    if not updates:
        raise HTTPException(status_code=400, detail="No fields provided to update.")

    try:
        updated = motion_analytics_manager.update_camera_roi(valid_cid, roi_id, updates)
        return updated
    except KeyError:
        raise HTTPException(status_code=404, detail=f"ROI '{roi_id}' not found.")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to update ROI: {e}")


@api_router.delete("/live/cameras/{camera_id}/rois/{roi_id}")
def delete_camera_roi_endpoint(camera_id: str, roi_id: str):
    """
    Delete a configured ROI and invalidate spatial cache.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    ok = motion_analytics_manager.delete_camera_roi(valid_cid, roi_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"ROI '{roi_id}' not found.")
    return {
        "deleted": True,
        "roi_id": roi_id,
        "camera_id": valid_cid,
        "message": f"ROI '{roi_id}' successfully removed.",
    }


@api_router.post("/live/cameras/{camera_id}/rois/{roi_id}/enable")
def enable_camera_roi_endpoint(camera_id: str, roi_id: str):
    """
    Enable a previously disabled ROI.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    try:
        return motion_analytics_manager.set_camera_roi_enabled(valid_cid, roi_id, True)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"ROI '{roi_id}' not found.")


@api_router.post("/live/cameras/{camera_id}/rois/{roi_id}/disable")
def disable_camera_roi_endpoint(camera_id: str, roi_id: str):
    """
    Disable an active ROI without deleting its polygon definition.
    """
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    try:
        return motion_analytics_manager.set_camera_roi_enabled(valid_cid, roi_id, False)
    except KeyError:
        raise HTTPException(status_code=404, detail=f"ROI '{roi_id}' not found.")


# ─────────────────────────────────────────────────────────────────────────────
# Stage 12.3.8: ROI-Aware Anomaly Intelligence & Spatial Event Localization Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@api_router.get("/live/cameras/{camera_id}/rois/{roi_id}/baseline")
def get_roi_baseline_endpoint(camera_id: str, roi_id: str):
    """Retrieve real-time independent statistical baseline for a specific ROI."""
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    bl = motion_analytics_manager.get_roi_baseline(valid_cid, roi_id)
    if bl is None:
        raise HTTPException(status_code=404, detail=f"ROI '{roi_id}' on camera '{valid_cid}' not found or uninitialized.")
    return bl


@api_router.post("/live/cameras/{camera_id}/rois/{roi_id}/baseline/reset")
def reset_roi_baseline_endpoint(camera_id: str, roi_id: str, req: Optional[ROIBaselineResetRequest] = None):
    """Controlled baseline reset for an individual ROI."""
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    ok = motion_analytics_manager.reset_roi_baseline(valid_cid, roi_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"ROI '{roi_id}' on camera '{valid_cid}' not found.")
    return {
        "camera_id": valid_cid,
        "roi_id": roi_id,
        "status": "reset",
        "reason": req.reset_reason if req else "Operator requested baseline recalibration",
        "timestamp": datetime.datetime.now().isoformat(),
    }


@api_router.get("/live/cameras/{camera_id}/rois/{roi_id}/anomaly")
def get_roi_anomaly_endpoint(camera_id: str, roi_id: str):
    """Retrieve latest statistical anomaly evaluation for a specific ROI."""
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    assessment = motion_analytics_manager.get_roi_anomaly(valid_cid, roi_id)
    if assessment is None:
        raise HTTPException(status_code=404, detail=f"ROI '{roi_id}' on camera '{valid_cid}' not found.")
    return assessment


@api_router.get("/live/cameras/{camera_id}/rois/{roi_id}/anomaly/history")
def get_roi_anomaly_history_endpoint(camera_id: str, roi_id: str, limit: int = Query(50, ge=1, le=200)):
    """Retrieve recent anomaly assessment history for a specific ROI."""
    try:
        valid_cid = validate_camera_id(camera_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    history = motion_analytics_manager.get_roi_anomaly_history(valid_cid, roi_id, limit=limit)
    return {
        "camera_id": valid_cid,
        "roi_id": roi_id,
        "total_records": len(history),
        "history": history,
    }


@api_router.get("/live/analytics/roi-anomalies/summary")
def get_roi_anomalies_summary_endpoint():
    """Retrieve aggregate summary of ROI anomaly evaluations and events across the entire system."""
    return motion_analytics_manager.get_roi_anomalies_summary()


@api_router.get("/live/analytics/roi-anomalies/cameras-overview")
def get_roi_cameras_overview_endpoint():
    """
    Stage 12.3.9: Consolidated batch endpoint returning all active camera ROI states,
    baselines, and anomaly assessments in a single lightweight payload.
    Replaces N*M sequential polling roundtrips from the frontend.
    """
    return motion_analytics_manager.get_roi_cameras_overview()


@api_router.get("/live/diagnostics/performance")
@api_router.get("/live/analytics/diagnostics/performance")
def get_system_performance_diagnostics_endpoint():
    """
    Stage 12.3.9: Consolidated end-to-end performance and operational reliability diagnostics.
    Returns system processing FPS, pipeline latency percentiles, memory RSS, CPU utilization,
    frame drop metrics, and database status.
    All sensitive stream credentials are strictly excluded.
    """
    return motion_analytics_manager.get_performance_diagnostics()


@api_router.get("/live/analytics/roi-anomalies/events")
def get_roi_anomaly_events_endpoint(
    status: Optional[str] = Query(None),
    region_type: Optional[str] = Query(None),
    camera_id: Optional[str] = Query(None),
    roi_id: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
):
    """Retrieve recent persistent localized ROI anomaly events with optional filters."""
    evts = motion_analytics_manager.get_roi_anomaly_events(
        status=status,
        region_type=region_type,
        camera_id=camera_id,
        roi_id=roi_id,
        limit=limit,
    )
    return {
        "total": len(evts),
        "events": evts,
    }


@api_router.get("/live/analytics/roi-anomalies/events/{event_id}")
def get_roi_anomaly_event_by_id_endpoint(event_id: str):
    """Retrieve detailed information for a specific ROI anomaly event."""
    evt = motion_analytics_manager.get_roi_anomaly_event(event_id)
    if not evt:
        raise HTTPException(status_code=404, detail=f"ROI anomaly event '{event_id}' not found.")
    return evt


@api_router.post("/live/analytics/roi-anomalies/events/{event_id}/acknowledge")
def acknowledge_roi_anomaly_event_endpoint(event_id: str, req: Optional[ROIEventAcknowledgeRequest] = None):
    """Acknowledge an active or recovered ROI anomaly event."""
    by = req.acknowledged_by if req and req.acknowledged_by else "operator"
    note = req.note if req and req.note else "Reviewed and acknowledged by operator"
    updated = motion_analytics_manager.acknowledge_roi_anomaly_event(
        event_id=event_id,
        acknowledged_by=by,
        note=note,
    )
    if not updated:
        raise HTTPException(status_code=404, detail=f"ROI anomaly event '{event_id}' not found.")
    return updated


@api_router.get("/live/analytics/roi-correlation/summary")
def get_roi_correlation_summary_endpoint():
    """Aggregate summary of cross-camera correlations involving localized spatial ROIs."""
    return motion_analytics_manager.get_roi_correlation_summary()


@api_router.get("/live/analytics/roi-correlation/events")
def get_roi_correlation_events_endpoint(limit: int = Query(50, ge=1, le=200)):
    """List recent multi-camera correlations with spatial ROI annotations."""
    evts = motion_analytics_manager.get_roi_correlation_events(limit=limit)
    return {
        "total": len(evts),
        "events": evts,
    }


@api_router.post("/live/analytics/roi-anomalies/validation/run")
def run_roi_validation_suite_endpoint(req: Optional[ROIValidationRunRequest] = None):
    """Execute the 10-scenario synthetic ROI validation suite."""
    seed = req.seed if req and req.seed else 42
    return motion_analytics_manager.run_roi_validation_suite(seed=seed)






# ─────────────────────────────────────────────────────────────────────────────
# Router Inclusion & Static Files Serving
# ─────────────────────────────────────────────────────────────────────────────

# Mount API routes with and without /api prefix
app.include_router(api_router, prefix="/api")
app.include_router(api_router)

# Mount frontend web app at root
web_dir = ROOT / "web"
web_dir.mkdir(parents=True, exist_ok=True)
app.mount("/", StaticFiles(directory=str(web_dir), html=True), name="web")


