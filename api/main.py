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
  - POST /reviews                    : Record reviewer action (relevant, irrelevant, flag_unusual, rename) in SQLite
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
import pathlib
import sqlite3
import time
from typing import Any, Optional
import uuid

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering

from api.analyzer import AnalysisEngine, OUTPUTS_DIR
from api.live_monitor import LiveMonitor, ALERTS_DIR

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
    description="SIH26187 Stage 6 – FastAPI Backend for Unsupervised CCTV Grouping",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────────────────────
# SQLite Database Setup
# ─────────────────────────────────────────────────────────────────────────────

def init_db() -> None:
    """Initialize SQLite database for reviewer actions."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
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

# Trigger initialization immediately on import
startup_event()


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic Schemas
# ─────────────────────────────────────────────────────────────────────────────

class ReviewActionRequest(BaseModel):
    group_id: int
    action: str = Field(..., description="'relevant', 'irrelevant', 'flag_unusual', or 'rename'")
    custom_name: Optional[str] = None
    notes: Optional[str] = None


class SplitGroupRequest(BaseModel):
    n_subgroups: int = Field(2, ge=2, le=4, description="Number of subgroups (2 to 4)")


# ─────────────────────────────────────────────────────────────────────────────
# API Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "status": "online",
        "project": "SIH26187 - Border Surveillance Scene Structure Discovery",
        "version": "1.0.0",
        "docs_url": "/docs",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model": state.model_bundle.get("config_id", "A_kmeans_k10") if hasattr(state, "model_bundle") else "unloaded",
    }


@app.get("/groups")
def get_groups():
    """
    List all discovered activity groups (reviewer view).
    IMPORTANT: Purity-free display — ground-truth labels are excluded from this endpoint.
    """
    if state.cluster_profiles.empty:
        raise HTTPException(status_code=404, detail="Cluster profiles not available.")

    # Fetch custom renames from reviews DB
    renames = {}
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT group_id, custom_name FROM reviews WHERE action = 'rename' ORDER BY id ASC")
        for gid, name in cursor.fetchall():
            if name:
                renames[gid] = name

    results = []
    for _, row in state.cluster_profiles.iterrows():
        gid = int(row["cluster_id"])
        rep_sid = str(row["representative_segment_id"])
        meta = state.segments_df.loc[rep_sid]
        vid_meta = state.manifest_df.loc[meta["video_id"]]
        fps = float(vid_meta["fps"])

        results.append({
            "group_id": gid,
            "display_name": renames.get(gid, f"Activity Group {gid:02d}"),
            "size": int(row["size"]),
            "pct_of_dataset": float(row["pct_of_dataset"]),
            "n_source_videos": int(row["n_source_videos"]),
            "is_broad_group": bool(row["is_broad_group"]),
            "mean_distance": float(row["mean_distance"]),
            "representative": {
                "segment_id": rep_sid,
                "video_id": meta["video_id"],
                "start_frame": int(meta["start_frame"]),
                "end_frame": int(meta["end_frame"]),
                "start_sec": round(int(meta["start_frame"]) / fps, 2),
                "end_sec": round(int(meta["end_frame"]) / fps, 2),
                "fps": fps,
            }
        })
    return {"total_groups": len(results), "groups": results}


@app.get("/groups/{group_id}/representative")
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

    norm_thresh = state.model_bundle.get("normal_distance_95th_test", 31.3459)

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


@app.get("/groups/{group_id}/members")
def get_group_members(group_id: int):
    """Fetch all segment members belonging to a group."""
    if not hasattr(state, "test_predictions"):
        raise HTTPException(status_code=500, detail="Test features not initialized.")

    mask = (state.test_predictions == group_id)
    member_sids = state.test_segment_ids[mask]
    member_dists = state.test_distances[mask]

    norm_thresh = state.model_bundle.get("normal_distance_95th_test", 31.3459)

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
            "is_unusual": bool(dist > norm_thresh),
        })

    return {
        "group_id": group_id,
        "total_members": len(members),
        "members": members,
    }


@app.post("/groups/{group_id}/split")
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


@app.post("/reviews")
def create_review_action(req: ReviewActionRequest):
    """Record reviewer action in SQLite database."""
    timestamp = datetime.datetime.now().isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            INSERT INTO reviews (group_id, action, custom_name, notes, timestamp)
            VALUES (?, ?, ?, ?, ?)
        """, (req.group_id, req.action, req.custom_name, req.notes, timestamp))
        conn.commit()
    return {"status": "success", "recorded_action": req.dict(), "timestamp": timestamp}


@app.get("/reviews")
def get_reviews():
    """Retrieve all recorded reviewer actions."""
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute("SELECT id, group_id, action, custom_name, notes, timestamp FROM reviews ORDER BY id DESC")
        rows = [dict(r) for r in cursor.fetchall()]
    return {"total_reviews": len(rows), "reviews": rows}


@app.get("/metrics")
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

    return {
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
            "review_reduction_pct": hm.get("review_reduction_pct", 98.35),
            "kmeans_10seeds_purity": f"{hm.get('seeds_10_purity_mean', 0.5357)} ± {hm.get('seeds_10_purity_std', 0.0289)}",
            "kmeans_10seeds_ari": f"{hm.get('seeds_10_ari_mean', 0.1808)} ± {hm.get('seeds_10_ari_std', 0.0246)}",
            "anomaly_only_purity": hm.get("anomaly_only_purity", 0.5425),
            "anomaly_only_ari": hm.get("anomaly_only_ari", 0.1465),
        },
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
        },
        "limitations": [
            "Label noise lowers the metrics: video-level labels mean non-event segments inherit category, capping purity and ARI.",
            "Scene appearance may raise the metrics: CLIP features may group by static background or room lighting.",
            "Flow's gain is not statistically established: paired bootstrap CI includes 0.",
            "Assault and Arrest are weakly separated due to visual similarities in close physical human scuffles.",
            "Motion alerts are an automated clip recording aid, not an automated incident detector.",
        ],
    }


@app.get("/videos/{video_id}/stream")
def stream_video(video_id: str):
    """Serve local mp4 video file."""
    if video_id not in state.manifest_df.index:
        raise HTTPException(status_code=404, detail="Video not found.")
    video_path = pathlib.Path(state.manifest_df.loc[video_id, "path"])
    if not video_path.exists():
        raise HTTPException(status_code=404, detail=f"Video file missing on disk: {video_path}")
    return FileResponse(video_path, media_type="video/mp4")


@app.post("/analyze")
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
        saved_filename = f"{upload_id}_{file.filename}"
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


@app.get("/outputs/{upload_id}/{file_path:path}")
def serve_output_file(upload_id: str, file_path: str):
    """
    Serve generated analysis artifacts (clips, key frames, JSON summaries).
    """
    full_path = (OUTPUTS_DIR / upload_id / file_path).resolve()
    if not str(full_path).startswith(str(OUTPUTS_DIR.resolve())):
        raise HTTPException(status_code=403, detail="Forbidden file path access.")
    if not full_path.exists():
        raise HTTPException(status_code=404, detail="File not found.")

    ext = full_path.suffix.lower()
    media_types = {
        ".mp4": "video/mp4",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".json": "application/json",
    }
    media_type = media_types.get(ext, "application/octet-stream")
    return FileResponse(full_path, media_type=media_type)


@app.get("/analyses")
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

@app.get("/alerts")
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


@app.post("/alerts/{alert_id}/acknowledge")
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


@app.post("/live/start")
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


@app.post("/live/stop")
def stop_live_monitor():
    """Stop the running live monitor."""
    monitor = get_live_monitor()
    monitor.stop()
    return {"status": "stopped"}


@app.get("/live/status")
def get_live_status():
    """Get live monitor telemetry, buffer duration, scoring latency, and alerts."""
    monitor = get_live_monitor()
    return monitor.get_status()


@app.get("/live/feed")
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


@app.websocket("/ws/live")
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


