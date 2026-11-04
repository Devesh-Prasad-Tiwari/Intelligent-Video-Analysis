"""
ui/app.py
=========
Stage 7 – Streamlit Border Surveillance Scene Reviewer UI
SIH26187 — Ministry of Home Affairs

Features:
  - Reviewer View (Purity-Free):
      * One representative clip per activity group with video player & playback bounds.
      * Group size, percentage of total footage, source video count, and intra-cluster spread.
      * Interactive reviewer actions: Mark Relevant, Mark Irrelevant, Flag Unusual, Rename Group.
      * Actions and notes persisted directly to SQLite database (data/reviews.db).
      * "Split this group" feature for broad groups (re-clustering into 2-4 subgroups with Ward linkage).
      * Interactive UMAP 2D feature projection map.
  - Scientific Metrics & Limitations Page:
      * Ground truth labels rendered ONLY here (never in review screens).
      * Matched-k benchmark comparison table (Baseline, Random, Embeddings, Motion, Combined).
      * Statistical error bars (10 KMeans seeds & 95% bootstrap CI over test videos).
      * Paired bootstrap comparison (Combined vs Embeddings alone).
      * Confusion matrix (cluster vs label) & per-class precision/recall.
      * Anomaly-only evaluation (Normal excluded).
      * Unusualness validation (AUROC, distance distributions, and recalibrated thresholds).
      * Embedded evaluation plots and limitations note.

Run with:
    streamlit run ui/app.py
"""

from __future__ import annotations

import datetime
import pathlib
import sqlite3
import sys

# Ensure project root is in sys.path when running via 'streamlit run ui/app.py'
ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import json
import numpy as np
import pandas as pd
import requests
import streamlit as st
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering

from api.analyzer import AnalysisEngine, OUTPUTS_DIR

# Page Configuration
st.set_page_config(
    page_title="Border Surveillance Discovery | SIH26187",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for polished interface
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e3a8a;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4b5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #f8fafc;
        border-radius: 8px;
        padding: 16px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .broad-badge {
        background-color: #fef3c7;
        color: #92400e;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .clean-badge {
        background-color: #dbeafe;
        color: #1e40af;
        padding: 4px 10px;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
DB_PATH = DATA_DIR / "reviews.db"


# ─────────────────────────────────────────────────────────────────────────────
# Database Helpers
# ─────────────────────────────────────────────────────────────────────────────

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def load_reviews():
    if not DB_PATH.exists():
        return {}
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT group_id, action, custom_name, notes, timestamp FROM reviews ORDER BY id DESC")
        rows = cursor.fetchall()
    
    # Latest review per group
    latest = {}
    for r in rows:
        gid = r["group_id"]
        if gid not in latest:
            latest[gid] = dict(r)
    return latest

def save_review(group_id: int, action: str, custom_name: str | None = None, notes: str | None = None):
    timestamp = datetime.datetime.now().isoformat()
    with get_db_connection() as conn:
        conn.execute("""
            INSERT INTO reviews (group_id, action, custom_name, notes, timestamp)
            VALUES (?, ?, ?, ?, ?)
        """, (group_id, action, custom_name, notes, timestamp))
        conn.commit()

def load_live_alerts(limit: int = 50):
    if not DB_PATH.exists():
        return []
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,))
        return [dict(r) for r in cursor.fetchall()]

def acknowledge_live_alert(alert_id: int):
    now_str = datetime.datetime.now().isoformat()
    with get_db_connection() as conn:
        conn.execute("UPDATE alerts SET acknowledged = 1, acknowledged_at = ? WHERE id = ?", (now_str, alert_id))
        conn.commit()


# ─────────────────────────────────────────────────────────────────────────────
# Data Caching
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data
def load_app_data():
    manifest_df = pd.read_csv(DATA_DIR / "manifest.csv").set_index("video_id")
    segments_df = pd.read_csv(DATA_DIR / "segments.csv").set_index("segment_id")
    profiles_df = pd.read_csv(DATA_DIR / "cluster_profiles.csv")
    umap_df = pd.read_csv(DATA_DIR / "umap_2d.csv") if (DATA_DIR / "umap_2d.csv").exists() else pd.DataFrame()
    bundle = joblib.load(MODELS_DIR / "v1e" / "model_bundle.joblib") if (MODELS_DIR / "v1e" / "model_bundle.joblib").exists() else joblib.load(MODELS_DIR / "chosen_model.joblib")
    return manifest_df, segments_df, profiles_df, umap_df, bundle


try:
    manifest_df, segments_df, profiles_df, umap_df, model_bundle = load_app_data()
except Exception as e:
    st.error(f"Error loading system assets: {e}")
    st.stop()


# ─────────────────────────────────────────────────────────────────────────────
# Top Navigation & Header
# ─────────────────────────────────────────────────────────────────────────────

st.markdown('<div class="main-header">🛡️ Surveillance Scene Structure Discovery</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">SIH26187 | Ministry of Home Affairs — Unsupervised CCTV Activity Grouping & Review System</div>', unsafe_allow_html=True)

nav_tabs = st.tabs([
    "📹 Motion-Triggered Clip Recorder",
    "🚀 Upload & Video Analysis",
    "📁 Activity Groups Review",
    "🗺️ UMAP Feature Map",
    "📊 System Metrics & Validation",
])


# ─────────────────────────────────────────────────────────────────────────────
# TAB 0: MOTION-TRIGGERED CLIP RECORDER (SURVEILLANCE INGESTION & MOTION ALERTS)
# ─────────────────────────────────────────────────────────────────────────────

with nav_tabs[0]:
    st.subheader("📹 Motion-Triggered Clip Recorder")
    st.caption(
        "Continuous video ingestion (RTSP stream, Live Webcam, or 1x Real-Time Simulation). "
        "Maintains a rolling 30s ring buffer, scores the latest 8s window every 4s, and evaluates motion energy vs. "
        "a rolling 10-minute camera baseline (2-minute warm-up). Triggers a motion alert when motion z-score exceeds the threshold "
        "for 2 consecutive windows (with 60s cooldown). On motion alert: saves +-10s MP4 clips (H.264, yuv420p, faststart) and thumbnails to outputs/alerts/, "
        "logs to SQLite (data/reviews.db), pushes WebSocket pop-ups, and sends Telegram alerts."
    )

    # Mandatory Policy Notice
    st.info(
        "🛡️ **Notice:** Motion alerts mean unusually high motion compared with this camera's recent baseline. "
        "They are not validated detections of incidents."
    )

    # 1. Camera / Stream Controls
    c_ctrl1, c_ctrl2 = st.columns([1.2, 1])

    with c_ctrl1:
        source_mode = st.radio(
            "Select Video Ingestion Source:",
            ["Sample Video (1x Real-Time Playback Demo)", "Live Webcam (Device 0)", "RTSP / IP Camera Stream URL"],
            horizontal=True,
            key="live_src_mode",
        )

        selected_source = ""
        if source_mode == "Live Webcam (Device 0)":
            selected_source = "0"
            st.caption("Ingesting from local hardware webcam (index 0).")
        elif source_mode == "RTSP / IP Camera Stream URL":
            selected_source = st.text_input("Enter RTSP Stream URL:", value="rtsp://127.0.0.1:8554/live.sdp", key="live_rtsp_url")
        else:
            test_vids = manifest_df[manifest_df["split"] == "test"].copy()
            demo_choices = [
                (row["path"], f"{vid} — {pathlib.Path(row['path']).name} ({row['total_frames']} frames)")
                for vid, row in test_vids.iterrows()
            ]
            sel_demo_path = st.selectbox(
                "Choose Demo Surveillance Video (played in real time):",
                options=[c[0] for c in demo_choices],
                format_func=lambda p: next(c[1] for c in demo_choices if c[0] == p),
                key="live_demo_vid",
            )
            selected_source = sel_demo_path

    with c_ctrl2:
        camera_id_input = st.text_input("Camera Identifier:", value="CAM_BORDER_01", key="live_cam_id")

        # Threshold slider & parameters
        with st.expander("⚙️ Configure Activity Alert Thresholds", expanded=False):
            live_motion_thr = st.slider("Activity Alert Threshold (Motion Z-Score)", min_value=1.0, max_value=5.0, value=2.5, step=0.1, key="live_z_thr_slider")
            live_cd_sec = st.slider("Alert Cooldown Window (seconds)", min_value=10.0, max_value=120.0, value=60.0, step=5.0, key="live_cd_slider")

    # Start / Stop Buttons
    b_col1, b_col2, b_col3 = st.columns([1, 1, 2])
    with b_col1:
        if st.button("▶️ Start Live Monitoring", type="primary", use_container_width=True, key="btn_start_live"):
            try:
                res = requests.post(
                    "http://127.0.0.1:8000/live/start",
                    params={
                        "source": selected_source,
                        "camera_id": camera_id_input,
                        "motion_z_threshold": live_motion_thr,
                        "cooldown_sec": live_cd_sec,
                    },
                    timeout=5,
                )
                if res.status_code == 200:
                    st.success(f"Started Live Monitor on {camera_id_input}!")
                    st.rerun()
                else:
                    st.error(f"Failed to start monitor: {res.text}")
            except Exception as ex:
                st.error(f"API connection error: {ex}")

    with b_col2:
        if st.button("⏹️ Stop Monitoring", use_container_width=True, key="btn_stop_live"):
            try:
                res = requests.post("http://127.0.0.1:8000/live/stop", timeout=5)
                if res.status_code == 200:
                    st.warning("Live Monitor stopped.")
                    st.rerun()
                else:
                    st.error(f"Failed to stop monitor: {res.text}")
            except Exception as ex:
                st.error(f"API connection error: {ex}")

    with b_col3:
        if st.button("🔄 Force Refresh Telemetry", use_container_width=True, key="btn_refresh_live"):
            st.rerun()

    st.markdown("---")

    # 2. Live Telemetry & Dashboard Fragment
    @st.fragment(run_every="2s")
    def render_live_telemetry_fragment():
        # Fetch status from API
        api_status = {}
        try:
            r = requests.get("http://127.0.0.1:8000/live/status", timeout=1.5)
            if r.status_code == 200:
                api_status = r.json()
        except Exception:
            pass

        is_running = api_status.get("is_running", False)
        cam_id = api_status.get("camera_id") or camera_id_input or "CAM_BORDER_01"

        # Check for unacknowledged alerts to show top pop-up notification
        unack_alerts = [a for a in load_live_alerts(10) if not a["acknowledged"]]
        if unack_alerts:
            latest_unack = unack_alerts[0]
            st.error(
                f"🚨 **LIVE ACTIVITY ALERT DETECTED!** Camera: `{latest_unack['camera_id']}` | "
                f"Time: `{latest_unack['timestamp']}` | Discovered Group: **Group {latest_unack['group_id']:02d}** | "
                f"Activity score (z): `{latest_unack['score']:.2f}`\n\n"
                f"**Alert reason:** {latest_unack['reason']}"
            )

        # Top KPI telemetry row
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Monitor State", "🟢 ACTIVE" if is_running else "⚪ IDLE")
        m2.metric("Stream FPS", f"{api_status.get('fps', 30.0):.1f} fps")
        m3.metric("30s Ring Buffer", f"{api_status.get('buffer_seconds', 0.0):.1f} s", f"{api_status.get('buffer_frames', 0)} frames")
        m4.metric("Discovered Group", f"Group {api_status.get('latest_group', 0):02d}")
        m5.metric("Activity score", f"{api_status.get('latest_score', 0.0):.2f}", f"Threshold: {api_status.get('motion_z_threshold', 2.5):.1f}")
        
        consec = api_status.get("consecutive_alert_count", 0)
        cooldown_rem = api_status.get("cooldown_remaining_sec", 0.0)
        in_warmup = api_status.get("in_warmup", False)
        if cooldown_rem > 0:
            m6.metric("Cooldown", f"ACTIVE ({cooldown_rem:.0f}s)", "Alerts Suppressed")
        elif in_warmup:
            m6.metric("Baseline", "Calibrating", "Warm-up (2 min)")
        else:
            m6.metric("Consecutive Alerts", f"{consec} / 2 windows", "Alert at 2" if consec > 0 else "Normal")

        # Second telemetry row: Latency & Adaptive Stride
        st.markdown("##### ⏱️ Per-Window Inference Latency & Adaptive Pacing")
        lat_c1, lat_c2, lat_c3, lat_c4 = st.columns(4)

        measured_lat = api_status.get("last_latency_sec", 0.0)
        curr_stride = api_status.get("current_stride_sec", 4.0)
        curr_frames = api_status.get("current_frames", 8)
        adaptation_msg = api_status.get("last_adaptation")

        lat_c1.metric("Measured Window Latency", f"{measured_lat:.3f} s", f"Budget: {curr_stride:.1f} s")
        lat_c2.metric("Current Stride", f"{curr_stride:.1f} s", "Target: 4.0 s")
        lat_c3.metric("Sampled Frames", f"{curr_frames} frames", "Default: 8 frames")
        
        if measured_lat > curr_stride:
            lat_c4.warning(f"⚠️ Latency ({measured_lat:.2f}s) exceeded {curr_stride:.1f}s stride! Frame count reduced or stride lengthened.")
        elif adaptation_msg:
            lat_c4.info(f"🔄 Active Adaptation: {adaptation_msg}")
        else:
            lat_c4.success("✅ Real-Time Nominal: Latency comfortably within 4.0s budget.")

        # Live Feed & Camera Status
        st.markdown("##### 📹 Live Video Feed")
        feed_c1, feed_c2 = st.columns([1.6, 1])

        with feed_c1:
            if is_running:
                # Embedded live stream image pointing to FastAPI MJPEG feed
                st.markdown(
                    f'<div style="text-align: center; background-color: #000; border-radius: 8px; padding: 4px; border: 2px solid #ef4444;">'
                    f'<img src="http://127.0.0.1:8000/live/feed" width="100%" style="border-radius: 6px; max-height: 440px; object-fit: contain;" />'
                    f'<div style="color: #ef4444; font-weight: bold; padding: 4px; font-size: 0.85rem;">🔴 LIVE INGESTION | CAMERA: {cam_id}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div style="background-color: #1e293b; color: #94a3b8; border-radius: 8px; padding: 60px 20px; text-align: center; border: 2px dashed #475569;">'
                    '<h3>📹 Surveillance Feed Ingestion Idle</h3>'
                    '<p>Select a video source above and click <b>▶️ Start Live Monitoring</b> to activate the 30s ring buffer and 4s scoring stride.</p>'
                    '</div>',
                    unsafe_allow_html=True,
                )

        with feed_c2:
            st.markdown("###### Status Line & Operational State")
            st.markdown(f"""
            - **Camera**: `{cam_id}`
            - **Source**: `{pathlib.Path(str(api_status.get('source', ''))).name or 'None'}`
            - **Ring Buffer Duration**: `{api_status.get('buffer_seconds', 0.0):.1f} s` / `30.0 s`
            - **Motion Energy**: `{api_status.get('latest_motion_energy', 0.0):.3f}` (Baseline μ: `{api_status.get('latest_baseline_mean', 0.0):.3f}`, σ: `{api_status.get('latest_baseline_std', 0.0):.3f}`)
            - **Alert Reason**: `{api_status.get('latest_reason', 'Calibrating')}`
            - **Total Alerts Triggered**: `{api_status.get('total_alerts', 0)}`
            - **Telegram Notifications**: `Active (.env configured)`
            - **Active Decision Rule**: Rolling Motion Energy Baseline (Z-score vs 10-min baseline)
            """)

            if unack_alerts:
                st.warning(f"⚠️ You have **{len(unack_alerts)} unacknowledged alert(s)** requiring review in the log below.")

    render_live_telemetry_fragment()

    st.markdown("---")

    # 3. Alert History Log with Acknowledge
    st.subheader("📋 Motion-Triggered Clip Recorder Alert Log")
    st.caption("Confirmed motion alert events (2 consecutive windows). Slices +-10s MP4 clips (H.264, yuv420p, faststart) and thumbnails are saved under outputs/alerts/ and logged to SQLite.")

    filter_ack = st.checkbox("Show Unacknowledged Alerts Only", value=False, key="filter_unack")
    all_alerts = load_live_alerts(limit=50)
    display_alerts = [a for a in all_alerts if not a["acknowledged"]] if filter_ack else all_alerts

    if not display_alerts:
        st.info("No motion alert events recorded yet. Motion alerts will appear here when 2 consecutive windows exceed the motion z-score threshold.")
    else:
        for alert in display_alerts:
            is_ack = bool(alert["acknowledged"])
            card_border = "#94a3b8" if is_ack else "#ef4444"
            status_text = f"✅ Acknowledged at {alert.get('acknowledged_at', '')}" if is_ack else "🚨 UNACKNOWLEDGED"

            with st.container():
                st.markdown(f"#### Alert #{alert['id']} — Camera `{alert['camera_id']}` ({alert['timestamp']})")
                a_col1, a_col2, a_col3 = st.columns([1.2, 1, 1.2])

                with a_col1:
                    st.markdown(f"""
                    - **Status**: **{status_text}**
                    - **Discovered Activity**: **Group {alert['group_id']:02d}**
                    - **Activity score**: `{alert['score']:.2f}`
                    - **Alert reason**: {alert['reason']}
                    - **Stored Clip**: `{alert['clip_path']}`
                    """)

                    if not is_ack:
                        if st.button(f"✅ Acknowledge Alert #{alert['id']}", key=f"btn_ack_{alert['id']}", use_container_width=True):
                            acknowledge_live_alert(alert["id"])
                            try:
                                requests.post(f"http://127.0.0.1:8000/alerts/{alert['id']}/acknowledge", timeout=2)
                            except Exception:
                                pass
                            st.success(f"Alert #{alert['id']} acknowledged!")
                            st.rerun()

                with a_col2:
                    st.markdown("**Key Frame Thumbnail**")
                    thumb_p = ROOT / alert["thumbnail_path"]
                    if thumb_p.exists():
                        st.image(str(thumb_p), caption=f"Trigger Frame ({alert['timestamp']})", use_container_width=True)
                    else:
                        st.caption("Thumbnail missing.")

                with a_col3:
                    st.markdown("**Incident Clip (+-10s around trigger)**")
                    clip_p = ROOT / alert["clip_path"]
                    if clip_p.exists():
                        st.video(str(clip_p))
                        with open(clip_p, "rb") as vf:
                            st.download_button(
                                label="⬇️ Download Alert Clip (.mp4)",
                                data=vf.read(),
                                file_name=pathlib.Path(alert["clip_path"]).name,
                                mime="video/mp4",
                                key=f"dl_live_alert_{alert['id']}",
                            )
                    else:
                        st.caption("Clip file missing.")

                st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 1: STAGE 8 UPLOAD ANALYSIS (BACKEND + UI)
# ─────────────────────────────────────────────────────────────────────────────

with nav_tabs[1]:
    st.subheader("🚀 Surveillance Video Upload & Automated Pipeline Analysis")
    st.caption("Upload surveillance footage or select a held-out test camera. The pipeline segments the video into 8s windows (50% overlap), extracts CLIP ViT-B/32 visual embeddings (models/v1e), computes within-video motion energy rankings, cuts merged clips per group with FFmpeg, and extracts representative key frames.")

    # Mandatory Policy Notice
    st.info(
        "🛡️ **Notice:** Activity alerts mean unusually high motion compared with this camera's recent baseline. "
        "They are not validated detections of incidents."
    )

    # Input Mode Selection
    u_col1, u_col2 = st.columns([1, 1])
    with u_col1:
        input_mode = st.radio("Select Video Input Source:", ["Select from Held-out Test Videos", "Upload Local Video (.mp4)"], horizontal=True)

    target_video_path = None
    target_video_name = None

    if input_mode == "Upload Local Video (.mp4)":
        uploaded_file = st.file_uploader("Upload Surveillance Video File (.mp4):", type=["mp4"])
        if uploaded_file is not None:
            uploads_dir = ROOT / "data" / "uploads"
            uploads_dir.mkdir(parents=True, exist_ok=True)
            target_video_path = uploads_dir / uploaded_file.name
            with open(target_video_path, "wb") as f_out:
                f_out.write(uploaded_file.getbuffer())
            target_video_name = uploaded_file.name
            st.success(f"Video ready: {uploaded_file.name} ({uploaded_file.size / 1024 / 1024:.2f} MB)")
    else:
        test_vids = manifest_df[manifest_df["split"] == "test"].copy()
        test_options = [(vid, f"{vid} — {pathlib.Path(row['path']).name} ({row['total_frames']} frames, {row['total_frames']/row['fps']:.1f}s)") for vid, row in test_vids.iterrows()]
        selected_test_vid = st.selectbox(
            "Choose a held-out test video:",
            options=[t[0] for t in test_options],
            format_func=lambda vid: next(t[1] for t in test_options if t[0] == vid),
        )
        target_video_path = pathlib.Path(test_vids.loc[selected_test_vid, "path"])
        target_video_name = target_video_path.name

    # Previous Runs Selector
    prev_runs = []
    if OUTPUTS_DIR.exists():
        for d in sorted(OUTPUTS_DIR.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if d.is_dir() and (d / "analysis_summary.json").exists():
                prev_runs.append(d.name)

    sel_prev = None
    if prev_runs:
        st.markdown("---")
        prev_col1, prev_col2 = st.columns([2, 1])
        load_existing = prev_col1.selectbox("📂 Load previous analysis run:", ["-- None (Run New Analysis) --"] + prev_runs)
        if load_existing != "-- None (Run New Analysis) --":
            sel_prev = load_existing

    run_btn = st.button("🚀 Run Full Pipeline Analysis", type="primary", use_container_width=True)

    analysis_data = None
    if sel_prev:
        sum_path = OUTPUTS_DIR / sel_prev / "analysis_summary.json"
        if sum_path.exists():
            with open(sum_path, "r", encoding="utf-8") as f:
                analysis_data = json.load(f)

    if run_btn:
        if target_video_path is None or not target_video_path.exists():
            st.error("Please select or upload a valid video file.")
        else:
            with st.spinner(f"Analyzing {target_video_name} (segmenting into 8s windows, extracting CLIP ViT-B/32 visual embeddings, predicting clusters with models/v1e, computing motion energy rankings, cutting merged groups)..."):
                try:
                    analyzer = AnalysisEngine()
                    analysis_data = analyzer.analyze_video(
                        video_path=target_video_path,
                    )
                    st.success(f"Analysis complete in {analysis_data['analysis_time_sec']}s ({analysis_data['time_per_minute_video_sec']}s per minute of video)!")
                except Exception as ex:
                    st.error(f"Analysis failed: {ex}")

    if analysis_data:
        st.markdown("---")
        st.markdown(f"### Analysis Results: **{analysis_data.get('video_name', 'Surveillance Reel')}** (Upload ID: `{analysis_data['upload_id']}`)")

        # Summary KPIs
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Video Duration", f"{analysis_data['duration_sec']} s")
        k2.metric("Total Windows (8s)", f"{analysis_data['total_windows']}")
        k3.metric("Peak Motion Energy", f"{analysis_data.get('peak_motion_energy', 0.0):.2f}")
        k4.metric("Mean Motion Energy", f"{analysis_data.get('mean_motion_energy', 0.0):.2f}")
        k5.metric("Processing Speed", f"{analysis_data['time_per_minute_video_sec']} s / min video")

        # Tabs for detailed results
        res_t1, res_t2, res_t3 = st.tabs(["🔥 Most Active Windows", "🎬 Merged Clips & Key Images per Group", "⏱️ Window Timeline & Trajectory"])

        with res_t1:
            st.markdown("#### Most Active Windows")
            st.caption("Windows ranked by within-video motion energy percentile (Activity score).")
            ranked_items = analysis_data.get("ranked_active_windows", [])
            if ranked_items:
                r_df = pd.DataFrame(ranked_items)
                disp_r = r_df[["window_idx", "start_sec", "end_sec", "group_id", "motion_energy", "activity_score", "reason"]].copy()
                disp_r = disp_r.rename(columns={
                    "window_idx": "Window #",
                    "start_sec": "Start (s)",
                    "end_sec": "End (s)",
                    "group_id": "Activity Group",
                    "motion_energy": "Motion Energy",
                    "activity_score": "Activity score (% rank)",
                    "reason": "Alert reason",
                })
                st.dataframe(disp_r, use_container_width=True, hide_index=True)
            else:
                st.info("No active windows recorded in this footage.")

        with res_t2:
            st.markdown("#### Discovered Groups, Merged Video Clips & Key Frames")
            st.caption("Overlapping and contiguous windows belonging to each group were merged and cut via FFmpeg. Key frames represent the frame nearest the window's mean visual embedding.")

            grp_clips = analysis_data.get("group_clips", {})
            grp_keys = analysis_data.get("group_key_images", {})

            for grp_id_str, clip_info in grp_clips.items():
                grp_id = int(grp_id_str)
                with st.expander(f"📁 Activity Group {grp_id:02d} — Continuous Clip ({clip_info.get('duration_sec', 0)}s)", expanded=True):
                    g_c1, g_c2 = st.columns([1.5, 1])

                    with g_c1:
                        st.markdown(f"**Merged Group Clip** (Time: {clip_info.get('start_sec', 0)}s – {clip_info.get('end_sec', 0)}s)")
                        clip_rel = clip_info.get("clip_path")
                        if clip_rel:
                            clip_disk = ROOT / clip_rel
                            if clip_disk.exists():
                                st.video(str(clip_disk))
                                with open(clip_disk, "rb") as cf:
                                    st.download_button(
                                        label=f"⬇️ Download Group {grp_id:02d} Clip (.mp4)",
                                        data=cf.read(),
                                        file_name=f"{analysis_data['upload_id']}_group_{grp_id:02d}.mp4",
                                        mime="video/mp4",
                                        key=f"dl_clip_{analysis_data['upload_id']}_{grp_id}",
                                    )
                            else:
                                st.warning("Clip file missing.")

                    with g_c2:
                        st.markdown("**Key Image** (Nearest to Mean Visual Embedding)")
                        key_info = grp_keys.get(grp_id_str, {})
                        key_rel = key_info.get("file_path")
                        if key_rel:
                            key_disk = ROOT / key_rel
                            if key_disk.exists():
                                st.image(str(key_disk), caption=f"Frame #{key_info.get('frame_idx')} at {key_info.get('timestamp_sec')}s", use_container_width=True)
                            else:
                                st.caption("No key frame available.")
                        else:
                            st.caption("No key frame recorded.")

        with res_t3:
            st.markdown("#### Complete Window Timeline")
            tl = analysis_data.get("timeline", [])
            if tl:
                tl_df = pd.DataFrame(tl)
                st.line_chart(tl_df.set_index("start_sec")["activity_score"])
                st.dataframe(
                    tl_df[["window_idx", "start_sec", "end_sec", "group_id", "motion_energy", "activity_score", "reason"]].rename(columns={
                        "window_idx": "Window",
                        "start_sec": "Start (s)",
                        "end_sec": "End (s)",
                        "group_id": "Group",
                        "motion_energy": "Motion Energy",
                        "activity_score": "Activity score",
                        "reason": "Alert reason",
                    }),
                    use_container_width=True,
                    hide_index=True,
                )


# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: ACTIVITY GROUPS REVIEW (PURITY-FREE REVIEWER VIEW)
# ─────────────────────────────────────────────────────────────────────────────

with nav_tabs[2]:
    reviews = load_reviews()

    col_ctrl, col_info = st.columns([1, 2])
    with col_ctrl:
        # Group selector
        group_options = []
        for _, row in profiles_df.iterrows():
            gid = int(row["cluster_id"])
            rev = reviews.get(gid)
            custom_title = rev["custom_name"] if rev and rev["custom_name"] else f"Activity Group {gid:02d}"
            broad_marker = " [Broad Group >25%]" if row["is_broad_group"] else ""
            status_marker = f" ({rev['action'].replace('_', ' ').title()})" if rev else ""
            group_options.append((gid, f"{custom_title} — {row['size']} clips{broad_marker}{status_marker}"))

        selected_gid = st.selectbox(
            "Select Activity Group to Inspect:",
            options=[g[0] for g in group_options],
            format_func=lambda gid: next(g[1] for g in group_options if g[0] == gid),
        )

    # Get details of selected group
    group_row = profiles_df[profiles_df["cluster_id"] == selected_gid].iloc[0]
    rep_sid = str(group_row["representative_segment_id"])
    rep_meta = segments_df.loc[rep_sid]
    vid_meta = manifest_df.loc[rep_meta["video_id"]]
    fps = float(vid_meta["fps"])
    start_sec = round(int(rep_meta["start_frame"]) / fps, 1)
    end_sec = round(int(rep_meta["end_frame"]) / fps, 1)
    video_path = str(vid_meta["path"])

    with col_info:
        st.markdown(f"### Group Profile: **Activity Group {selected_gid:02d}**")
        m_c1, m_c2, m_c3, m_c4 = st.columns(4)
        m_c1.metric("Clips in Group", f"{group_row['size']} segs")
        m_c2.metric("Dataset Share", f"{group_row['pct_of_dataset']:.1f}%")
        m_c3.metric("Source Videos", f"{group_row['n_source_videos']} cameras")
        m_c4.metric("Intra-Cluster Spread", f"{group_row['mean_distance']:.2f}")

    st.markdown("---")

    # Main Workspace: Video Player & Reviewer Actions
    col_video, col_actions = st.columns([1.5, 1])

    with col_video:
        st.subheader("Representative Activity Clip")
        st.caption(f"Segment ID: **{rep_sid}** | Video ID: **{rep_meta['video_id']}** | Time: **{start_sec}s – {end_sec}s** (Frames {rep_meta['start_frame']}–{rep_meta['end_frame']})")

        # Play video clip starting at start_sec
        if pathlib.Path(video_path).exists():
            st.video(video_path, start_time=int(start_sec))
        else:
            st.warning(f"Video file not found at path: {video_path}")

        # Show Member Clips Accordion
        with st.expander(f"📁 View all {group_row['size']} member clips in this group"):
            # Load members from UMAP precalculated coordinates
            members_sub = umap_df[umap_df["cluster_id"] == selected_gid]
            if not members_sub.empty:
                display_df = members_sub[["segment_id", "video_id", "distance_to_centroid", "is_unusual", "is_representative"]].copy()
                display_df = display_df.rename(columns={
                    "segment_id": "Segment ID",
                    "video_id": "Camera Video ID",
                    "distance_to_centroid": "Distance to Center",
                    "is_unusual": "Flagged Unusual",
                    "is_representative": "Representative",
                })
                st.dataframe(display_df, use_container_width=True, hide_index=True)

    with col_actions:
        st.subheader("Reviewer Actions")
        current_rev = reviews.get(selected_gid, {})
        current_status = current_rev.get("action", "unreviewed")
        st.info(f"Current Status: **{current_status.replace('_', ' ').upper()}**")

        with st.form(f"review_form_{selected_gid}"):
            action_choice = st.radio(
                "Reviewer Decision:",
                ["relevant", "irrelevant", "flag_unusual", "rename"],
                index=["relevant", "irrelevant", "flag_unusual", "rename"].index(current_status) if current_status in ["relevant", "irrelevant", "flag_unusual", "rename"] else 0,
                format_func=lambda x: {
                    "relevant": "✅ Relevant (Retain as normal/standard activity pattern)",
                    "irrelevant": "❌ Irrelevant (Dismiss cluster as noise or uninformative)",
                    "flag_unusual": "⚠️ Flag as Unusual (Elevate for prioritized human inspection)",
                    "rename": "🏷️ Rename Activity Signature (Assign descriptive operational label)",
                }[x],
            )

            custom_name_input = st.text_input(
                "Custom Group Name (used if Rename selected):",
                value=current_rev.get("custom_name", "") or "",
                placeholder="e.g., Night Perimeter Patrol, Gate Scuffle, Vehicle Gate Access",
            )

            notes_input = st.text_area(
                "Reviewer Notes / Observations:",
                value=current_rev.get("notes", "") or "",
                placeholder="Enter details on why this cluster was marked...",
            )

            submit_action = st.form_submit_button("💾 Save Review Decision", use_container_width=True)
            if submit_action:
                save_review(selected_gid, action_choice, custom_name_input, notes_input)
                st.success("Review action successfully logged to database!")
                st.rerun()

        # Broad Group Split Section
        if group_row["is_broad_group"]:
            st.markdown("---")
            st.warning("⚠️ **Broad Activity Group Detected**: This group contains >25% of all surveillance clips. Re-clustering into smaller subgroups is recommended.")
            
            n_sub = st.slider("Number of Subgroups to Partition into:", min_value=2, max_value=4, value=2)
            if st.button("✂️ Split this Broad Group into Subgroups", use_container_width=True):
                # Trigger Agglomerative Sub-Clustering
                with st.spinner("Partitioning group into coherent sub-signatures..."):
                    # Load test features
                    sub_sids = umap_df[umap_df["cluster_id"] == selected_gid]["segment_id"].values
                    # Load visual embeddings (Feature A for v1e)
                    ids_a, X_a = load_feature_matrix("A")
                    train_mask = np.array([segments_df.loc[sid, "split"] == "train" for sid in ids_a])
                    from clustering.cluster import preprocess_features
                    _, X_te_a, _ = preprocess_features(X_a, train_mask, "A", use_pca=False)
                    
                    test_sids_list = ids_a[~train_mask].tolist()
                    sub_indices = [test_sids_list.index(sid) for sid in sub_sids if sid in test_sids_list]
                    sub_X = X_te_a[sub_indices]
                    
                    agg = AgglomerativeClustering(n_clusters=n_sub, linkage="ward")
                    sub_labels = agg.fit_predict(sub_X)
                    
                    st.success(f"Successfully divided Group {selected_gid} into {n_sub} distinct subgroups:")
                    for s_idx in range(n_sub):
                        s_mask = (sub_labels == s_idx)
                        s_X_part = sub_X[s_mask]
                        s_sids_part = sub_sids[s_mask]
                        
                        s_centroid = s_X_part.mean(axis=0, keepdims=True)
                        dists = cdist(s_X_part, s_centroid).squeeze()
                        medoid_sid = str(s_sids_part[np.argmin(dists)])
                        m_meta = segments_df.loc[medoid_sid]
                        m_vid_meta = manifest_df.loc[m_meta["video_id"]]
                        m_fps = float(m_vid_meta["fps"])
                        
                        st.markdown(f"**Subgroup {selected_gid}.{s_idx + 1}** — ({len(s_sids_part)} clips) | Representative: `{medoid_sid}` ({round(int(m_meta['start_frame'])/m_fps, 1)}s – {round(int(m_meta['end_frame'])/m_fps, 1)}s)")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 3: UMAP FEATURE MAP
# ─────────────────────────────────────────────────────────────────────────────

with nav_tabs[3]:
    st.subheader("🗺️ 2D UMAP Visual Embedding Space")
    st.caption("Interactive low-dimensional projection of CCTV segments colored by cluster identity. Large markers denote cluster medoid representatives. (Purity-free: no ground-truth shown).")

    if not umap_df.empty:
        col_m1, col_m2 = st.columns([3, 1])
        with col_m1:
            # Color map for clusters
            umap_plot_df = umap_df.copy()
            umap_plot_df["Cluster"] = umap_plot_df["cluster_id"].apply(lambda c: f"Group {c:02d}")
            umap_plot_df["Role"] = umap_plot_df["is_representative"].apply(lambda r: "Medoid Representative" if r else "Member Clip")
            
            # Using Streamlit native scatter chart
            st.scatter_chart(
                umap_plot_df,
                x="x",
                y="y",
                color="Cluster",
                size="is_representative",
                height=520,
            )

        with col_m2:
            st.markdown("#### Map Legend & Insights")
            st.markdown("""
            - **Colored Points**: Individual 8-second surveillance segments in test split.
            - **Large Points**: Group representative medoids (clip shown to human reviewer).
            - **Cluster Compactness**: Indicates intra-group visual and motion consistency across different cameras.
            - **Cross-Camera Grouping**: Notice how clips from different cameras blend together within individual clusters rather than separating by camera angle.
            """)
            st.metric("Total Plotted Test Segments", f"{len(umap_df)} clips")
            st.metric("Total Discovered Signatures", f"{umap_df['cluster_id'].nunique()} clusters")


# ─────────────────────────────────────────────────────────────────────────────
# TAB 4: SCIENTIFIC METRICS, BENCHMARKS & LIMITATIONS (EVAL ONLY)
# ─────────────────────────────────────────────────────────────────────────────

with nav_tabs[4]:
    st.subheader("📊 Ground-Truth Evaluation & Scientific Validation")
    st.caption("Note: Ground-truth anomaly labels (UCF-Crime) are accessed exclusively here for rigorous model benchmarking and are NEVER displayed in reviewer operational views.")

    # 1. Headline Model Performance
    st.markdown("### 1. Headline Deployed Model: `models/v1e` (`A_kmeans_k10`)")
    st.caption("Visual embeddings only (CLIP ViT-B/32, 512-dim), standardized and partitioned into 10 clusters via KMeans.")
    col_p1, col_p2, col_p3, col_p4 = st.columns(4)
    col_p1.metric("Test Cluster Purity", "0.5405", "95% CI: [0.5055, 0.6759] (+30.9% vs Majority)")
    col_p2.metric("Test Adjusted Rand Index", "0.1814", "95% CI: [0.1464, 0.3161] vs 0.0000 Random")
    col_p3.metric("Review Reduction", "98.35%", "Target: >= 95.0% (605 -> 10 medoids)")
    col_p4.metric("Single-Video Clusters", "0 / 10", "Zero camera-collapsed clusters")

    st.markdown("---")

    # 2. Matched-k Benchmark Comparison Table
    st.markdown("### 2. Matched-$k$ Benchmark Comparison Table (Held-Out Test Split)")
    st.caption("Headline model is Embeddings (A, KMeans). Combined with optical flow (C_w0.5) is reported as an ablation row.")
    matched_k_data = [
        {"k": 5, "Role": "Baseline", "Method": "Baseline (Motion Energy)", "Test Purity": "0.2727", "Test ARI": "0.0159", "Review Reduction": "99.17%"},
        {"k": 5, "Role": "Random", "Method": "Random Assignment (20 seeds)", "Test Purity": "0.2505 ± 0.010", "Test ARI": "0.0002 ± 0.002", "Review Reduction": "99.17%"},
        {"k": 5, "Role": "Headline (v1e)", "Method": "⭐ Embeddings (A, KMeans)", "Test Purity": "0.4744", "Test ARI": "0.1881", "Review Reduction": "99.17%"},
        {"k": 5, "Role": "Ablation (v1)", "Method": "Ablation: Combined + Flow (C_w0.5, KMeans)", "Test Purity": "0.4661", "Test ARI": "0.1848", "Review Reduction": "99.17%"},
        {"k": 10, "Role": "Baseline", "Method": "Baseline (Motion Energy)", "Test Purity": "0.3190", "Test ARI": "0.0191", "Review Reduction": "98.35%"},
        {"k": 10, "Role": "Random", "Method": "Random Assignment (20 seeds)", "Test Purity": "0.2681 ± 0.010", "Test ARI": "0.0000 ± 0.002", "Review Reduction": "98.35%"},
        {"k": 10, "Role": "Headline (v1e)", "Method": "⭐ Embeddings (A, KMeans) [DEPLOYED v1e]", "Test Purity": "0.5405", "Test ARI": "0.1814", "Review Reduction": "98.35%"},
        {"k": 10, "Role": "Ablation (v1)", "Method": "Ablation: Combined + Flow (C_w0.5, KMeans) [v1]", "Test Purity": "0.5587", "Test ARI": "0.2126", "Review Reduction": "98.35%"},
        {"k": 20, "Role": "Baseline", "Method": "Baseline (Motion Energy)", "Test Purity": "0.3355", "Test ARI": "0.0116", "Review Reduction": "96.69%"},
        {"k": 20, "Role": "Random", "Method": "Random Assignment (20 seeds)", "Test Purity": "0.2988 ± 0.007", "Test ARI": "-0.0001 ± 0.001", "Review Reduction": "96.69%"},
        {"k": 20, "Role": "Headline (v1e)", "Method": "⭐ Embeddings (A, KMeans)", "Test Purity": "0.5851", "Test ARI": "0.1391", "Review Reduction": "96.69%"},
        {"k": 20, "Role": "Ablation (v1)", "Method": "Ablation: Combined + Flow (C_w0.5, KMeans)", "Test Purity": "0.6099", "Test ARI": "0.1527", "Review Reduction": "96.69%"},
        {"k": 30, "Role": "Baseline", "Method": "Baseline (Motion Energy)", "Test Purity": "0.3686", "Test ARI": "0.0092", "Review Reduction": "95.04%"},
        {"k": 30, "Role": "Random", "Method": "Random Assignment (20 seeds)", "Test Purity": "0.3202 ± 0.011", "Test ARI": "-0.0004 ± 0.001", "Review Reduction": "95.04%"},
        {"k": 30, "Role": "Headline (v1e)", "Method": "⭐ Embeddings (A, KMeans)", "Test Purity": "0.6066", "Test ARI": "0.1310", "Review Reduction": "95.04%"},
        {"k": 30, "Role": "Ablation (v1)", "Method": "Ablation: Combined + Flow (C_w0.5, KMeans)", "Test Purity": "0.6512", "Test ARI": "0.1498", "Review Reduction": "95.04%"},
    ]
    st.dataframe(pd.DataFrame(matched_k_data), use_container_width=True, hide_index=True)

    st.markdown("---")

    # 3. Confusion Matrix & Per-Class Recall
    st.markdown("### 3. Confusion Matrix & Per-Class Discovery (Discovered Clusters vs True Incident Types)")
    st.caption("Distribution of the 605 held-out test segments across the 10 unsupervised activity groups.")
    
    # Load confusion matrix from JSON
    stage10_json_path = ROOT / "data" / "stage10_v1e_headline_metrics.json"
    if stage10_json_path.exists():
        with open(stage10_json_path, "r", encoding="utf-8") as f_s10:
            s10_data = json.load(f_s10)
        conf_dict = s10_data.get("confusion_matrix", {})
        if conf_dict:
            df_disp_conf = pd.DataFrame(conf_dict)
            st.dataframe(df_disp_conf, use_container_width=True)

        st.markdown("#### Per-Class Separation & Dominant Clusters")
        c_kpi1, c_kpi2, c_kpi3, c_kpi4, c_kpi5 = st.columns(5)
        c_kpi1.metric("Abuse", "44.4%", "56 / 126 in Group 00")
        c_kpi2.metric("Arson", "51.3%", "59 / 115 in Group 01")
        c_kpi3.metric("Normal", "50.5%", "56 / 111 in Group 08")
        c_kpi4.metric("Assault", "22.1%", "25 / 113 in Group 06")
        c_kpi5.metric("Arrest", "20.7%", "29 / 140 in Group 06")

    st.markdown("---")

    # 4. Statistical Error Bars & Ablation Analysis
    col_eb1, col_eb2 = st.columns(2)
    with col_eb1:
        st.markdown("### 4. Statistical Validation: `models/v1e`")
        st.markdown("""
        - **KMeans Initialization Stability (10 Seeds)**:
            * Purity: **0.5357 ± 0.0289**
            * ARI: **0.1808 ± 0.0246**
        - **95% Bootstrap CI over Test VIDEOS (2,000 Replicates)**:
            * Purity 95% CI: **[0.5055, 0.6759]**
            * ARI 95% CI: **[0.1464, 0.3161]**
        - **Anomaly-Only Separation (Normal Excluded)**:
            * Test Purity: **0.5425**
            * Test ARI: **0.1465** (vs 0.0001 Random Ref)
            * *Conclusion*: Clusters genuinely partition distinct incident dynamics (Abuse, Arrest, Arson, Assault).
        """)

    with col_eb2:
        st.markdown("### 5. Ablation Analysis: Flow Does Not Help")
        st.markdown("""
        - **Paired Bootstrap: Combined ($C_{w0.5}$) minus Embeddings ($A$) at $k=10$**:
            * Purity Difference: mean = **+0.0065**, 95% CI: **[-0.0578, +0.0700]** *(Includes 0)*
            * ARI Difference: mean = **+0.0234**, 95% CI: **[-0.0521, +0.1177]** *(Includes 0)*
            * *Empirical Finding*: The incremental gain of optical flow over embeddings alone is not statistically significant at 95% confidence.
            * *Latency Impact*: Optical flow adds ~0.85s compute per segment without establishing a statistically verifiable accuracy improvement. Hence, `models/v1e` is the designated production model.
        """)

    st.markdown("---")

    # 5. Motion-Triggered Clip Recorder Pilot Evaluation (Eval Only)
    st.markdown("### 6. Motion-Triggered Clip Recorder Pilot Evaluation (Eval Only)")
    st.info(
        "🛡️ **Observed event recall is not distinguishable from random alerts at the same rate; "
        "this feature is a recording/triage aid, not a validated detector.**"
    )

    stage4f_path = ROOT / "data" / "stage4f_evaluation_report.json"
    stage4g_path = ROOT / "data" / "stage4g_evaluation_report.json"

    if stage4f_path.exists():
        with open(stage4f_path, "r", encoding="utf-8") as f_rep:
            s4f = json.load(f_rep)

        col_s1, col_s2, col_s3, col_s4 = st.columns(4)
        col_s1.metric("Selected Threshold", f"z = {s4f.get('chosen_threshold', 3.0)}")
        t_norm = s4f.get("step2_test_normal", {})
        col_s2.metric("Test Normal Alert Rate", f"{t_norm.get('rate_active_hr', 0.0):.2f} / hr", "Active monitored time")
        anom_ov = s4f.get("step2_step3_anomaly_overall", {})
        col_s3.metric("Event Recall (Test Anomaly)", f"{anom_ov.get('event_recall', 0.0)*100:.1f}%", f"{anom_ov.get('detected_events', 0)}/{anom_ov.get('total_events', 0)} events")
        col_s4.metric("Non-Event Alert Rate", f"{anom_ov.get('non_event_rate_hr', 0.0):.2f} / hr", "Non-incident footage")

        s4f_table_data = [
            {
                "Subset": "Test Normal (15 videos)",
                "Videos": 15,
                "Total Hours": f"{t_norm.get('total_duration_hr', 0.515):.3f}",
                "Events": "—",
                "Event Recall (95% CI)": "—",
                "Alerts / Non-Event hr (95% CI)": f"{t_norm.get('rate_active_hr', 11.07):.2f} [{t_norm.get('ci_active_hr', [0, 26.83])[0]:.2f}, {t_norm.get('ci_active_hr', [0, 26.83])[1]:.2f}]",
                "Median Delay (95% CI)": "—",
            },
            {
                "Subset": "Test Anomaly (Overall, 19 videos)",
                "Videos": 19,
                "Total Hours": f"{anom_ov.get('total_hours', 0.843):.3f}",
                "Events": f"{anom_ov.get('total_events', 21)}",
                "Event Recall (95% CI)": f"{anom_ov.get('event_recall', 0.143)*100:.1f}% [{anom_ov.get('recall_ci', [0, 0.292])[0]*100:.1f}%, {anom_ov.get('recall_ci', [0, 0.292])[1]*100:.1f}%]",
                "Alerts / Non-Event hr (95% CI)": f"{anom_ov.get('non_event_rate_hr', 4.88):.2f} [{anom_ov.get('rate_ci', [0, 10.08])[0]:.2f}, {anom_ov.get('rate_ci', [0, 10.08])[1]:.2f}]",
                "Median Delay (95% CI)": f"{anom_ov.get('median_delay_sec', 53.0):.1f}s [{anom_ov.get('delay_ci', [19.3, 53.0])[0]:.1f}s, {anom_ov.get('delay_ci', [19.3, 53.0])[1]:.1f}s]",
            },
        ]

        per_cls = s4f.get("step3_anomaly_per_class", {})
        for cls_name in ["Arson", "Arrest", "Assault"]:
            c_info = per_cls.get(cls_name, {})
            d_val = c_info.get("median_delay_sec")
            d_str = f"{d_val:.1f}s" if (d_val is not None and not np.isnan(d_val)) else "N/A"
            s4f_table_data.append({
                "Subset": f"  └─ {cls_name} (N={c_info.get('n_videos')})",
                "Videos": c_info.get("n_videos"),
                "Total Hours": f"{c_info.get('total_hours', 0):.3f}",
                "Events": f"{c_info.get('total_events', 0)}",
                "Event Recall (95% CI)": f"{c_info.get('event_recall', 0)*100:.1f}% [{c_info.get('recall_ci', [0,0])[0]*100:.1f}%, {c_info.get('recall_ci', [0,0])[1]*100:.1f}%]",
                "Alerts / Non-Event hr (95% CI)": f"{c_info.get('non_event_rate_hr', 0):.2f} [{c_info.get('rate_ci', [0,0])[0]:.2f}, {c_info.get('rate_ci', [0,0])[1]:.2f}]",
                "Median Delay (95% CI)": d_str,
            })

        st.dataframe(pd.DataFrame(s4f_table_data), use_container_width=True, hide_index=True)

        # Stage 4g: Rigorous Controls & Ratios
        st.markdown("#### 🔬 Random-Alert Benchmark & Pooled False-Alert Rates")
        rc1, rc2, rc3 = st.columns(3)
        rc1.metric("Random Control Recall", "5.7%", "95% Interval: [0.0%, 19.0%] (1,000 runs)")
        rc2.metric("Inside / Outside Rate Ratio", "2.69x", "13.14 / hr inside vs 4.88 / hr outside")
        rc3.metric("Pooled False-Alert Rate", "11.04 / active hr", "95% CI: [2.12, 20.67] (34 test vids)")

        st.markdown("""
        - **Random-Alert Control (Poisson Simulation, 1,000 Runs, 60s cooldown)**:
          * Observed Detector Event Recall: **14.3%** (3/21 events; 95% CI: [0.0%, 29.2%])
          * Random Control Expected Recall: **5.7%** (95% interval: **[0.0%, 19.0%]**) on full video; **2.9%** (95% interval: **[0.0%, 9.5%]**) post-warmup stream.
          * *Statistical Finding*: The observed 14.3% detector recall falls squarely within the 95% interval of random chance.
        - **Alert Rate Inside vs. Outside Events**:
          * Inside Events: **13.14 alerts / hr** (95% CI: [0.00, 31.56]) across 0.228 h event footage (3 alerts).
          * Outside Events: **4.88 alerts / hr** (95% CI: [0.00, 10.10]) across 0.615 h non-event footage (3 alerts).
          * Event-to-Non-Event Rate Ratio: **2.69x** (95% bootstrap CI: [0.00, 14.74]).
        - **Pooled False-Alert Rate Per Active Hour**:
          * Held-Out Test Pool (15 Test Normal + 19 Test Anomaly non-event parts = 34 videos): **11.04 alerts / active hr** (95% CI: [2.12, 20.67]).
          * All-Video Pool (35 Train Normal + 15 Test Normal + 19 Test Anomaly = 69 videos): **7.00 alerts / active hr** (95% CI: [1.27, 13.80]).
        """)

        lat = s4f.get("step4_latency", {})
        st.markdown(f"""
        **Single-Window Live Path Latency (Measured 0.88 s per Window on CPU)**:
        - Measured Total Latency: **{lat.get('median_total_sec', 0.880):.3f} s** (Mean: {lat.get('mean_total_sec', 0.916):.3f} s, Std: {lat.get('std_total_sec', 0.218):.3f} s) — *well within the 4.0 s stride budget*.
        - Components: Frame Decode: {lat.get('median_decode_sec', 0.216):.3f} s | CLIP ViT-B/32: {lat.get('median_clip_sec', 0.645):.3f} s | Cluster Assignment: < 0.001 s
        - *Benchmark explanation*: The offline 0.56 s/segment benchmark benefited from batching (`batch_size=64`) where SIMD and frame prefetching amortized inference across windows; the single-window live path evaluates unbatched (batch size = 1, 8 frames).
        """)

    st.markdown("---")

    # 7. Evaluation Plots
    st.markdown("### 7. Evaluation Plots & Visual Curves")
    plot_purity = OUTPUTS_DIR / "purity_vs_k.png"
    plot_ari = OUTPUTS_DIR / "ari_vs_k.png"
    plot_overview = OUTPUTS_DIR / "clustering_evaluation_overview.png"

    if plot_overview.exists():
        st.image(str(plot_overview), caption="Generalization & Robustness Overview (Train vs Held-Out Test)", use_container_width=True)

    c_img1, c_img2 = st.columns(2)
    if plot_purity.exists():
        c_img1.image(str(plot_purity), caption="Test Purity vs k (Baseline & Random Overlaid)", use_container_width=True)
    if plot_ari.exists():
        c_img2.image(str(plot_ari), caption="Test ARI vs k (Baseline & Random Overlaid)", use_container_width=True)

    st.markdown("---")

    # 7. Limitations & Failure Modes Note
    st.markdown("### 7. Limitations & Failure Modes")
    st.warning("""
    1. **Label noise lowers metrics**: Video-level labels mean segments without visible activity inherit the incident label, capping purity and ARI.
    2. **Scene appearance may raise metrics**: Deep CLIP embeddings can group segments by static background, room geometry, or lighting rather than pure incident dynamics.
    3. **Optical flow's gain is not statistically established**: Paired bootstrap 95% CI across test videos includes 0 for both purity and ARI.
    4. **Assault and Arrest are weakly separated**: Both categories frequently feature close-contact physical human interaction, causing mutual cluster overlap.
    """)
