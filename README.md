# Scene Structure Discovery in Border Surveillance Footage

**SIH26187 — Ministry of Home Affairs**

Unsupervised grouping of CCTV segments by activity signature so a reviewer sees
one representative clip per group instead of reviewing every recording individually.
Labels are used for **evaluation only** — never for training, feature learning, or
clustering.

> **Dataset**: UCF-Crime (Sultani et al., "Real-world Anomaly Detection in
> Surveillance Videos", CVPR 2018). Public research dataset.  
> This project uses 4 anomaly categories (Abuse, Arrest, Arson, Assault) plus
> Normal videos — all already downloaded.

---

## Project layout

```
sih26187/
├── data/
│   ├── loader.py          # Stage 1 – manifest + segments
│   ├── manifest.csv       # generated
│   ├── segments.csv       # generated
│   └── features/          # cached feature matrices (Stage 3)
├── features/
│   ├── motion_energy.py   # Stage 2 – baseline
│   ├── optical_flow.py    # Stage 3a – flow histograms
│   └── embeddings.py      # Stage 3b – CLIP/ViT embeddings
├── clustering/
│   └── cluster.py         # Stage 4 – KMeans / Agglo / HDBSCAN
├── eval/
│   ├── metrics.py         # purity, ARI, review_reduction
│   ├── test_metrics.py    # metric unit tests
│   ├── test_clustering.py # Stage 4 unit tests (train-only fitting, medoids)
│   └── evaluate.py        # Stage 4/5 – grid search, plots, camera-bias
├── api/
│   └── main.py            # Stage 6 – FastAPI backend & SQLite review storage
├── ui/
│   └── app.py             # Stage 7 – Streamlit reviewer UI & UMAP map
├── models/
│   ├── chosen_model.joblib
│   ├── v1/                # Frozen Stage 4/5 model bundle (Combined C_w0.5)
│   └── v1e/               # Frozen Stage 4d model bundle (Embeddings only A)
├── requirements.txt
└── README.md
```

---

## Run commands (per stage)

### Stage 1 — Data: build manifest & segments

```powershell
python -m data.loader
# Re-scan (force refresh):
python -m data.loader --force
```

Outputs: `data/manifest.csv`, `data/segments.csv`

### Stage 2 — Baseline: motion energy

```powershell
python -m features.motion_energy
# Force recompute:
python -m features.motion_energy --force
```

Output: `data/features/motion_energy.csv`

### Stage 3 — Features

```powershell
python -m features.optical_flow
python -m features.embeddings
```

Outputs: `data/features/optical_flow.npz`, `data/features/embeddings.npz`

### Unit tests

```powershell
# Metric calculation tests:
python eval/test_metrics.py
# Stage 4 train-only fitting, nearest centroid, & camera bias tests:
python eval/test_clustering.py
# Or run all with pytest:
python -m pytest eval/ -v
```

### Stage 4 — Clustering & Evaluation

Run individual clustering configuration:
```powershell
python -m clustering.cluster --features A --method kmeans --k 10
python -m clustering.cluster --features C_w0.5 --method kmeans --k 30
python -m clustering.cluster --features B_log1p --method agglomerative --k 15
python -m clustering.cluster --features A --method hdbscan --min_cluster_size 15
```

Run full Stage 4 evaluation grid search, camera-bias analysis, baseline comparison, and plot generation:
```powershell
python -m eval.evaluate
```

Outputs:
- `data/results.csv` (all 198 evaluated configurations across train/test/all)
- `data/cluster_profiles.csv` (cluster profiles, camera diversity, and broad group flags from v1e)
- `data/representatives.csv` (medoid segments for v1e)
- `data/umap_2d.csv` (2D UMAP projection from v1e)
- `models/v1e/model_bundle.joblib` (frozen production model bundle: Embeddings A, KMeans k=10)
- `outputs/purity_vs_k.png`, `outputs/ari_vs_k.png`, `outputs/review_reduction_vs_k.png`, `outputs/clustering_evaluation_overview.png`

#### Headline Results Table: `models/v1e` (`A_kmeans_k10`) on Held-Out Test Split

| Metric | Score | Benchmark / Reference |
|---|:---:|---|
| **Test Cluster Purity** | **0.5405** | 95% Bootstrap CI: **[0.5055, 0.6759]** (vs 0.2314 Majority Ref, +30.9%) |
| **Test Adjusted Rand Index (ARI)** | **0.1814** | 95% Bootstrap CI: **[0.1464, 0.3161]** (vs 0.0000 Random Ref) |
| **Review Workload Reduction** | **98.35%** | 605 segments partitioned into 10 centroid-nearest representative clips |
| **KMeans 10-Seed Stability** | — | Purity: **0.5357 ± 0.0289** \| ARI: **0.1808 ± 0.0246** |
| **Anomaly-Only Separation** | — | Purity: **0.5425** \| ARI: **0.1465** (Normal excluded) |
| **Single-Video Clusters** | **0 / 10** | Zero camera-collapsed clusters |

#### Matched-$k$ Benchmark Comparison Table (Held-Out Test Split)

| $k$ | Model Role | Method | Test Purity | Test ARI | Review Reduction |
|:---:|---|---|:---:|:---:|:---:|
| 5 | Baseline | Baseline (Motion Energy) | 0.2727 | 0.0159 | 99.17% |
| 5 | Random | Random Assignment (20 seeds) | 0.2505 ± 0.010 | 0.0002 ± 0.002 | 99.17% |
| 5 | Headline | ⭐ Embeddings (A, KMeans) | **0.4744** | **0.1881** | **99.17%** |
| 5 | Ablation | Ablation: Combined + Flow ($C_{w0.5}$, KMeans) | 0.4661 | 0.1848 | 99.17% |
| 10 | Baseline | Baseline (Motion Energy) | 0.3190 | 0.0191 | 98.35% |
| 10 | Random | Random Assignment (20 seeds) | 0.2681 ± 0.010 | 0.0000 ± 0.002 | 98.35% |
| **10** | **Headline** | **⭐ Embeddings (A, KMeans) [DEPLOYED v1e]** | **0.5405** | **0.1814** | **98.35%** |
| 10 | Ablation | Ablation: Combined + Flow ($C_{w0.5}$, KMeans) [v1] | 0.5587 | 0.2126 | 98.35% |
| 20 | Baseline | Baseline (Motion Energy) | 0.3355 | 0.0116 | 96.69% |
| 20 | Random | Random Assignment (20 seeds) | 0.2988 ± 0.007 | -0.0001 ± 0.001 | 96.69% |
| 20 | Headline | ⭐ Embeddings (A, KMeans) | **0.5851** | **0.1391** | **96.69%** |
| 20 | Ablation | Ablation: Combined + Flow ($C_{w0.5}$, KMeans) | 0.6099 | 0.1527 | 96.69% |
| 30 | Baseline | Baseline (Motion Energy) | 0.3686 | 0.0092 | 95.04% |
| 30 | Random | Random Assignment (20 seeds) | 0.3202 ± 0.011 | -0.0004 ± 0.001 | 95.04% |
| 30 | Headline | ⭐ Embeddings (A, KMeans) | **0.6066** | **0.1310** | **95.04%** |
| 30 | Ablation | Ablation: Combined + Flow ($C_{w0.5}$, KMeans) | 0.6512 | 0.1498 | 95.04% |

*Ablation note*: Paired bootstrap over test videos for Combined ($C_{w0.5}$) minus Embeddings ($A$) at $k=10$ shows a 95% CI of $[-0.0578, +0.0700]$ (purity) and $[-0.0521, +0.1177]$ (ARI). Because both intervals include zero, the incremental advantage of optical flow over visual embeddings alone is not statistically significant, while flow adds ~0.85s latency per segment. Therefore, `models/v1e` is the unified production model.

### Stage 6 — FastAPI Backend

Launch the REST API server:
```powershell
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

Key endpoints:
- `GET /groups`: list all discovered activity groups (purity-free reviewer view)
- `GET /groups/{id}/representative`: metadata and video playback bounds for representative clip
- `GET /groups/{id}/members`: list member clips in group
- `POST /groups/{id}/split`: re-cluster broad groups into 2–4 subgroups (Ward linkage)
- `POST /reviews`: record reviewer action (relevant, irrelevant, flag_followup, rename) in SQLite
- `GET /reviews`: review history log
- `GET /metrics`: complete scientific evaluation report (purity, ARI, error bars, CIs, limitations)

### Stage 7 — Streamlit Reviewer UI

Launch the interactive reviewer workstation:
```powershell
streamlit run ui/app.py
```

UI Features:
- **Purity-Free Review View**: One representative clip per group with video player, size, camera spread, and member lists.
- **Reviewer Action Buttons**: Mark Relevant, Mark Irrelevant, Flag for follow-up, or Rename Group.
- **Dynamic Sub-Clustering**: "Split this group" button for broad groups (>25% footage).
- **Interactive UMAP Scatter**: 2D projection of surveillance clips with centroid-nearest representative markers.
- **Dedicated Metrics & Limitations Tab**: Ground truth benchmark tables, error bars, bootstrap CIs, and failure modes.

### Stage 8 — Upload Analysis Pipeline (`POST /analyze`)

Upload or select arbitrary surveillance video files, slice into 8s windows (50% overlap), extract visual embeddings with CLIP ViT-B/32, predict cluster groups with models/v1e, rank windows by within-video motion energy percentile ("most active windows"), and cut merged continuous video clips per group using FFmpeg (H.264, yuv420p, faststart).
- Cuts merged continuous video clips per activity group using FFmpeg.
- Extracts key frame nearest to each window's visual mean embedding.
- Outputs saved under `outputs/<upload_id>/` with downloadable clips and JSON summary.

### Stage 9 — Motion-Triggered Clip Recorder

Continuous video ingestion (RTSP stream, hardware webcam, or 1x real-time simulation) with adaptive pacing and real-time motion alerts.
- **Ring Buffer**: Rolling 30-second circular frame buffer.
- **Scoring Cadence**: Evaluates latest 8-second window every 4 seconds.
- **Alert Rule**: Motion energy of latest 8s window vs. rolling 10-minute baseline (2-minute warm-up), triggering when motion z-score exceeds threshold for **2 consecutive windows**, backed by a **60-second cooldown**.
- **Incident Capture**: Automatically extracts $\pm 10$ s video clips encoded with FFmpeg as H.264/yuv420p/+faststart for native browser playback (`outputs/alerts/<timestamp>_<cam>_alert.mp4`) and high-res key thumbnails.
- **Notification & Logging**:
  - SQLite persistence (`alerts` table in `data/reviews.db`).
  - Real-time WebSocket event broadcast (`/ws/live`).
  - Telegram Bot alerts (`send_telegram_alert` with image and telemetry caption, token never logged).
- **Adaptive Stride Management**: Continuously measures per-window inference latency (measured 0.88 s per window on CPU, well within the 4.0 s stride budget). If latency exceeds stride, automatically adapts to maintain real-time performance.
- **Live UI Tab**: Integrated into Streamlit (`ui/app.py`), featuring live MJPEG feed (`/live/feed`), telemetry HUD, threshold sliders, and interactive motion alert log with acknowledgment buttons.

### Stage 4f & 4g — Motion-Triggered Clip Recorder Evaluation & Scientific Controls

> **Notice**: Observed event recall is not distinguishable from random alerts at the same rate; this feature is a recording/triage aid, not a validated detector. Motion alerts indicate unusually high motion energy relative to this camera's rolling 10-minute baseline (2-minute warm-up, 2 consecutive windows, 60s cooldown).

#### 1. Threshold Sweep on TRAIN-Split Normal Videos (35 videos, 0.837 h total, 0.262 h active monitored)
Lowest threshold achieving false-alert rate $\le 2.0$ / hr is **$z = 3.0$** ($0.00$ / hr on active hours; on total hours, $z = 2.8$ yields $1.20$ / hr, while $z = 3.0$ yields $0.00$ / hr).

| Threshold $z$ | Total Alerts | Active Monitored Time (hr) | Rate / Active hr | Total Video Time (hr) | Rate / Total hr |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 1.5 – 2.0 | 5 | 0.262 | 19.11 | 0.837 | 5.98 |
| 2.1 – 2.2 | 4 | 0.262 | 15.29 | 0.837 | 4.78 |
| 2.3 – 2.5 | 3 | 0.262 | 11.47 | 0.837 | 3.59 |
| 2.6 – 2.7 | 2 | 0.262 | 7.64 | 0.837 | 2.39 |
| 2.8 – 2.9 | 1 | 0.262 | 3.82 | 0.837 | 1.20 |
| **3.0 – 4.0** | **0** | **0.262** | **0.00** | **0.837** | **0.00** |

#### 2. Evaluation at Fixed Threshold $z = 3.0$ (95% Bootstrap CIs over Videos)

| Split / Subset | Videos | Total Hours | Non-Event Hours | Events | Event Recall (95% CI) | Alerts / Non-Event hr (95% CI) | Median Detection Delay (95% CI) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Test Normal** | 15 | 0.515 | 0.181 (active) | — | — | 11.07 / hr [0.00, 26.83] *(3.89 / total hr)* | — |
| **Test Anomaly (Overall)** | 19 | 0.843 | 0.615 | 21 | **14.3%** [0.0%, 29.2%] | **4.88 / hr** [0.00, 10.08] | **53.0 s** [19.3 s, 53.0 s] |
| ├─ **Arson** ($N \ge 3$) | 9 | 0.258 | 0.183 | 10 | **20.0%** [0.0%, 50.0%] | 5.47 / hr [0.00, 10.12] | 53.0 s [53.0 s, 53.0 s] |
| ├─ **Arrest** ($N \ge 3$) | 5 | 0.311 | 0.239 | 5 | **0.0%** [0.0%, 0.0%] | 8.37 / hr [0.00, 15.16] | N/A |
| ├─ **Assault** ($N \ge 3$) | 3 | 0.246 | 0.167 | 4 | **25.0%** [0.0%, 50.0%] | **0.00 / hr** [0.00, 0.00] | 19.3 s [19.3 s, 19.3 s] |
| └─ *Abuse* ($N=2 < 3$) | 2 | 0.027 | 0.026 | 2 | 0.0% [0.0%, 0.0%] | 0.00 / hr [0.00, 0.00] | N/A |

*Note: Abuse has $N=2$ videos ($< 3$ threshold for standalone class reporting), included in the overall total.*

#### 3. Stage 4g Controls: Random-Alert Control, Inside/Outside Ratio & Pooled False-Alert Rates

- **Random-Alert Control (Poisson Simulation, 1,000 Runs, 60s cooldown)**:
  - **Observed Detector Event Recall**: **14.3%** (3/21 events; 95% CI: [0.0%, 29.2%])
  - **Random Control Expected Recall (Full Video $[0, T]$)**: **5.7%** (95% interval: **[0.0%, 19.0%]**)
  - **Random Control Expected Recall (Post-Warmup Stream $[120, T]$)**: **2.9%** (95% interval: **[0.0%, 9.5%]**)
  - *Finding*: Observed 14.3% event recall falls squarely within the 95% interval of random false-alarm chance, confirming that high motion energy is not a validated detector of incidents.
- **Alert Rate Inside vs. Outside Annotated Events**:
  - **Inside Events**: **13.14 alerts / hr** (95% bootstrap CI: [0.00, 30.75]) across 0.228 h of incident footage (3 alerts).
  - **Outside Events**: **4.88 alerts / hr** (95% bootstrap CI: [0.00, 10.08]) across 0.615 h of non-incident footage (3 alerts).
  - **Event-to-Non-Event Alert Ratio**: **2.69x** (95% bootstrap CI: [0.00, 13.91]).
  - *(Active post-warmup basis: 25.28 / hr inside vs 11.02 / hr outside, ratio 2.29x [0.00, 15.89]).*
- **Pooled False-Alert Rate Per Active Hour**:
  - **Held-Out Test Pool (34 videos: 15 Test Normal + 19 Test Anomaly non-event parts)**:
    * Total false alerts: 5 alerts across 0.4530 active hours (1,630.9 s).
    * **Rate / Active Hour**: **11.04 alerts / active hr** (95% bootstrap CI: **[2.46, 20.97]**) *(4.43 / total hr [0.94, 8.02])*.
  - **All-Video Pool (69 videos: 35 Train Normal + 15 Test Normal + 19 Test Anomaly non-event parts)**:
    * Total false alerts: 5 alerts across 0.7147 active hours (2,572.8 s).
    * **Rate / Active Hour**: **7.00 alerts / active hr** (95% bootstrap CI: **[1.23, 13.99]**) *(2.54 / total hr [0.48, 4.99])*.

#### 4. Single-Window End-to-End Latency Benchmark (Median over 30 Windows on CPU)
- **Decode (8 frames from disk)**: 0.216 s
- **CLIP ViT-B/32 Inference**: 0.645 s
- **StandardScaler**: < 0.001 s
- **KMeans Assignment ($k=10$)**: < 0.001 s
- **Total Latency**: **0.880 s** per window (Mean: 0.916 s, Std: 0.218 s).
- **Difference from earlier 0.56 s/segment benchmark**: The earlier 0.56 s/segment benchmark ran offline with batched processing (`batch_size=64`), where CPU SIMD vectorization and frame prefetching amortized overhead across segments. In contrast, the live path evaluates individual single 8s windows unbatched (batch size = 1, 8 frames), incurring ~0.65s unbatched PyTorch CLIP inference plus frame seek decoding from video containers. During live in-memory camera ingestion via `LiveMonitor`, frames are pushed directly from the ring buffer, bypassing container seek overhead.

#### 5. Credential & Log Security Audit
- Audited `logs/`, `outputs/`, and version control: 0 occurrences of Telegram bot credentials or tokens found.

---

### Stage 12.1 — Live Surveillance Camera Management Foundation

Stage 12.1 introduces enterprise CCTV and IP stream lifecycle management using OpenCV and SQLite.

#### Features
- **Independent Stream Lifecycles**: Each camera runs in an isolated worker thread (`CameraStreamWorker`). A timeout or disconnection on one camera never blocks or crashes other streams.
- **RTSP Password Protection**: All RTSP/HTTP URLs containing credentials (`rtsp://user:pass@host/live`) are masked as `rtsp://user:****@host/live` across all REST API responses and logging.
- **Automatic Reconnection**: Reconnection loop with exponential backoff on frame signal loss or connection failure.
- **Resource Safety**: Guaranteed release of `cv2.VideoCapture` descriptors on disconnect, camera deletion, and application shutdown.
- **SQLite Registry**: Camera configurations and telemetry (`status`, `resolution`, `fps`, `last_seen`) persist in `data/reviews.db`.

#### REST Endpoints
| Method | Path | Description |
|---|---|---|
| `GET` | `/api/live/cameras` | List all registered cameras, online/offline counts, and masked URLs |
| `POST` | `/api/live/cameras` | Register a new surveillance camera (validates slug ID and stream URL) |
| `PUT` | `/api/live/cameras/{camera_id}` | Update camera label, stream URL, or location description |
| `DELETE` | `/api/live/cameras/{camera_id}` | Disconnect and remove camera from SQLite registry |
| `POST` | `/api/live/cameras/{camera_id}/connect` | Connect to camera RTSP stream in background thread |
| `POST` | `/api/live/cameras/{camera_id}/disconnect` | Safely disconnect camera stream and release resources |
| `GET` | `/api/live/cameras/{camera_id}/status` | Query real-time stream status, resolution, and telemetry |

---

## Segmentation rules

| Parameter         | Value                                  |
|-------------------|----------------------------------------|
| Segment length    | 8 s (30 fps default → 240 frames)     |
| Minimum segment   | 4 s (120 frames); shorter tails dropped|
| Max segments/video| 10 (evenly spaced if video is longer) |
| Split             | 70 % train / 30 % test, video-level   |
| Stratification    | by label, seed 42                      |
| Official lists    | UCF-Crime train/test used when matched |

---

## Limitations & Failure Modes

- **Label noise lowers the metrics**: Labels are assigned at the video level, so
  segments with no visible event inherit the category. This label noise caps purity
  and ARI, making reported evaluation metrics conservative lower bounds on true clustering performance.
- **Scene appearance may raise the metrics**: Deep visual embeddings (CLIP) capture semantic
  activity signatures but may also group segments by static background, room geometry, or lighting
  rather than pure incident dynamics.
- **Optical flow's gain is not statistically established**: Paired bootstrap over test videos
  for Combined ($C_{w0.5}$) vs Embeddings alone ($A$) at $k=10$ shows a 95% CI of
  $[-0.0578, +0.0700]$ for purity and $[-0.0521, +0.1177]$ for ARI. Because both intervals
  include zero, the incremental advantage of optical flow over embeddings alone is not statistically significant,
  while flow adds ~0.85s compute latency per segment.
- **Assault and Arrest are weakly separated**: Both categories frequently depict close physical
  human interactions and scuffles in surveillance scenes, leading to mutual confusion across clusters.
- **Inverted cross-video unusualness (observed)**: Distance to nearest cluster centroid yields an
  inverted AUROC of 0.2579 for Normal-vs-anomaly detection on held-out test data, with Normal segments
  having higher mean distance (24.10) to cluster centroids than anomaly categories (20.17–23.25).
- **Within-video unusualness used for ranking only**: Within-video appearance scores (cosine distance to video median embedding, mean distance to non-adjacent windows) have mean AUROCs below 0.5 (0.36–0.40), but their 95% bootstrap CIs include 0.5, indicating they are not significantly different from chance. Within-video motion z-score reaches 0.60 (Assault: 0.79) but its CI also includes 0.5. Under our fixed decision rule (mean AUROC $\ge 0.65$ and CI excluding 0.5), these scores cannot be used as automated alerts and are presented strictly as within-video rankings ("most different from the rest of this video").
- **Only 4 anomaly categories available locally**: Abuse, Arrest, Arson, Assault
  (50 videos each) plus 50 Normal videos — a small subset of the full UCF-Crime dataset.
- **CPU-only environment**: GPU acceleration falls back to batched CPU; runtime scales with dataset size.

---

## Stage 12 — Live Surveillance Camera Management & Real-Time CCTV Streaming

Stage 12 introduces real-time CCTV operations and live surveillance monitoring integrated into the modern web UI.

### Architecture

```
                       ┌────────────────────────┐
                       │  CCTV Stream Manager   │
                       └───────────┬────────────┘
                                   │
               ┌───────────────────┴───────────────────┐
               ▼                                       ▼
    [ Physical RTSP Camera ]               [ Simulated CCTV Feed ]
    rtsp://admin:pass@ip:554/h264          data/raw/**/*.mp4 (read-only)
               │                                       │
               ▼                                       ▼
  Independent CameraStreamWorker          Independent CameraStreamWorker
    - OpenCV VideoCapture handle           - Seamless EOF looping
    - Thread-safe latest-frame cache       - Target FPS pacing & pause/resume
    - Single JPEG encode per frame         - Path traversal protection
    - Reconnection backoff                 - Single JPEG encode per frame
               │                                       │
               └───────────────────┬───────────────────┘
                                   │
                      Condition Variable (Notify)
                                   │
             ┌─────────────────────┼─────────────────────┐
             ▼                     ▼                     ▼
      Browser Viewer 1      Browser Viewer 2      Fullscreen Viewer
     (MJPEG stream chunk)  (MJPEG stream chunk)  (MJPEG stream chunk)
```

### Key Capabilities

1. **Thread-Safe Decoupled Frame Distribution**:
   - `CameraStreamWorker` threads decode and encode each incoming frame to JPEG once.
   - Multiple browser viewers consume the latest frame via `GET /api/live/cameras/{camera_id}/stream` (HTTP `multipart/x-mixed-replace; boundary=frame`) without opening duplicate RTSP sockets or blocking acquisition.
2. **Simulated CCTV Demo Feeds**:
   - Allows held-out surveillance video files from `data/` to stream as continuously looping live CCTV cameras.
   - Supports `POST /api/live/cameras/{id}/pause` and `POST /api/live/cameras/{id}/resume`.
   - Strictly restricted to project `data/` directory to prevent path traversal attacks.
3. **Multi-Camera Grid Layouts**:
   - 1-Cam focus layout, 2-Cam (1x2), 4-Cam (2x2 grid), and 9-Cam (3x3 grid) responsive layouts.
   - High-contrast HUD overlays: Pulsing Live indicator, camera ID, actual calculated FPS, resolution, and location.
4. **Fullscreen Monitoring**:
   - Expand any camera to full viewport overlay with live telemetry HUD and Escape key dismissal.
5. **Security & Credential Protection**:
   - RTSP passwords in stream URLs are automatically masked (`rtsp://admin:****@host:554/live`) across all API responses, database queries, and UI displays.

### Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/live/cameras` | List registered cameras with masked URLs and live telemetry |
| `POST` | `/api/live/cameras` | Register a new RTSP / IP camera |
| `PUT` | `/api/live/cameras/{camera_id}` | Update camera configuration |
| `DELETE` | `/api/live/cameras/{camera_id}` | Disconnect and delete camera from registry |
| `POST` | `/api/live/cameras/{camera_id}/connect` | Start worker thread & connect stream |
| `POST` | `/api/live/cameras/{camera_id}/disconnect` | Safely disconnect stream & release capture handle |
| `GET` | `/api/live/cameras/{camera_id}/status` | Get real-time connection status & telemetry |
| `GET` | `/api/live/cameras/{camera_id}/stream` | Stream live multipart/x-mixed-replace MJPEG feed |
| `POST` | `/api/live/cameras/{camera_id}/pause` | Pause simulated CCTV playback |
| `POST` | `/api/live/cameras/{camera_id}/resume` | Resume simulated CCTV playback |
| `POST` | `/api/live/cameras/demo` | Quick-register and connect simulated CCTV camera |
| `GET` | `/api/live/demo/sources` | List available surveillance video sources (251 files) |
| `POST` | `/api/live/demo/start-all` | Start all simulated demo cameras (RTSP protected) |
| `POST` | `/api/live/demo/stop-all` | Stop all simulated demo cameras (RTSP protected) |
| `POST` | `/api/live/demo/pause-all` | Pause all active simulated cameras |
| `POST` | `/api/live/demo/resume-all` | Resume all paused simulated cameras |
| `POST` | `/api/live/demo/reset` | Reset demo setup to the 4 default perimeter sectors |
| `POST` | `/api/live/cameras/{camera_id}/speed` | Update playback speed multiplier (0.5x, 1x, 1.5x, 2x) |
| `POST` | `/api/live/cameras/{camera_id}/source` | Switch video source file dynamically |

---

## Stage 12.2.1 — Advanced Multi-Camera Simulation System

Stage 12.2.1 delivers an advanced multi-camera simulation engine that provides realistic, multi-sector perimeter CCTV surveillance demonstrations using authentic surveillance footage without requiring physical CCTV hardware.

### 1. Multi-Source Surveillance Video Bank
- **251 distinct video recordings** categorized from `data/` across 5 surveillance categories:
  - `Normal_Videos_for_Event_Recognition` (50 videos)
  - `Assault` (50 videos)
  - `Arrest` (50 videos)
  - `Arson` (50 videos)
  - `Abuse` (51 videos)
- **Path Traversal Protection**: Only verified video files located within `data/` can be registered or streamed.

### 2. Standard 4-Sector CCTV Perimeter Setup
A single-click "4-Sector CCTV Setup" provisioner instantly configures 4 distinct operational feeds:
- `CAM_01` — **North Perimeter Tower** (Normal Sector Surveillance)
- `CAM_02` — **East Outpost Gate** (Arrest Incident Sector)
- `CAM_03` — **South Surveillance Tower** (Assault Incident Sector)
- `CAM_04` — **West Perimeter Checkpoint** (Arrest Incident Sector)

### 3. Global Demo Control Operations
- **Operations Panel**: Global controls to `Start All`, `Stop All`, `Pause All`, `Resume All`, `Reset Demo`, and `Add Demo Camera`.
- **RTSP Stream Safety Guarantee**: Global demo control endpoints strictly operate on simulated cameras (`is_demo = 1`). Physical RTSP cameras are never interrupted or modified by demo operations.
- **Real-Time Telemetry Bar**: Live status pills displaying Total Simulated, Playing, Paused, and Standby camera counts.

### 4. Playback Synchronization & Pause/Resume Bug Fix
- **Root Cause**:
  1. *Stale Event Closure in UI*: The camera card's pause/resume button handler captured `cam.is_paused` by value as `false`. DOM reconciliation updated button text to "Resume" without rebinding the closure, causing subsequent clicks to re-send `/pause`.
  2. *FPS Measurement Skew*: Paused intervals were not deducted from FPS timing windows in `CameraStreamWorker`, resulting in 0 FPS calculations upon resume.
  3. *Thread Condition Sleep*: Worker sleep loops did not immediately awaken on resume.
- **Resolution**:
  - Refactored `handleTogglePauseCamera(cameraId)` to dynamically query state and button dataset attributes.
  - Reset `_fps_meas_start` and frame counters upon `resume()`.
  - Signaled `self._frame_cond.notify_all()` on resume to awaken waiting streamer generators.
  - Upgraded `CameraStreamManager` to use re-entrant locks (`threading.RLock()`) to prevent deadlock during batch lifecycle operations.

### 5. Independent Playback Speed & Source Switching
- **Per-Camera Speed Selectors**: Pills for `0.5x`, `1x`, `1.5x`, `2x` adjust frame sleep timing while maintaining accurate pacing.
- **In-App Source Switcher Modal**: Browse and assign any of the 251 surveillance sources with category filtering directly from the camera card.

### 6. High-Density 9-Camera Grid
- Seamless switching between 1-Cam, 2-Cam, 4-Cam (2x2), and 9-Cam (3x3) surveillance video matrices.
- High-efficiency JPEG encoding ensures sub-5% CPU overhead on 4 feeds and stable frame pacing across 9 simultaneous streams.

### Testing Commands

```powershell
# Run demo system unit tests
python -m pytest tests/test_demo_system.py -v

# Run complete camera management & streaming suite
python -m pytest tests/test_camera_management.py tests/test_streaming.py tests/test_demo_system.py -v

# Run entire SIH26187 test suite (75 tests)
python -m pytest
```

---

## Stage 12.2.2 — Nine-Camera Reliability, Grid Responsiveness & UI Polish

Stage 12.2.2 addresses high-density 9-camera operational stability, eliminates standby classification discrepancies, implements lightweight camera health monitoring, delivers a fully responsive 3x3 multi-camera surveillance grid across all device viewports, and refactors camera cards into a structured 3-section layout.

### 1. Root Cause & Fix for Ninth-Camera Standby Discrepancy

- **Investigated Root Cause**:
  1. *Transient Initialization State*: During batch initialization of 9 cameras, worker threads for simulated local video feeds were still acquiring their initial `cv2.VideoCapture` descriptors when the frontend's 3-second polling interval triggered.
  2. *Naive Classification in Telemetry*: In `web/js/pages/live.js`, the demo telemetry strip calculated `stoppedCams` as `c.status !== 'connected'`. Consequently, any camera briefly in the `"connecting"` state was incorrectly counted as "Standby".
  3. *Binary Status in API*: The backend previously reported only `status: "connected"` or `"disconnected"`.
- **Engineering Resolution**:
  - Added a bounded condition wait (`timeout=0.15s`) in `CameraStreamManager.connect_camera()` for simulated video sources, ensuring local feeds transition to `connected` before returning.
  - Added fine-grained telemetry counters in `GET /api/live/cameras`: `playing_cameras`, `paused_cameras`, `standby_cameras`, `connecting_cameras`, and `error_cameras`.
  - Refactored frontend telemetry parser in `live.js` so connecting/error cameras are never misclassified as standby.
  - Verified: DOM and REST API both report `Total: 9, Online: 9, Playing: 9, Paused: 0, Standby: 0`.

### 2. Lightweight Camera Health Monitoring

Exposes comprehensive real-time diagnostics per camera feed without performance overhead:
- **Endpoint**: `GET /api/live/cameras/{camera_id}/health`
- **Monitored Attributes**:
  - `camera_id` (str) & `camera_name` (str)
  - `connection_state` (`CONNECTED`, `CONNECTING`, `DISCONNECTED`, `ERROR`)
  - `worker_thread_state` (`ALIVE`, `STOPPED`, `TERMINATED`, `NONE`)
  - `video_source_available` (bool)
  - `frame_ingestion_state` (`ACTIVE`, `PAUSED`, `STALLED`, `OFFLINE`)
  - `current_fps` (float)
  - `last_received_frame_timestamp` (float)
  - `current_playback_position` (int frame index)
  - `playback_state` (`PLAYING`, `PAUSED`, `STANDBY`, `ERROR`)
  - `error_message` (optional str)
- **Stall & Failure Detection**:
  - Ingestion stall detected if no new frame arrives within 3.5 seconds while playback is active.
  - Worker thread termination or missing/unreadable video sources automatically flagged as `ERROR`.

### 3. Responsive Surveillance Grid (Desktop, Laptop, Tablet & Mobile)

Enhanced CSS Grid rules in `web/css/style.css` adapt seamlessly across all standard surveillance display viewports:
- **Desktop ($\ge 1200\text{px}$)**: Full 3x3 high-density grid (`repeat(3, minmax(0, 1fr))`) for 9 cameras.
- **Laptop / Tablet Landscape ($900\text{px} - 1200\text{px}$)**: Adaptive 2-column grid (`repeat(2, minmax(0, 1fr))`).
- **Tablet Portrait / Mobile ($< 768\text{px}$)**: Single-column full-width cards (`minmax(0, 1fr)`).
- **Navigation Bar Responsiveness**: Topbar navigation links collapse status text on tablet and convert into a touch-scrollable horizontal tab bar on mobile, guaranteeing zero horizontal page overflow (`scrollWidth <= clientWidth` across all resolutions).
- **Layout Consistency**: Explicit user selections for 1-Cam, 2-Cam, 4-Cam, and 9-Cam layouts remain respected without style conflicts.

### 4. Structured 3-Section Camera Card UI

Every surveillance card is partitioned into three distinct sections:
1. **Top Header**:
   - Camera name with truncation ellipsis.
   - Camera ID badge (`CAM_01`).
   - Dynamic status badge (`SIMULATED LIVE`, `LIVE`, `PAUSED`, `OFFLINE`).
   - Telemetry tag: Stream resolution & actual FPS (`320x240@6.2 fps`).
   - Fullscreen expand button (`⛶`).
2. **Video Area**:
   - Rigid 16:9 aspect ratio (`aspect-ratio: 16 / 9`) container.
   - Deep matte surveillance background (`#05070a`) preventing layout shifts.
   - Letterboxed image rendering (`object-fit: contain`) with zero image distortion or stretching.
3. **Bottom Section**:
   - Location description and frame progression counter (`Frame X / Y`).
   - Video source filename with full path tooltip and quick "Switch" modal button.
   - Playback speed pills (`0.5x`, `1x`, `1.5x`, `2x`).
   - Pause/Resume toggle and management actions (Stop, Edit, Delete).

### 5. Automated Testing & Verification Suite

- **Unit & Regression Suite**: 75 tests passing (`python -m pytest`, 100% pass rate).
- **Automated Viewport Verification**: Executed `scripts/verify_and_screenshot_nine_grid.py`:
  - Desktop ($1920 \times 1080$): `scrollWidth == clientWidth` (0px diff, 0 console errors).
  - Laptop ($1366 \times 768$): `scrollWidth == clientWidth` (0px diff, 0 console errors).
  - Tablet Landscape ($1024 \times 768$): `scrollWidth == clientWidth` (0px diff, 0 console errors).
  - Tablet Portrait ($768 \times 1024$): `scrollWidth == clientWidth` (0px diff, 0 console errors).
  - Mobile ($390 \times 844$): `scrollWidth == clientWidth` (0px diff, 0 console errors).
  - Dashboard routes verified: `#review`, `#metrics`, `#umap`, `#upload`, `#live`.

```powershell
# Run Stage 12.2.2 health and 9-camera tests
python -m pytest tests/test_demo_system.py -k "nine or health or stalled or terminated or missing" -v

# Run full test suite (75 tests)
python -m pytest
```

---

## Stage 12.3.1 — Final Responsive Verification & Real-Time Motion Detection

### 1. Multi-Device Viewport Verification (Zero Overflow)

A comprehensive responsive design verification was executed across 5 standard viewport resolutions:
- **Desktop ($1920 \times 1080$)**: 3-column dense 9-camera surveillance layout (`docs/screenshots/15_nine_camera_responsive_desktop.png`).
- **Laptop ($1366 \times 768$)**: Full card verification displaying letterboxed 16:9 feeds, live telemetry, and zero overflow (`docs/screenshots/18_camera_grid_laptop_full.png`).
- **Tablet Landscape ($1024 \times 768$)**: 2-column adaptive layout (`docs/screenshots/19_camera_grid_tablet.png`).
- **Tablet Portrait ($768 \times 1024$)** & **Mobile ($390 \times 844$)**: Single-column full-width cards with horizontal touch navigation bar (`docs/screenshots/20_camera_grid_mobile_full.png`).

All viewports verified: `scrollWidth == clientWidth` (0 px horizontal overflow, 0 severe console errors).

### 2. Motion Detection Architecture & Decoupled Processing

The motion detection subsystem (`api/motion_detector.py`) is decoupled from MJPEG streaming and RTSP ingestion:
- **`MotionDetector`**: Pure algorithmic OpenCV frame differencing engine.
- **`CameraAnalyticsWorker`**: Dedicated worker thread per active camera feed. Fetches latest ingested frames directly from the existing thread-safe `CameraStreamWorker` buffer via `get_latest_frame()`—**zero duplicate video decodes and zero redundant `cv2.VideoCapture` instances**.
- **`MotionAnalyticsManager`**: Thread-safe orchestrator managing lifecycle across all registered cameras.
- **Controlled Ingestion Rate**: Analysis target rate set to $5.0 \text{ FPS}$ with sub-millisecond compute per frame, ensuring MJPEG streaming remains native at $20\text{--}25 \text{ FPS}$ without frame drops or thread starvation.

### 3. Frame Differencing Algorithm & Parameter Rationale

1. **Spatial Downscaling**: Consecutive frames are downsampled to $320 \times 240$ ($76,800 \text{ pixels}$) to minimize memory bandwidth and guarantee sub-2ms per-frame analysis latency.
2. **Grayscale & Smoothing**: Grayscale conversion followed by a $5 \times 5$ Gaussian kernel ($\sigma=1.0$) to suppress high-frequency camera sensor noise and compression artifacts.
3. **Temporal Differencing**: Absolute pixel difference $\Delta I(x, y) = |I_t(x, y) - I_{t-1}(x, y)|$ computed against the previous timestamped frame.
4. **Binary Thresholding**: Threshold $\tau = 25$ segments significant pixel intensity changes.
5. **Morphological Opening**: $3 \times 3$ elliptical structuring element removes isolated single-pixel salt-and-pepper noise and outdoor illumination flicker.
6. **Contour Extraction & Area Filtering**: Contours smaller than $A_{\min} = 150 \text{ px}$ ($0.2\%$ of frame area) are discarded. Any remaining bounding boxes are classified as valid motion regions.

### 4. REST API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/live/analytics/status` | `GET` | Global motion analytics status (`is_running`, `active_cameras`, `average_analysis_fps`, `motion_detected_count`). |
| `/api/live/cameras/{camera_id}/analytics` | `GET` | Per-camera telemetry (`motion_detected`, `motion_percentage`, `motion_contour_count`, `analysis_fps`, `latency_ms`). |
| `/api/live/analytics/start` | `POST` | Start motion analytics workers across connected surveillance cameras. |
| `/api/live/analytics/stop` | `POST` | Stop motion analytics workers and reset camera motion states. |
| `/api/live/cameras/{camera_id}/analytics/preview` | `GET` | Real-time motion visualization JPEG (`type=annotated` with bounding boxes or `type=mask`). |
| `/api/live/cameras/{camera_id}/frame` | `GET` | Single latest JPEG frame snapshot. Avoids browser HTTP/1.1 socket pool exhaustion in dense 9-camera grids. |

### 5. Live Monitor UI Integration

- **Global Analytics Control Strip**:
  - `Start Analytics` (▶️) and `Stop Analytics` (⏹️) global buttons.
  - Status badge: `ACTIVE` (cyan) / `INACTIVE` (slate gray).
  - Real-time aggregate telemetry: `Analyzed Feeds: 9`, `⚡ Motion Active: N`, `Rate: 5 fps`.
- **Per-Camera Card Motion Telemetry**:
  - Motion Status Badge in header: `CLEAN` (green `#10b981`), `MOTION` (amber `#f59e0b`), `INACTIVE` (gray `#94a3b8`), `ERROR` (red `#ef4444`). **Amber is strictly used for motion detection; red is never used to imply a security incident**.
  - Footer Telemetry: `⚡ Motion: X.X% (N reg) @ Y.Y fps`.
  - Motion Preview Button: Opens high-resolution modal overlay with toggles between annotated bounding box feeds and binary motion masks.

### 6. Performance Benchmarking Results

Measured on 9 simultaneous active simulated surveillance feeds:
- **Baseline Streaming CPU**: $20.0\% - 32.0\%$ system load (streaming only, no analytics).
- **Active Analytics CPU**: Process load remains highly stable with minimal compute overhead; frame differencing runs in **$1.14\text{--}1.95 \text{ ms}$ per frame**.
- **Memory Footprint**: Python working set memory increased by only $+78.3 \text{ MB}$ ($899.9 \text{ MB} \to 978.2 \text{ MB}$) across all 9 analytics workers.
- **Analysis Frame Rate**: Sustained average rate of **$4.9\text{--}5.0 \text{ FPS}$** per camera without blocking MJPEG streams.
- **Socket Efficiency**: Using `/frame` snapshots for 9-camera grid eliminates browser HTTP/1.1 6-connection socket exhaustion, ensuring zero stalled API requests or dropped feeds.

### 7. Scientific & Operational Limitations

- **Unsupervised Activity Detection**: Frame differencing measures pixel-level spatial luminance changes over time. It is **not** a semantic object detector, classifier, or security intrusion detection system.
- **Environmental Factors**: Wind-blown foliage, outdoor lighting shifts, headlight sweeps, or camera vibration can induce transient pixel differences.
- **Surveillance Intent**: Designed as an upstream activity triage tool to identify dynamic regions for downstream clustering, review reduction, and feature extraction (Stages 1–11.5).

```powershell
# Run Stage 12.3.1 unit tests (10 tests)
python -m pytest tests/test_motion_detector.py -v

# Run full test suite (85 tests)
python -m pytest
```

---

## Stage 12.3.2 — Motion Energy Calculation & Temporal Activity Analysis

Stage 12.3.2 extends the Stage 12.3.1 motion detection pipeline into a quantitative temporal analytics engine that measures movement intensity, calculates multi-timeframe moving averages, classifies activity trends, and tracks continuous motion duration across all connected surveillance feeds.

### 1. Motion Energy Calculation Engine (`api/motion_energy.py`)

The quantitative motion energy is computed mathematically by `MotionEnergyCalculator`:
- **Spatial Coverage ($S$)**: Ratio of changed pixels to frame area, scaled to $[0.0, 1.0]$:
  $$S = \min\left(1.0, \frac{\text{motion\_percentage}}{20.0}\right)$$
- **Motion Intensity ($I$)**: Normalized average difference of active pixels:
  $$I = \frac{\text{mean\_difference}}{255.0}$$
- **Normalized Motion Energy ($E$)**: Monotonic, strictly bounded score in $[0.0, 100.0]$:
  $$E = \min\left(100.0, (0.6 \times S + 0.4 \times I) \times 100.0\right)$$
- **Spatial Region Metrics**: Contour count, total contour area, largest region area, average region area, and region spatial density ($\text{total\_area} / \text{frame\_area}$).
- **Intensity Classification (Configurable 4-Tier)**:
  - `Minimal`: $0.0 \le E \le 5.0$ (Emerald Green `#10b981`)
  - `Low`: $5.0 < E \le 20.0$ (Cyan `#06b6d4`)
  - `Moderate`: $20.0 < E \le 50.0$ (Amber `#f59e0b`)
  - `High`: $50.0 < E \le 100.0$ (Vibrant Orange `#f97316`)
  > **Strict Design Rule**: High motion energy is styled with orange `#f97316`. Red (`#ef4444`) is strictly reserved for hardware/stream errors and is never used for motion levels to prevent false alarm perception.

### 2. Temporal Activity Analyzer (`api/motion_energy.py`)

The `TemporalActivityAnalyzer` maintains independent rolling activity histories per camera:
- **Bounded Rolling History**: Thread-safe `collections.deque` capped at 300 samples (~60 seconds at $5 \text{ FPS}$). Memory is strictly $O(1)$ bounded.
- **Moving Averages**: Rolling averages computed across 5s, 15s, 30s, and 60s windows:
  $$\text{MA}_{w} = \frac{1}{|S_w|} \sum_{s \in S_w} E_s \quad \text{where } (t_{\text{now}} - t_s) \le w$$
- **Activity Trend Classification**:
  - `INCREASING` ($\uparrow$): $\text{MA}_{5s} - \text{MA}_{15s} \ge 2.5$
  - `DECREASING` ($\downarrow$): $\text{MA}_{5s} - \text{MA}_{15s} \le -2.5$
  - `STABLE` ($\rightarrow$): $|\text{MA}_{5s} - \text{MA}_{15s}| < 2.5$
  - `INSUFFICIENT_DATA` ($\text{—}$): Fewer than 10 samples in buffer.
- **Duration Tracking**:
  - `continuous_motion_duration`: Active seconds of contiguous movement (resets to 0.0s when motion ceases).
  - `active_time_60s`: Total active time within the 60s window.
  - `state_transitions`: Count of transitions between clean and active states.
- **Statistical Variability**: Mean energy, standard deviation, minimum, maximum, and energy range ($E_{\max} - E_{\min}$).

### 3. REST API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/api/live/cameras/{camera_id}/motion-energy` | `GET` | Current motion percentage, normalized energy score (0–100), intensity classification, and spatial region stats. |
| `/api/live/cameras/{camera_id}/activity-history?window={15\|30\|60}` | `GET` | Chronological array of timestamped activity samples for the requested time window. |
| `/api/live/cameras/{camera_id}/activity-summary` | `GET` | Moving averages (5s, 15s, 30s, 60s), activity trend, duration metrics, and variability statistics. |
| `/api/live/analytics/system-summary` | `GET` | System-wide aggregates: average energy, active feeds count, highest activity camera, increasing activity count. |
| `/api/live/analytics/history/reset` | `POST` | Safely resets activity history for a specific camera or all cameras without restarting video streams. |

### 4. Live Monitor UI Enhancements

- **System-Wide Analytics Summary Panel**: 4 KPI cards displaying Average System Motion Energy, Active Movement Feeds, Highest Activity Camera, and Increasing Activity Trend Feeds.
- **Enhanced Camera Cards**:
  - Normalized Motion Energy Progress Bar ($0\text{--}100\%$) with dynamic intensity color fill.
  - Quantitative energy value, intensity pill (`Minimal`, `Low`, `Moderate`, `High`), trend badge, and continuous movement duration timer.
  - Dedicated `📊 Stats` button opening the Detailed Camera Analytics Modal.
- **Temporal Activity Timeline (`#temporal-plotly-chart`)**:
  - Interactive rolling Plotly timeline with dark theme styling.
  - Feed selector dropdown ("All Active Cameras" or specific single feed).
  - Window selector pills (`15s`, `30s`, `60s`) and global history reset button.
- **Detailed Camera Analytics Modal (`#camera-analytics-modal`)**:
  - Deep-dive telemetry: current energy, intensity, trend, continuous motion, active time in 60s.
  - Moving averages grid (5s, 15s, 30s, 60s).
  - Statistical variability table (mean, std dev, min, max, range).
  - Embedded mini Plotly history chart displaying 60s trajectory.
  - Per-camera history reset button.

### 5. Automated Verification & Benchmarks

- **Automated Tests**: 107 tests passing (`tests/test_motion_energy.py`, `tests/test_temporal_activity.py`, `tests/test_motion_detector.py`, etc.).
- **Benchmarking Across 9 Simulated Feeds**:
  - Baseline CPU (Streaming only): $11.0\%$ system load.
  - Active CPU (Streaming + Temporal Analytics): $19.0\%$ system load.
  - Memory: $1001.2 \text{ MB}$ total Python working set memory (bounded deque prevents memory growth).
  - Activity Summary Request Latency: **$3.19 \text{ ms}$** per camera.
- **Responsive Viewport Verification**: Verified zero horizontal overflow across 5 standard resolutions ($1920\times 1080$, $1366\times 768$, $1024\times 768$, $768\times 1024$, $390\times 844$).
- **Console Log Verification**: 0 severe browser console errors.
- **Artifact Screenshots Captured**:
  - `docs/screenshots/24_motion_energy_camera_cards.png`
  - `docs/screenshots/25_temporal_activity_chart.png`
  - `docs/screenshots/26_camera_activity_details.png`
  - `docs/screenshots/27_nine_camera_analytics_dashboard.png`

```powershell
# Run Stage 12.3.2 unit tests
python -m pytest tests/test_motion_energy.py tests/test_temporal_activity.py -v

# Run verification & performance benchmark
python scripts/verify_temporal_analytics.py

# Run full test suite (123 tests)
python -m pytest
```

---

## Stage 12.3.3 — Adaptive Motion Anomaly Detection & Baseline Learning

Stage 12.3.3 introduces an adaptive statistical baseline learning engine and robust anomaly scoring system that learns the normal motion profile of each individual camera feed over time and detects statistical deviations without hardcoded thresholds.

### 1. Adaptive Baseline Learning Engine (`api/motion_baseline.py`)

Every registered surveillance feed maintains an independent, thread-safe `CameraBaselineTracker` managed by `MotionBaselineManager`:
- **Exponential Moving Average (EMA)**:
  $$\text{EMA}(t) = \alpha X(t) + (1-\alpha)\text{EMA}(t-1)$$
  where $\alpha = 0.05$ by default.
- **Rolling Statistical Moments**: Maintains a rolling window buffer ($N=300$) of motion energy values, computing rolling median, Standard Deviation ($\sigma$), and Median Absolute Deviation:
  $$\text{MAD} = \text{median}(|X_i - \text{median}(X)|)$$
- **Normal Activity Range**:
  $$[\max(0.0, \text{median} - 2\cdot\text{MAD}),\; \min(100.0, \text{median} + 2\cdot\text{MAD})]$$
  *Zero-MAD Numerical Fallback*: If $\text{MAD} < 0.001$ (e.g. static scenes), falls back to $[\max(0.0, \text{median} - 2\max(\sigma, 0.5)), \min(100.0, \text{median} + 2\max(\sigma, 0.5))]$ to prevent division-by-zero or collapsed ranges.
- **Learning State Machine**:
  - `INITIALIZING`: $N < 10$ samples (insufficient data).
  - `LEARNING`: $10 \le N < 60$ samples (building statistical confidence).
  - `READY`: $N \ge 60$ samples (fully learned baseline).
  - `PAUSED`: Camera playback is frozen; baseline updating is suspended.
- **Statistical Confidence**: $\min(1.0, N / 60.0)$.
- **High-Outlier Damping**: When an incoming observation exhibits Robust $Z > 4.5$, its learning rate is damped by $5\times$ ($\alpha_{\text{outlier}} = \alpha / 5.0$) to prevent rapid baseline drift and baseline poisoning from anomalous activity.

### 2. Motion Anomaly Scoring Engine (`api/motion_anomaly.py`)

Deviations from learned baselines are quantified using the scale-invariant Robust Z-score:
$$\text{Robust Z} = \frac{0.6745 \cdot (X - \text{Median})}{\text{MAD}}$$
- **Safe Zero-MAD Handling**: If $\text{MAD} < 0.001$, falls back to $(X - \text{Mean}) / \sigma$; if both are $< 0.001$, falls back to $(X - \text{Median}) / 0.5$.
- **Deviation Level Classifications**:
  - `NORMAL`: $|Z| < 2.0$ — within expected variation (Green `#10b981`).
  - `LOW_DEVIATION`: $2.0 \le |Z| \le 3.0$ — minor statistical elevation (Cyan `#06b6d4`).
  - `MODERATE_DEVIATION`: $3.0 < |Z| \le 4.5$ — significant activity departure (Amber `#f59e0b`).
  - `HIGH_DEVIATION`: $|Z| > 4.5$ — extreme statistical outlier (Orange `#f97316`).
  - *Strict Design Mandate*: The system never uses red for motion or anomaly levels.
- **Engineering Disclaimer**: Statistical anomaly $\neq$ security incident. The system strictly labels deviations as statistical observations, never claiming automated detection of intrusions, violence, or security breaches.

### 3. Temporal Anomaly Validation & Event Lifecycle (`api/anomaly_events.py`)

To distinguish sustained scene changes from transient noise:
- **Temporal Persistence Validation**: Requires $K \ge 3$ consecutive anomalous frames before marking `SUSTAINED_DEVIATION` and registering an anomaly event. Isolated spikes remain `TRANSIENT_DEVIATION` without event spam.
- **Recovery Hysteresis**: Requires $R \ge 3$ consecutive normal frames before marking `RECOVERED` then returning to `NORMAL`.
- **Event Lifecycle**:
  $$\text{ACTIVE} \longrightarrow \text{RECOVERED} \longrightarrow \text{ACKNOWLEDGED}$$
- **SQLite Persistence**: Events are logged to table `anomaly_events` in `data/reviews.db` using asynchronous, non-blocking background threads to avoid contention with video decoding pipelines.

### 4. REST API Endpoints

- `GET /api/live/cameras/{camera_id}/baseline` — Learned baseline metrics, median, MAD, range, confidence.
- `GET /api/live/cameras/{camera_id}/anomaly` — Current anomaly assessment, Robust Z-score, level, state.
- `GET /api/live/cameras/{camera_id}/anomaly/history?window=60` — Rolling anomaly assessment samples.
- `GET /api/live/analytics/anomalies/summary` — Multi-camera system-wide anomaly statistics.
- `GET /api/live/analytics/anomalies?limit=25` — Query active and recent anomaly events.
- `POST /api/live/analytics/anomalies/{event_id}/acknowledge` — Acknowledge an anomaly event.
- `POST /api/live/cameras/{camera_id}/baseline/reset` — Reset learned baseline for a single camera.
- `POST /api/live/analytics/baselines/reset` — Reset baselines across simulated feeds (`confirm: true`).

### 5. Verification & Benchmarking Artifacts

- **Automated Tests**: 123 passed, 0 failures across full pytest suite (`tests/test_motion_baseline.py`, `tests/test_motion_anomaly.py`, `tests/test_anomaly_events.py`).
- **Performance Benchmarks**:
  - Baseline (9 cameras streaming, no analytics): CPU ~28%, RAM ~897 MB.
  - Active (9 cameras streaming + analytics + baseline + anomaly): CPU ~33%, RAM ~976 MB.
  - Average Baseline Endpoint Latency: 2.64 ms across 9 cameras.
  - Average Anomaly Endpoint Latency: 3.11 ms across 9 cameras.
- **Responsive Layout Verification**: Zero horizontal overflow across all 5 viewports (1920x1080, 1366x768, 1024x768, 768x1024, 390x844); 0 browser console errors.
- **Documentation Screenshots**:
  - `docs/screenshots/28_baseline_learning_dashboard.png`: Adaptive baseline learning dashboard across cameras.
  - `docs/screenshots/29_motion_anomaly_detection.png`: Motion anomaly detection with Robust Z-score and deviation level badges.
  - `docs/screenshots/30_anomaly_timeline.png`: Temporal motion timeline with baseline median dashed line and shaded normal range band.
  - `docs/screenshots/31_anomaly_event_management.png`: Anomaly event management panel showing active/recent events and acknowledgement controls.
  - `docs/screenshots/32_nine_camera_anomaly_dashboard.png`: Full nine-camera surveillance grid with complete anomaly telemetry.

```powershell
# Run Stage 12.3.3 unit tests
python -m pytest tests/test_motion_baseline.py tests/test_motion_anomaly.py tests/test_anomaly_events.py -v

# Run verification & performance benchmark
python scripts/verify_motion_anomaly.py

# Run full test suite (123 tests)
python -m pytest
```

---

## Stage 12.3.4 — Multi-Camera Spatial Correlation & Cross-Camera Activity Tracking

Stage 12.3.4 introduces a spatial and temporal correlation engine that models relationships between CCTV camera feeds, calculates mathematically bounded correlation scores, and detects multi-camera activity sequences across operator-defined surveillance topologies.

### 1. Camera Adjacency Topology Network (`api/camera_topology.py`)

A directed graph representation defines spatial relationships between surveillance cameras:
- **Node Configuration**: Every registered CCTV camera acts as a vertex in the spatial topology graph.
- **Directed Edges (`CameraRelationship`)**:
  - `source_camera_id` $\rightarrow$ `target_camera_id`
  - **Relationship Type**: `ADJACENT_SECTOR`, `PERIMETER_CONTINUATION`, `OVERLAPPING_FOV`, `CHOKEPOINT_PATH`, `OUTPOST_INTERSECTION`.
  - **Expected Travel Time Window**: $[t_{\min}, t_{\max}]$ in seconds (e.g. $3\text{s}$–$45\text{s}$).
  - **Relationship Confidence**: $C_{\text{rel}} \in [0.1, 1.0]$.
  - **Bidirectional Support**: Convenience helper to add reciprocal directed edges.
- **SQLite Persistence**: Edges persist in table `camera_topology` in `data/reviews.db` with thread-safe async writes.
- **Default 9-Camera Seed**: Automatically initializes 10 realistic perimeter links connecting `CAM_01` through `CAM_09` if the database table is empty.

### 2. Cross-Camera Correlation Scoring Engine (`api/cross_camera_correlation.py`)

When motion or anomaly onset is detected at camera $A$ and subsequent motion occurs at camera $B$, the engine computes a composite correlation score $S_{\text{corr}} \in [0, 100]$:

$$S_{\text{corr}} = C_{\text{rel}} \cdot \Big( 0.40 \cdot S_{\text{temporal}} + 0.25 \cdot S_{\text{energy}} + 0.15 \cdot S_{\text{duration}} + 0.20 \cdot S_{\text{anomaly}} \Big)$$

- **1. Temporal Proximity Score ($S_{\text{temporal}}$)**:
  - If $\Delta t = t_B - t_A \in [t_{\min}, t_{\max}]$: $S_{\text{temporal}} = 100.0$.
  - If $\Delta t < t_{\min}$: $S_{\text{temporal}} = \max\Big(0.0, 100.0 \cdot \big(1 - \frac{t_{\min} - \Delta t}{W}\big)\Big)$ where $W = 30\text{s}$.
  - If $\Delta t > t_{\max}$: $S_{\text{temporal}} = \max\Big(0.0, 100.0 \cdot \big(1 - \frac{\Delta t - t_{\max}}{W}\big)\Big)$.
  - Falls to $0.0$ when arrival occurs beyond the tolerance window.
- **2. Motion Energy Similarity ($S_{\text{energy}}$)**:
  $$S_{\text{energy}} = \max\Big(0.0, 100.0 \cdot \big(1 - \frac{|E_A - E_B|}{\max(E_A, E_B, 1.0)}\big)\Big)$$
- **3. Duration Consistency ($S_{\text{duration}}$)**:
  $$S_{\text{duration}} = \max\Big(0.0, 100.0 \cdot \big(1 - \frac{|D_A - D_B|}{\max(D_A, D_B, 1.0)}\big)\Big)$$
- **4. Statistical Anomaly Synergy ($S_{\text{anomaly}}$)**:
  Measures whether both cameras exhibit concurrent statistical deviations ($|Z| \ge 2.0$); scales from $35\%$ for normal background activity up to $100\%$ when both cameras experience high statistical anomalies.
- **Unlinked Camera Penalty**: For camera pairs without configured topology links, $C_{\text{rel}} = 0.35$, preventing spurious correlations across disconnected sectors.

### 3. Multi-Hop Sequence State Machine

Candidate movement trajectories evolve through an explicit lifecycle state machine:
- `POSSIBLE_SEQUENCE`: Motion observed on source camera; awaiting arrival at connected successor within travel time window.
- `INCOMPLETE_SEQUENCE`: Movement detected on successor camera but elapsed travel time was marginally out-of-window or successor activity ended prematurely.
- `COMPLETED_SEQUENCE`: Activity successfully traversed one or more hops with arrival within expected travel time window ($S_{\text{corr}} \ge 50.0$).
- `EXPIRED_SEQUENCE`: Expected travel time window plus tolerance window closed without any successor activity.

### 4. REST API Endpoints

- `GET /api/live/analytics/correlation/summary` — Aggregate cross-camera correlation statistics and KPIs.
- `GET /api/live/analytics/correlation/events` — Query multi-camera correlation sequences (filterable by `status` and `limit`).
- `GET /api/live/analytics/correlation/events/{event_id}` — Detailed event breakdown with hops and score components.
- `GET /api/live/cameras/{camera_id}/correlations` — Query correlation sequences involving a specific camera.
- `GET /api/live/analytics/correlation/topology` — Export camera adjacency graph nodes and directed edges.
- `POST /api/live/analytics/correlation/topology` — Add or update a directed edge in the topology.
- `PUT /api/live/analytics/correlation/topology/{relationship_id}` — Update travel time constraints or confidence.
- `DELETE /api/live/analytics/correlation/topology/{relationship_id}` — Remove an edge from the topology.
- `POST /api/live/analytics/correlation/events/{event_id}/acknowledge` — Operator acknowledgement of a sequence.

### 5. UI Dashboard Components (`web/js/pages/live.js`, `web/css/style.css`)

- **Interactive SVG Topology Network (`#topology-network-svg`)**:
  - Displays monitored cameras as interactive vertices with live activity highlights.
  - Draws directed edges with arrowheads and travel time window badges ($[t_{\min}, t_{\max}]$).
- **Correlation KPI Cards**:
  - Active Correlated Sequences (in progress).
  - Completed Multi-Hop Sequences (validated).
  - High Correlation Sequences ($S \ge 75$).
  - Top Correlated Path and score.
- **Correlated Sequences Feed (`#correlation-sequences-container`)**:
  - Displays camera hop progression badges (e.g. `CAM_01 ➔ CAM_02 ➔ CAM_03`).
  - Status pills: `POSSIBLE` (Cyan `#06b6d4`), `INCOMPLETE` (Amber `#f59e0b`), `COMPLETED` (Orange `#f97316`), `EXPIRED` (Slate `#64748b`).
  - Score badge (0–100) and 4-component breakdown bar visualizing temporal, energy, duration, and anomaly proportions.
  - Operator Acknowledge button with live confirmation.
- **Topology Configuration Modal (`#topology-config-modal`)**:
  - Modal allowing operators to review active sector links, remove edges, and define new directed links with travel time windows and confidence levels.
- **Strict Design Rule**: Absolutely **NO RED** in the surveillance UI. Green (`#10b981`), Cyan (`#06b6d4`), Amber (`#f59e0b`), and Orange (`#f97316`) are used exclusively.

### 6. Scientific & Operational Disclaimers

> [!IMPORTANT]
> **Operational Boundary Notice**:
> Multi-camera spatial correlation indicates temporal sequencing, motion energy similarity, continuous duration consistency, and statistical anomaly synergy across calibrated physical sectors.
> **Temporal correlation does NOT establish that the same person, vehicle, or physical object appeared across multiple cameras.** The platform strictly avoids facial recognition, biometric identification, or person re-identification (Re-ID) claims.
>
> $$\text{Motion Detection} \neq \text{Statistical Anomaly} \neq \text{Temporal Correlation} \neq \text{Object Identity} \neq \text{Confirmed Incident}$$

### 7. Verification & Benchmarking Artifacts

- **Automated Tests**: **136 passed, 0 failures** across the full pytest suite:
  - `tests/test_camera_topology.py` (10 tests)
  - `tests/test_cross_camera_correlation.py` (8 tests)
  - `tests/test_activity_sequences.py` (8 tests)
  - `tests/test_correlation_api.py` (3 tests)
  - All 107 prior unit tests in `tests/` pass with 100% regression stability.
- **Performance Benchmarks Across 9 Simultaneous Feeds**:
  - Baseline CPU (Streaming only): $11.0\%$ system load.
  - Active CPU (Streaming + Motion Analytics + Correlation Engine): $20.0\%$ system load.
  - Python Working RAM: $993.3\text{ MB}$ stable memory.
  - Endpoint Latencies:
    - `/api/live/analytics/correlation/summary`: **$2.18\text{ ms}$**
    - `/api/live/analytics/correlation/topology`: **$3.02\text{ ms}$**
    - `/api/live/analytics/correlation/events`: **$2.57\text{ ms}$**
    - `/api/live/cameras/CAM_01/correlations`: **$2.45\text{ ms}$**
- **Responsive Viewport Verification**: 0px horizontal overflow across all 5 standard viewports ($1920\times 1080$, $1366\times 768$, $1024\times 768$, $768\times 1024$, $390\times 844$).
- **Browser Console Check**: 0 severe console errors.
- **Artifact Screenshots**:
  - `docs/screenshots/33_camera_topology.png`: Monitored camera adjacency topology map.
  - `docs/screenshots/34_cross_camera_correlation.png`: Correlated activity sequence feed with scores and breakdown bars.
  - `docs/screenshots/35_activity_sequence_timeline.png`: Activity sequence timeline and multi-camera section.
  - `docs/screenshots/36_multi_camera_correlation_dashboard.png`: Full multi-camera correlation dashboard with live grid.

```powershell
# Run Stage 12.3.4 unit tests
python -m pytest tests/test_camera_topology.py tests/test_cross_camera_correlation.py tests/test_activity_sequences.py tests/test_correlation_api.py -v

# Run verification & performance benchmark
python scripts/verify_cross_camera_correlation.py
```

---

## Stage 12.3.5 — Correlation Validation, Calibration & Operational Reliability

Stage 12.3.5 introduces an empirical validation framework, false correlation diagnostic engine, and calibration management system that mathematically validates, diagnoses, and calibrates the cross-camera spatial correlation pipeline across 8 synthetic test scenarios.

### 1. Architectural Principles & Scientific Disclaimers

The Stage 12.3.5 architecture adheres strictly to operational boundaries:
1. **Conceptual Separation**:
   $$\text{Motion Detection} \neq \text{Statistical Anomaly} \neq \text{Temporal Correlation} \neq \text{Object Identity} \neq \text{Confirmed Incident}$$
2. **Strict Identity Boundary**: Temporal sequence association measures correlated activity transitions across sector topology. It **does NOT perform biometric identification, face recognition, or person re-identification (Re-ID)**.
3. **Synthetic Validation Labeling**: All benchmark results are explicitly labeled as synthetic reference evaluations verifying software correctness. They are **never presented as real-world operational surveillance accuracy**.

```
                           Controlled Synthetic Scenarios
                     ┌────────────────────────────────────────┐
                     │ 8 Synthetic Temporal/Spatial Sequences │
                     └───────────────────┬────────────────────┘
                                         ▼
                     ┌────────────────────────────────────────┐
                     │ Controlled Validation Framework        │
                     │  - Isolated In-Memory Engine Execution │
                     │  - Exact Mathematical Metric Engine    │
                     │  - SQLite Benchmark History Log        │
                     └───────────────────┬────────────────────┘
                                         │
               ┌─────────────────────────┼────────────────────────┐
               ▼                         ▼                        ▼
    ┌─────────────────────┐   ┌─────────────────────┐  ┌─────────────────────┐
    │ 2x2 Confusion Matrix│   │ False Correlation   │  │ Correlation         │
    │  - True Positives   │   │ Diagnostic Engine   │  │ Calibration Manager │
    │  - False Positives  │   │  - Rejection Codes  │  │  - 7 Parameters     │
    │  - True Negatives   │   │  - Root Cause Rules │  │  - Boundary Checks  │
    │  - False Negatives  │   │  - Pair Inspector   │  │  - Reset-to-Default │
    └─────────────────────┘   └─────────────────────┘  └─────────────────────┘
```

---

### 2. Controlled Synthetic Scenarios Suite

The validation framework runs 8 synthetic test scenarios with ground-truth classifications:

| Scenario ID | Name | Pattern / Injected Profile | Expected Outcome | Classification |
|---|---|---|---|:---:|
| `SCENARIO_1_VALID_SEQUENTIAL` | Valid Sequential Transit | Sequential activity across CAM_01 ➔ CAM_02 ➔ CAM_03 with 10s hop delays within topology window | `CORRELATED_SEQUENCE` | **TP** |
| `SCENARIO_2_SIMULTANEOUS_ACTIVITY` | Simultaneous Multi-Sector Activity | Co-occurring motion burst across CAM_01 and CAM_02 ($\Delta t < 2.0\text{s}$) rejecting handover | `NO_CORRELATION` | **TN** |
| `SCENARIO_3_DELAYED_ACTIVITY` | Delayed Activity Beyond Window | Arrival at CAM_02 45s after CAM_01, exceeding maximum transit window | `NO_CORRELATION` | **TN** |
| `SCENARIO_4_ISOLATED_ACTIVITY` | Isolated Single-Camera Motion | Activity on CAM_01 with no successor transitions across topology | `NO_CORRELATION` | **TN** |
| `SCENARIO_5_REPEATED_ACTIVITY` | Repeated Activity on Same Camera | High-frequency activity bursts on CAM_01 suppressed by deduplication | `NO_CORRELATION` | **TN** |
| `SCENARIO_6_REVERSE_SEQUENCE` | Reverse Topological Sequence | Movement against directed topology flow (CAM_03 ➔ CAM_02 ➔ CAM_01) | `NO_CORRELATION` | **TN** |
| `SCENARIO_7_UNRELATED_ACTIVITY` | Unrelated Activity in Disconnected Sector | Activity on CAM_01 and CAM_09 with no topological adjacency link | `NO_CORRELATION` | **TN** |
| `SCENARIO_8_INCOMPLETE_SEQUENCE` | Incomplete Activity Sequence | Transit starts CAM_01 ➔ CAM_02 but stalls before reaching minimum hops or expires | `NO_CORRELATION` | **TN** |

---

### 3. Exact Mathematical Formulations

All benchmark metrics incorporate division-by-zero protection:

- **Precision (Positive Predictive Value)**:
  $$\text{Precision} = \begin{cases} \frac{TP}{TP + FP} & \text{if } TP + FP > 0 \\ 0.0 & \text{otherwise} \end{cases}$$
- **Recall (Sensitivity / True Positive Rate)**:
  $$\text{Recall} = \begin{cases} \frac{TP}{TP + FN} & \text{if } TP + FN > 0 \\ 0.0 & \text{otherwise} \end{cases}$$
- **$F_1$-Score (Harmonic Mean)**:
  $$F_1 = \begin{cases} \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} & \text{if } \text{Precision} + \text{Recall} > 0 \\ 0.0 & \text{otherwise} \end{cases}$$
- **False Positive Rate (FPR)**:
  $$\text{FPR} = \begin{cases} \frac{FP}{FP + TN} & \text{if } FP + TN > 0 \\ 0.0 & \text{otherwise} \end{cases}$$
- **Average Detection Delay**:
  $$\text{Delay} = \frac{1}{N_{pos}} \sum_{i=1}^{N_{pos}} \Delta t_i$$
- **Sequence Completion Rate**:
  $$\text{Completion Rate} = \frac{N_{completed}}{N_{pos}}$$

---

### 4. False Correlation Diagnostic Engine

When cross-camera activity transitions fail correlation criteria, the diagnostic engine isolates root causes:

- `SIMULTANEOUS_ACTIVITY`: Transit delta is below minimum physical travel time ($\Delta t < t_{min}$). Indicates parallel movement or global environmental triggers (wind, lighting).
- `TEMPORAL_MISMATCH`: Elapsed delta exceeds maximum sector travel time plus matching window ($\Delta t > t_{max} + W$).
- `WEAK_TOPOLOGY_RELATIONSHIP`: Directed adjacency is absent, disabled, or below confidence threshold.
- `ENERGY_MISMATCH`: Movement signatures exhibit disparate motion intensities ($>70\%$ relative delta).
- `INSUFFICIENT_EVIDENCE`: Activity magnitude fails statistical validity (motion energy $< 4.0$ or Robust $Z < 1.8$).
- `NORMAL_CORRELATION`: Sequential activity satisfies transit window and energy profile consistency.

---

### 5. Correlation Calibration Management

Parameters can be adjusted in real time via REST API or the UI configuration editor with boundary enforcement and SQLite persistence:

| Parameter | Allowed Range | Default Value | Description |
|---|:---:|:---:|---|
| `temporal_matching_window` | $5.0 - 120.0\,\text{s}$ | $30.0\,\text{s}$ | Maximum elapsed window for linear decay matching |
| `expected_min_travel_time` | $0.0 - 300.0\,\text{s}$ | $2.0\,\text{s}$ | Minimum transit threshold; faster transitions rejected as simultaneous |
| `expected_max_travel_time` | $5.0 - 600.0\,\text{s}$ | $30.0\,\text{s}$ | Maximum expected transit duration between adjacent sectors |
| `correlation_confidence_threshold` | $10.0 - 100.0\,\%$ | $50.0\,\%$ | Minimum score required to promote candidate sequence |
| `min_sequence_length` | $1 - 10\,\text{hops}$ | $2\,\text{hops}$ | Minimum sector hops required for sequence classification |
| `sequence_expiration_timeout` | $10.0 - 600.0\,\text{s}$ | $60.0\,\text{s}$ | Inactivity timeout before candidate tracking chain expires |
| `duplicate_suppression_window` | $5.0 - 300.0\,\text{s}$ | $30.0\,\text{s}$ | Deduplication suppression window preventing duplicate chains |

---

### 6. REST API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/live/analytics/validation/summary` | High-level validation KPIs (Precision, Recall, F1, FPR, Delay, Completion) |
| `GET` | `/live/analytics/validation/results` | Detailed per-scenario evaluations (TP/FP/TN/FN) and confusion matrix |
| `GET` | `/live/analytics/validation/history` | Historical validation runs from SQLite (`limit` query parameter) |
| `POST` | `/live/analytics/validation/run` | Executes on-demand 8-scenario controlled synthetic validation suite |
| `GET` | `/live/analytics/validation/config` | Current correlation calibration configuration parameters |
| `PUT` | `/live/analytics/validation/config` | Updates calibration parameters with boundary enforcement |
| `POST` | `/live/analytics/validation/config/reset` | Resets calibration parameters back to factory defaults |
| `GET` | `/live/analytics/correlation/diagnostics` | Evaluates pair-wise camera transitions for false correlation root causes |

---

### 7. Verification & UI Dashboards

```powershell
# Run Stage 12.3.5 unit and integration tests (25 tests)
python -m pytest tests/test_correlation_validation.py tests/test_correlation_calibration.py tests/test_correlation_diagnostics.py tests/test_validation_api.py -v

# Run verification, benchmarks, and Selenium screenshot capture across 5 viewports
python scripts/verify_correlation_validation.py
```

Captured verification screenshots:
- `docs/screenshots/37_correlation_validation_dashboard.png`: Full validation dashboard panel with disclaimer, KPIs, confusion matrix, and scenarios table.
- `docs/screenshots/38_validation_confusion_matrix.png`: 2x2 validation confusion matrix showing TP, FP, TN, FN.
- `docs/screenshots/39_correlation_diagnostics.png`: Diagnostics panel with diagnostic codes and pair inspector.
- `docs/screenshots/40_calibration_configuration.png`: Calibration configuration sliders and form controls.

---

## Stage 12.3.6 — Environmental Robustness & Real-World Scenario Evaluation

Stage 12.3.6 introduces a rigorous, controlled environmental robustness evaluation framework to quantify algorithm stability and recovery kinetics under diverse physical and digital perturbations.

> [!IMPORTANT]
> **Scientific Evaluation Boundary**: All environmental perturbation evaluations operate on synthetic scenes or video frames in-memory with isolated component instances. Synthetic perturbation metrics measure algorithmic resilience and software correctness; they do **NOT** represent real-world meteorological or operational surveillance accuracy. Strict boundaries prohibit biometric identity, facial recognition, and person Re-ID.

### 1. 10 Controlled Environmental Scenarios

| Scenario | Category | Description | Primary Metric |
|---|---|---|---|
| `SUDDEN_ILLUMINATION_CHANGE` | Illumination | Sudden global brightness step across frame | False Anomaly Rate & Recovery Time |
| `GRADUAL_LIGHTING_CHANGE` | Illumination | Continuous illumination ramp (dawn/dusk transition) | Baseline Adaptation Duration |
| `LOW_LIGHT_CONDITIONS` | Illumination | Low scene luminance with Gaussian sensor grain | Motion Noise Resilience |
| `CAMERA_VIBRATION` | Mechanical | Structural vibration jitter along pole axes | High-aspect contour suppression |
| `BACKGROUND_MOVEMENT` | Environmental | Repetitive foliage/tree branch swaying in sub-region | False positive motion rate |
| `RAIN_LIKE_DISTURBANCE` | Meteorological | Angled translucent precipitation streaks across frame | Contours count dispersion |
| `REPEATED_MOTION_BURSTS` | Periodic | Intermittent pulsed activity (e.g. rotating radar/beacon) | Baseline dampening stability |
| `FRAME_DROP_FEED_INTERRUPTION` | Network | Frame drops and transport delivery stalling | Ingestion latency classification |
| `COMPRESSION_DEGRADATION` | Compression | Low-bitrate JPEG blockiness and quantization noise | Quantization noise floor |
| `MIXED_CONDITIONS` | Compound | Combined low-light, wind vibration, and rain streaks | Overall suite robustness score |

### 2. Standardized Camera Health States

Every camera feed worker telemetry is mapped to five operational health classifications:
- `HEALTHY` (Emerald `#10b981`): Active ingestion at nominal frame rate ($\ge 10\,\text{fps}$), thread alive, no delivery stalls.
- `DEGRADED` (Amber `#f59e0b`): Low frame rate ($< 10\,\text{fps}$) or waiting for initial frame packets.
- `STALLED` (Orange `#f97316`): Ingestion halted, no frame packets delivered for $> 3.5\,\text{s}$.
- `RECONNECTING` (Cyan `#06b6d4`): Reconnection thread attempting handshake with video source.
- `DISCONNECTED` (Slate `#64748b`): Worker stopped or camera set to standby.

### 3. Baseline Recovery Kinetics & Adaptation

Evaluates exponential moving average (EMA) baseline resilience during and after perturbations:
- **Baseline Adaptation Duration**: Time (s) required for baseline tracker to stabilize at new ambient activity level.
- **Peak Baseline Deviation ($\Delta$ EMA)**: Maximum deviation in motion energy observed during disturbance.
- **Re-Stabilization Time**: Elapsed time from perturbation cessation until normal anomaly scoring resumes ($\le 4.0\,\text{s}$ operational target).

### 4. REST API Reference (Stage 12.3.6)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/live/analytics/robustness/summary` | Overall robustness KPIs (Score, Passed, FMR, FAR, Recovery, Latency) |
| `GET` | `/live/analytics/robustness/scenarios` | Specifications for all 10 environmental perturbation scenarios |
| `GET` | `/live/analytics/robustness/history` | Historical evaluation runs persisted in SQLite (`limit` parameter) |
| `POST` | `/live/analytics/robustness/run` | Executes on-demand 10-scenario environmental evaluation suite |
| `GET` | `/live/analytics/robustness/diagnostics` | Real-time environmental diagnostic indicators for active feeds |
| `GET` | `/live/analytics/robustness/camera-health` | Standardized health states (HEALTHY, DEGRADED, STALLED, RECONNECTING, DISCONNECTED) |
| `GET` | `/live/analytics/robustness/config` | Environmental robustness configuration parameters |
| `PUT` | `/live/analytics/robustness/config` | Updates environmental evaluation configuration settings |

### 5. Verification & Dashboards

```powershell
# Run Stage 12.3.6 unit and integration tests (22 tests)
python -m pytest tests/test_environmental_scenarios.py tests/test_environmental_robustness.py tests/test_baseline_recovery.py tests/test_camera_health_reliability.py tests/test_robustness_api.py -v

# Run verification, benchmarks, and Selenium screenshot capture across 5 viewports
python scripts/verify_environmental_robustness.py

# Run full repository test suite (183 tests)
python -m pytest
```

Captured verification screenshots:
- `docs/screenshots/41_environmental_robustness_dashboard.png`: Full Stage 12.3.6 dashboard with disclaimer, KPIs, scenario comparison, and camera health.
- `docs/screenshots/42_environmental_scenario_comparison.png`: 10-Scenario performance table with FMR, FAR, baseline deviation, and latency.
- `docs/screenshots/43_baseline_recovery_analysis.png`: Adaptive baseline recovery kinetics and deviation metrics cards.
- `docs/screenshots/44_camera_health_reliability.png`: Standardized camera health grid (HEALTHY, DEGRADED, STALLED, RECONNECTING, DISCONNECTED) with diagnostic indicators.

---

## Stage 12.3.7 — ROI Intelligence & Spatial Motion Filtering

Stage 12.3.7 introduces Region of Interest (ROI) Intelligence and Spatial Motion Filtering to the video analytics pipeline. Surveillance operators can define arbitrary polygon regions within individual camera fields of view to partition feeds into monitored zones, excluded background noise buffers, and prioritized activity areas.

### 1. Architectural Highlights
- **Resolution-Independent Normalized Coordinates**: All polygon vertices are stored as normalized floats in the unit interval $[0.0, 1.0]$. This ensures coordinates remain invariant across stream resolutions (360p, 720p, 1080p, 4K) and analysis rasterization dimensions.
- **Strict Polygon Validation & Self-Intersection Rejection**:
  - Minimum 3 vertices, maximum 32 vertices.
  - Coordinate bounds check ($0.0 \le x, y \le 1.0$).
  - Minimum normalized polygon area $> 0.0005$ (rejects degenerate and sub-pixel lines).
  - Strict segment-segment intersection rejection: non-adjacent edges cannot cross or self-intersect.
- **Four Standardized Region Types**:
  1. `MONITORED` (Emerald Green `#10b981`): Active zone where motion must be detected, quantified, and tracked.
  2. `EXCLUDED` (Orange `#f97316`): Environmental suppression zone (e.g. swaying trees, roads, flags, water) where motion is strictly masked out.
  3. `HIGH_PRIORITY` (Amber `#f59e0b`): High-sensitivity sector where motion is given higher weighting factor.
  4. `LOW_PRIORITY` (Cyan `#06b6d4`): Secondary perimeter zone with down-weighted sensitivity.
  *(Strict adherence to design system: zero red UI elements).*
- **Overlap Priority Rules**:
  - Excluded priority: $M_{\text{eff}} = M_{\text{mon}} \land (\neg M_{\text{exc}})$.
  - Any pixel covered by an enabled `EXCLUDED` region is strictly forced to 0 (no motion), even if overlapping a `MONITORED` zone.
  - If one or more `MONITORED` zones exist, all pixels outside monitored zones are masked to 0.
  - If only `EXCLUDED` zones exist, the remainder of the full frame is monitored.
- **Independent Per-ROI Quantitative Analytics**:
  - Each ROI maintains its own rolling 120-sample temporal activity buffer.
  - Metrics tracked per ROI: motion energy (sensitivity-weighted), percentage, active duration, activity trend (`INCREASING`, `DECREASING`, `STABLE`), baseline deviation, and intensity.
- **Thread-Safe Mask Caching**: OpenCV uint8 polygon masks are cached using a composite key `(camera_id, roi_id, width, height, version, enabled)`. Edits or version bumps automatically invalidate cache entries.
- **Interactive Web UI**:
  - Camera card header displays dynamic ROI count badge pills.
  - Interactive ROI drawing modal with live snapshot canvas, coordinate feedback, vertex undo/clear/close polygon controls, region type pills, sensitivity slider, and configured ROI management list.

### 2. Operational Boundaries & Ethical Disclaimer
> [!IMPORTANT]
> - Unsupervised spatial motion filtering only.
> - **Zero Facial Recognition, Biometric Identification, or Person Re-ID**.
> - Strictly preserves the distinction: Motion Detection $\ne$ Statistical Anomaly $\ne$ Temporal Correlation $\ne$ Confirmed Incident.

### 3. REST API Reference (Stage 12.3.7)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/live/cameras/{camera_id}/rois` | List all configured ROIs for a camera (`enabled_only` optional query param) |
| `POST` | `/live/cameras/{camera_id}/rois` | Create a new validated ROI for a camera |
| `GET` | `/live/cameras/{camera_id}/rois/analytics` | Retrieve real-time independent quantitative analytics for all configured ROIs |
| `POST` | `/live/cameras/{camera_id}/rois/preview` | Generate live snapshot with test ROI overlay for interactive drawing |
| `GET` | `/live/cameras/{camera_id}/rois/{roi_id}` | Retrieve details and polygon definition of a specific ROI |
| `PUT` | `/live/cameras/{camera_id}/rois/{roi_id}` | Update properties (name, polygon, region_type, sensitivity, enabled) |
| `DELETE` | `/live/cameras/{camera_id}/rois/{roi_id}` | Delete a configured ROI |
| `POST` | `/live/cameras/{camera_id}/rois/{roi_id}/enable` | Enable an existing ROI |
| `POST` | `/live/cameras/{camera_id}/rois/{roi_id}/disable` | Disable an existing ROI |

### 4. Verification & Dashboards

```powershell
# Run all 6 Stage 12.3.7 ROI test suites (30 tests)
python -m pytest tests/test_roi_manager.py tests/test_roi_polygon_validation.py tests/test_spatial_motion_filter.py tests/test_roi_analytics.py tests/test_roi_api.py tests/test_roi_environmental_integration.py -v

# Run verification, benchmarks, and Selenium screenshot capture across 5 viewports
python scripts/verify_roi_intelligence.py

# Run full repository test suite (213 tests)
python -m pytest
```

Captured verification screenshots:
- `docs/screenshots/45_roi_configuration_editor.png`: Interactive ROI modal with drawing canvas, coordinate status, region type selector pills, sensitivity slider, and configured ROI list.
- `docs/screenshots/46_roi_spatial_overlay.png`: Live camera feeds with active polygon overlays (emerald monitored, orange excluded, boundary lines, vertices).
- `docs/screenshots/47_roi_activity_analytics.png`: Live monitor camera cards displaying ROI count badges and quantitative metrics.
- `docs/screenshots/48_roi_environmental_filtering.png`: Spatial motion filtering under environmental disturbances.

---

## Stage 12.3.8 — ROI-Aware Anomaly Intelligence & Spatial Event Localization

Stage 12.3.8 extends the spatial Region of Interest (ROI) capabilities of Stage 12.3.7 into an intelligent, localized anomaly detection and event management platform. It combines independent per-ROI adaptive baseline learning, robust statistical deviation scoring, temporal persistence verification, deduplicated SQLite event lifecycle tracking, and ROI-localized multi-camera handover correlation.

### 1. Architectural Highlights

#### A. Independent Adaptive Baseline Learning per ROI
- Each configured spatial region maintains its own isolated `ROIBaselineTracker`, completely decoupling high-traffic perimeter corridors from low-noise watchtower fields.
- **Statistical Formulas**:
  $$\text{Median} = \text{median}(X)$$
  $$\text{MAD} = \text{median}\left(\left|X_i - \text{median}(X)\right|\right)$$
  $$\text{Robust } Z\text{-Score} = \frac{x - \text{median}}{1.4826 \cdot \max(\text{MAD}, 0.5)}$$
  $$\text{Normal Activity Bounds} = \left[\max(0, \text{median} - 2.5 \cdot \text{denom}), \text{median} + 2.5 \cdot \text{denom}\right]$$
- **Version Safety & Auto-Reset**: When an operator modifies or resizes an ROI geometry (incrementing `roi_version`), the tracker resets cleanly, preventing stale historical statistics from corrupting new spatial configurations.
- **Excluded Zone Suppression**: Enabled `EXCLUDED` zones are mathematically suppressed from baseline learning, maintaining a constant zero noise floor.

#### B. Strict Separation of Metrics
1. **Raw Physical Measurement ($E_{\text{raw}}$)**: Unweighted OpenCV pixel differencing and contour energy.
2. **Operational Priority Score ($S_{\text{op}}$)**: Scaled by operator sensitivity ($E_{\text{raw}} \cdot \text{Sensitivity}$) for triage queue sorting.
3. **Statistical Anomaly Significance ($Z$)**: Strictly unweighted Robust Z-score against the region's historical baseline, preserving mathematical KaTeX integrity.
4. **Restraint Guarantee**: High-priority region activity elevates operator operational ranking but **never** converts an unsupervised statistical deviation into an automatic confirmed incident.

#### C. Temporal Persistence & Event Lifecycle Management
- **Temporal States**: `NORMAL` $\to$ `TRANSIENT_DEVIATION` $\to$ `SUSTAINED_DEVIATION` $\to$ `RECOVERED`.
- **Transient Suppression**: Spurious deviations lasting $< 3$ consecutive frames remain classified as `TRANSIENT_DEVIATION` and never create alarm noise.
- **Sustained Promotion**: Requires $\ge 3$ consecutive anomalous samples to transition to `SUSTAINED_DEVIATION` and emit a persistent event.
- **Single-Event Deduplication**: Ongoing continuous activity updates the active event's duration, peak energy, and current Z-score rather than flooding the database with duplicate rows.
- **Automatic Recovery**: After $\ge 5$ consecutive normal frames, the event transitions to `RECOVERED` with recorded duration.
- **Persistence & Audit Trail**: Persisted asynchronously in SQLite table `roi_anomaly_events` (`data/reviews.db`), supporting operator acknowledgement (`ACKNOWLEDGED`), call-sign tracking, and verification notes.

#### D. ROI-Localized Multi-Camera Handover Correlation
- Cross-camera activity candidates dynamically capture `source_roi_id`, `source_roi_name`, `target_roi_id`, and `target_roi_name`.
- Handover transitions are evaluated against calibrated topology edges and expected transit times.
- Excluded zone activity is strictly blocked from driving cross-camera sequence promotions.

#### E. 10-Scenario Synthetic Validation Suite
Deterministic synthetic evaluation benchmark (`ROIAwareValidationSuite`) executes 10 controlled scenarios:
1. `SCENARIO_1_MONITORED_MOTION`: Precision & recall under target movement.
2. `SCENARIO_2_EXCLUDED_MOTION`: Zero false positive alarm suppression in excluded buffer.
3. `SCENARIO_3_HIGH_PRIORITY_MOTION`: High sensitivity detection latency.
4. `SCENARIO_4_LOW_PRIORITY_MOTION`: Controlled low sensitivity response.
5. `SCENARIO_5_SIMULTANEOUS_MONITORED_EXCLUDED`: Clean isolation of simultaneous target and noise.
6. `SCENARIO_6_ROI_CONFIG_MODIFICATION`: Baseline reset upon ROI version change.
7. `SCENARIO_7_ROI_SENSITIVITY_ADAPTATION`: Sensitivity modification handling.
8. `SCENARIO_8_MULTI_CAMERA_ROI_SEQUENCE`: Cross-camera sequence handover with ROI localization.
9. `SCENARIO_9_DUPLICATE_ANOMALY_SUPPRESSION`: Single-event lifecycle deduplication across 15 sustained frames.
10. `SCENARIO_10_BASELINE_RECOVERY`: Kinetic return to normal baseline following activity cessation.

### 2. Operational Boundaries & Ethical Disclaimer

> [!IMPORTANT]
> - **Zero Facial Recognition, Biometric Identification, or Person Re-ID**: The system operates exclusively on unsupervised pixel motion and statistical energy distributions.
> - **No Automatic Interventions**: An anomaly is a statistical deviation requiring human verification; the system enforces the operational boundary:
>   $$\text{Motion Detection} \ne \text{Statistical Anomaly} \ne \text{Temporal Correlation} \ne \text{Confirmed Incident}$$
> - **Color System Compliance**: Strictly zero red UI elements. Status palette uses Emerald Green (`#10b981`), Cyan (`#06b6d4`), Amber (`#f59e0b`), and Orange (`#f97316`).

### 3. REST API Reference (Stage 12.3.8)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/live/cameras/{camera_id}/rois/{roi_id}/baseline` | Retrieve real-time independent statistical baseline for an ROI |
| `POST` | `/live/cameras/{camera_id}/rois/{roi_id}/baseline/reset` | Controlled baseline reset for an individual ROI |
| `GET` | `/live/cameras/{camera_id}/rois/{roi_id}/anomaly` | Retrieve latest statistical anomaly evaluation for a specific ROI |
| `GET` | `/live/cameras/{camera_id}/rois/{roi_id}/anomaly/history` | Retrieve recent anomaly assessment history for a specific ROI |
| `GET` | `/live/analytics/roi-anomalies/summary` | Aggregate summary of ROI anomalies, events, and baselines system-wide |
| `GET` | `/live/analytics/roi-anomalies/events` | List recent persistent ROI anomaly events with status and region filters |
| `GET` | `/live/analytics/roi-anomalies/events/{event_id}` | Retrieve full details and explanation for a specific event |
| `POST` | `/live/analytics/roi-anomalies/events/{event_id}/acknowledge` | Acknowledge an ROI anomaly event with operator name and notes |
| `GET` | `/live/analytics/roi-correlation/summary` | Aggregate summary of cross-camera correlations involving localized ROIs |
| `GET` | `/live/analytics/roi-correlation/events` | List recent multi-camera correlations with spatial ROI annotations |
| `POST` | `/live/analytics/roi-anomalies/validation/run` | Execute the 10-scenario synthetic ROI validation suite |

### 4. Verification & Testing

```powershell
# Run all Stage 12.3.8 test suites (28 tests)
python -m pytest tests/test_roi_baseline.py tests/test_roi_anomaly.py tests/test_roi_event_management.py tests/test_roi_correlation.py tests/test_roi_anomaly_api.py tests/test_roi_aware_validation.py -v

# Run verification script, benchmarks, and headless Selenium capture across 5 viewports
python scripts/verify_roi_anomaly_intelligence.py

# Run complete repository test suite (241 tests)
python -m pytest
```

Captured verification screenshots:
- `docs/screenshots/49_roi_anomaly_dashboard.png`: Wide overview showing the 8 KPI cards, responsive layout, and real-time ROI anomaly telemetry.
- `docs/screenshots/50_roi_baseline_visualization.png`: Focused view of Per-Camera ROI Baseline & Deviation Meters showing Robust Z-scores, median, MAD, and normal ranges.
- `docs/screenshots/51_roi_event_inspector.png`: Modal inspector displaying active/recovered event telemetry, raw vs operational vs statistical scores, operator explanation, and acknowledgement form.
- `docs/screenshots/52_roi_cross_camera_correlation.png`: Multi-camera surveillance grid with active ROI localization and handover tracking.

---

## Stage 12.3.9 — End-to-End System Validation, Performance Optimization & Operational Reliability

Stage 12.3.9 delivers a rigorous end-to-end integration, performance optimization, and operational reliability hardening for the complete real-time video analytics platform. It incorporates a formal 12-item architecture audit, memory/CPU optimizations, latency micro-instrumentation, a dedicated System Performance & Operational Health Panel in the Web UI, and a 17-test end-to-end regression validation covering 15 demanding edge-case scenarios.

### 1. Performance Optimization & Architecture Hardening

#### A. Architecture Audit & Identified Bottlenecks
A comprehensive 12-dimension architecture audit (`architecture_audit.md`) evaluated frame lifecycle, spatial mask caching, HTTP polling overhead, SQLite concurrency, correlation graph scaling, baseline memory stability, and degradation paths.

Key optimizations applied:
1. **Zero-Copy Frame Lifecycle**: Replaced defensive frame copying with zero-copy queries (`worker.get_latest_frame(copy=False)`) during downstream analytics routines, eliminating redundant heap allocations under 9 cameras.
2. **Versioned Spatial Mask Memoization**: `SpatialMotionFilter` caches composite effective masks and static pixel counts per `(camera_id, roi_version)`. Geometry is computed once upon operator creation/edit and reused indefinitely, reducing ROI processing overhead from $O(N_{\text{rois}})$ polygon renders down to $O(1)$ Bitwise-AND operations.
3. **Aggregated Batch Analytics Polling**: Added `GET /api/live/analytics/roi-anomalies/cameras-overview` to batch-fetch all camera ROI meters in a single HTTP transaction, eliminating up to 45 individual client requests per second.
4. **SQLite Concurrency & WAL Mode**: Configured `PRAGMA journal_mode=WAL;` and `PRAGMA busy_timeout=5000;` on SQLite connection pools, preventing thread lock contention between worker event ingestion and UI audit queries.
5. **Worker Isolation & Adaptive Frame Skipping**: Independent background worker threads with bounded 60-frame ring buffers prevent streaming pipeline lockups even under artificial 200 ms downstream latency.

#### B. Multi-Camera Scalability Benchmark (Consistent psutil Process RSS Scope)
Measured on production test host (Windows, 9 simultaneous simulated CCTV feeds, dedicated FastAPI server process):
- **1 Camera**: 5.0 FPS | CPU: 22.4% | Avg RSS: 584.3 MB (Peak: 585.9 MB) | VMS: 1267.2 MB | Pipeline Latency (Mean): 22.60 ms | P95: 40.10 ms
- **3 Cameras**: 15.0 FPS | CPU: 18.9% | Avg RSS: 662.3 MB (Peak: 667.6 MB) | VMS: 1382.3 MB | Pipeline Latency (Mean): 24.70 ms | P95: 45.97 ms
- **6 Cameras**: 29.9 FPS | CPU: 20.1% | Avg RSS: 758.1 MB (Peak: 761.2 MB) | VMS: 1478.7 MB | Pipeline Latency (Mean): 29.00 ms | P95: 51.92 ms
- **9 Cameras**: 44.9 aggregate FPS | CPU: 19.8% | Avg RSS: 853.0 MB (Peak: 856.3 MB) | VMS: 1580.4 MB | Pipeline Latency (Mean): 30.90 ms | P95: 55.93 ms

### 2. Full Pipeline Latency Micro-Instrumentation & Timing Boundaries

The platform strictly separates two distinct timing scopes:
1. **Algorithmic Processing Latency (4.75 ms / frame)**: Measures pure active CPU execution time across pipeline stages (differencing: 2.10 ms, ROI masking: 0.45 ms, baseline updates: 0.12 ms, anomaly scoring: 0.08 ms, SQLite event persistence: 0.85 ms, API serialization: 1.10 ms).
2. **End-to-End Pipeline Latency (22.60 ms – 30.90 ms / frame)**: Measures wall-clock elapsed time from frame decode epoch in `CameraStreamWorker` through queue buffering, analytics dispatch, database update, and payload delivery (P95 bounded at 55.93 ms at 9 cameras, well within the 200 ms real-time frame budget).

Exposed via `GET /api/live/diagnostics/performance` and visualized directly on the surveillance dashboard.

### 3. System Performance & Operational Health Web Dashboard

The Live Monitor UI includes a dedicated **System Performance & Operational Health** panel featuring:
- **6 Real-Time Metric Badges**: Aggregate FPS, Host CPU %, Process RAM (RSS), SQLite Status, Active Workers, and Pipeline Latency.
- **Segmented Latency Bar**: Visual breakdown of pipeline stages color-coded with the operational palette.
- **Diagnostics Refresh Trigger**: Operator-initiated cache diagnostic polling.
- **Responsive Guarantee**: Zero horizontal overflow (`0px`) across Desktop (1920x1080), Laptop (1366x768), Tablet (1024x768, 768x1024), and Mobile (390x844 verified with Chrome DevTools Protocol `window.innerWidth === 390` and `clientWidth === 390`).

### 4. 15-Scenario Comprehensive Validation Suite

Automated end-to-end integration tests (`tests/test_e2e_system_validation.py`) verify the system under complex operational edge cases:
1. **SCENARIO 1 — High Motion Load across 9 Cameras**: Sustained 9-camera saturation without memory leakage or thread starvation.
2. **SCENARIO 2 — Zero Motion & Uniform Black Frames**: Noise-free baseline stability with zero false-positive anomaly events.
3. **SCENARIO 3 — Rapid Illumination Step Changes**: High-energy global transient suppression with graceful baseline adaptation.
4. **SCENARIO 4 — Camera Worker Crash & Rapid Restart**: Automatic worker recovery without corrupting rolling buffers or database locks.
5. **SCENARIO 5 — Dynamic ROI Geometry Modification**: Version bump triggers immediate baseline buffer reset and mask cache invalidation.
6. **SCENARIO 6 — Dynamic Sensitivity Retuning**: Operational priority score updates instantaneously while raw baseline remains mathematically unskewed.
7. **SCENARIO 7 — Network Disconnection & Frame Starvation**: Worker handles repeated `None` frames gracefully without crashing analytics loops.
8. **SCENARIO 8 — Spatial Occlusions & Overlapping ROIs**: Multiple overlapping monitored regions compute isolated independent baselines.
9. **SCENARIO 9 — Degenerate ROIs (Single-Pixel / Extreme Aspect Ratios)**: Resilient coordinate clamping and zero-area division prevention.
10. **SCENARIO 10 — Multi-Camera Sequential Handover**: Accurate traversal tracking across calibrated topology edges.
11. **SCENARIO 11 — High Event Volume Saturation**: Deduplication engine maintains single-event lifecycle during sustained alarms.
12. **SCENARIO 12 — Database Reboot & Cold Start Persistence**: Events and operator audit notes survive system restarts cleanly.
13. **SCENARIO 13 — 200+ Frame Long-Running Drift Stability**: Rolling median/MAD buffers remain strictly bounded without memory growth.
14. **SCENARIO 14 — Corrupted & Zero-Dimension Frames**: OpenCV error-trapping drops unparseable data without service interruption.
15. **SCENARIO 15 — High Latency Graceful Degradation**: Artificial 200 ms downstream latency causes controlled frame dropping rather than deadlock.

### 5. Operational Boundaries & Ethical Disclaimer

> [!IMPORTANT]
> - **Strictly Zero Facial Recognition, Biometric Identification, or Person Re-ID**: The system operates exclusively on unsupervised pixel motion and statistical energy distributions.
> - **Metric Separation Principle**:
>   $$\text{Motion Detection} \ne \text{Statistical Anomaly} \ne \text{Temporal Correlation} \ne \text{Confirmed Incident}$$
> - **Zero Red UI Elements**: The interface exclusively utilizes Emerald Green (`#10b981`), Cyan (`#06b6d4`), Amber (`#f59e0b`), Orange (`#f97316`), and Slate.

### 6. REST API Reference (Stage 12.3.9 Additions)

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/live/diagnostics/performance` | Microsecond latency breakdown, CPU/RAM telemetry, FPS, and SQLite health |
| `GET` | `/live/analytics/roi-anomalies/cameras-overview` | Batched overview of all active camera ROI deviation meters in a single call |

### 7. Verification & Testing

```powershell
# Run the 17-scenario End-to-End System Validation Suite
python -m pytest tests/test_e2e_system_validation.py -v

# Run the system benchmark, scalability profiler, and Selenium headless verification
python scripts/verify_system_performance_reliability.py

# Run full project regression suite (274 tests passed)
python -m pytest
```

Captured verification screenshots:
- `docs/screenshots/53_system_performance_diagnostics.png`: Wide 1920x1080 view showing the System Performance & Operational Health Panel, 6 KPI cards, and microsecond latency breakdown.
- `docs/screenshots/54_e2e_pipeline_validation.png`: Comprehensive Live Monitor view with 9-camera operational feeds and active ROI deviation meters.
- `docs/screenshots/55_multi_roi_handover_inspector.png`: Modal inspection of multi-camera handover correlation and active event telemetry.
- `docs/screenshots/56_operational_health_dashboard.png`: Mobile viewport (390x844) proving zero horizontal overflow (`0px`) and responsive layout.

---

## Citation

```
@inproceedings{sultani2018real,
  title     = {Real-world Anomaly Detection in Surveillance Videos},
  author    = {Sultani, Waqas and Chen, Chen and Shah, Mubarak},
  booktitle = {Proceedings of the IEEE Conference on Computer Vision
               and Pattern Recognition (CVPR)},
  year      = {2018}
}
```
