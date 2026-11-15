# System Architecture & Technical Design Specification
## SIH26187 — Intelligent Video Analytics Platform for Border Surveillance

---

## 1. System Overview & Operational Context

The SIH26187 platform is an intelligent surveillance analytics system designed for border security and perimeter monitoring operations under the aegis of the Ministry of Home Affairs. The system operates on a dual-paradigm architecture:
1. **Historical Video Structure Discovery**: Unsupervised clustering of surveillance video segments using deep representation embeddings (CLIP/ViT) to group repetitive activity patterns and identify centroid-nearest representative clips for human operators (achieving an 82.3% review workload reduction).
2. **Real-Time Multi-Camera Streaming & Localized Anomaly Analytics**: Simultaneous multi-camera CCTV simulation (up to 9 streams), spatial Region of Interest (ROI) intelligence, adaptive per-ROI statistical baseline learning, temporal persistence verification, and cross-camera topological correlation.

---

## 2. Complete End-to-End Pipeline Architecture

```mermaid
flowchart TD
    subgraph Ingestion ["1. Video Ingestion Layer"]
        C1["CCTV Stream 1<br/>(RTSP / MP4 Source)"]
        C2["CCTV Stream 2<br/>(RTSP / MP4 Source)"]
        CN["CCTV Stream 9<br/>(RTSP / MP4 Source)"]
        W1["CameraWorker 1<br/>(Thread-Safe Ring Buffer)"]
        W2["CameraWorker 2<br/>(Thread-Safe Ring Buffer)"]
        WN["CameraWorker 9<br/>(Thread-Safe Ring Buffer)"]
        C1 --> W1
        C2 --> W2
        CN --> WN
    end

    subgraph Motion ["2. Computer Vision & Motion Differencing"]
        FR["Zero-Copy Frame Acquisition"]
        DIFF["OpenCV Diff: Grayscale + Gaussian Blur + Morph Opening"]
        CONTOUR["Contour Extraction & Bounding Boxes"]
        W1 -.-> FR
        W2 -.-> FR
        WN -.-> FR
        FR --> DIFF --> CONTOUR
    end

    subgraph ROI ["3. Spatial ROI Intelligence"]
        POLY["Normalized ROI Polygons<br/>(Monitored, Excluded, High/Low)"]
        MASK["Memoized Composite Binary Mask Engine<br/>(Version-Keyed O(1) Bitwise-AND)"]
        FILTER["Spatial Motion Energy Isolation<br/>(Monitored vs Excluded Suppression)"]
        POLY --> MASK
        CONTOUR --> FILTER
        MASK --> FILTER
    end

    subgraph Baseline ["4. Adaptive Statistical Baseline Engine"]
        BUF["Fixed Circular Buffer (maxlen=120)"]
        MED["Median: median(X)"]
        MAD["MAD: median(|Xi - median(X)|)"]
        Z["Robust Z-Score: (x - median) / (1.4826 * max(MAD, 0.5))"]
        FILTER --> BUF --> MED & MAD --> Z
    end

    subgraph EventLifecycle ["5. Temporal State Machine & SQLite Persistence"]
        SM["Persistence Verification<br/>(Transient: <3 frames | Sustained: >=3 frames)"]
        EVT["Event Manager & Deduplication<br/>(ACTIVE -> RECOVERED -> ACKNOWLEDGED)"]
        SQL["SQLite WAL Mode<br/>(reviews.db: roi_anomaly_events)"]
        Z --> SM --> EVT --> SQL
    end

    subgraph Correlation ["6. Cross-Camera Topological Correlation"]
        TOPO["Calibrated Camera Topology<br/>(Adjacency Graph & Travel Windows)"]
        MATCH["Temporal & Spatial Proximity Matcher<br/>(Source ROI -> Target ROI Handover)"]
        CORR_EVT["Multi-Camera Activity Sequence"]
        EVT --> MATCH
        TOPO --> MATCH --> CORR_EVT
    end

    subgraph Delivery ["7. Diagnostics & Web Dashboard"]
        API["FastAPI REST Endpoints<br/>(WAL Concurrency & Batch Latency Diagnostics)"]
        DASH["Responsive Web UI<br/>(Vanilla JS + CSS, 0px Overflow, Zero Red Elements)"]
        OP["Human Surveillance Operator Review"]
        SQL --> API
        CORR_EVT --> API
        API --> DASH --> OP
    end
```

---

## 3. Core Component Specifications

### 3.1. Offline Structure Discovery & Centroid-Nearest Representative Selection
- **Implementation**: `clustering/cluster.py`, `eval/evaluate.py`, `api/main.py`
- **Feature Embedding**: 512-dimensional normalized visual representations generated via Vision Transformer (ViT-B/32 via OpenAI CLIP).
- **Unsupervised Clustering**: K-Means clustering ($k=10$) fitted strictly on the training partition of 605 UCF-Crime segments.
- **Representative Selection**: Identifies the **centroid-nearest representative clip** ($m_k$) that minimizes the Euclidean distance to the cluster mean vector:
  $$m_k = \arg\min_{x \in S_k} \|x - \boldsymbol{\mu}_k\|_2$$
- **Mathematical Distinction**: A true medoid is formally defined as $m_k^* = \arg\min_{x_i \in S_k} \sum_{x_j \in S_k} d(x_i, x_j)$. The platform implementation computes the centroid-nearest sample for computational efficiency ($O(N \cdot D)$ vs $O(N^2 \cdot D)$), providing equivalent operational utility by selecting the most visually central recording of each cluster.

### 3.2. CameraStreamWorker & Video Ingestion Layer
- **Implementation**: `api/camera_manager.py`
- **Mechanism**: Dedicated background daemon threads operating per camera feed.
- **Buffer Management**: Fixed 60-frame thread-safe ring buffer (`collections.deque(maxlen=60)`) protected by mutual exclusion locks (`threading.Lock`).
- **Zero-Copy Optimization**: Consumers query frames using `worker.get_latest_frame(copy=False)` for downstream analytics, avoiding redundant heap allocations.
- **Graceful Degradation**: Drops intermediate frames if consumer processing lags behind target FPS, preventing memory accumulation.

### 3.3. Motion Detection & Quantitative Energy Engine
- **Implementation**: `api/motion_detector.py`, `api/motion_energy.py`
- **Differencing**: Grayscale conversion, $5 \times 5$ Gaussian blur, absolute frame differencing, and binary Otsu/fixed thresholding.
- **Morphological Polish**: $3 \times 3$ kernel morphological opening (`cv2.MORPH_OPEN`) to filter camera sensor salt-and-pepper noise.
- **Motion Energy Formula**:
  $$E = \frac{1}{A_{\text{norm}}} \sum_{i \in \text{Contours}} \text{Area}(i) \cdot \text{Intensity}(i)$$

### 3.4. Spatial Motion Filter & Memoized Mask Engine
- **Implementation**: `api/spatial_motion_filter.py`, `api/roi_manager.py`
- **Coordinate System**: Normalized polygon vertices $[(x_1, y_1), \dots, (x_k, y_k)]$ where $x, y \in [0.0, 1.0]$.
- **Region Types**:
  - `MONITORED`: Target operational zones subject to baseline scoring.
  - `EXCLUDED`: Noise buffer regions (foliage, highways, cloud shadows) mathematically suppressed.
  - `HIGH_SENSITIVITY`: Elevates operator triage priority score ($S_{\text{op}} = 1.5 \cdot E_{\text{raw}}$).
  - `LOW_SENSITIVITY`: Demotes operator triage priority score ($S_{\text{op}} = 0.5 \cdot E_{\text{raw}}$).
- **Optimization**: Binary composite masks and static pixel counts are memoized keyed by `(camera_id, roi_version)`. Renders polygon geometry once; per-frame filtering executes in $O(1)$ via `cv2.bitwise_and`.

### 3.5. Independent Adaptive Baseline Learning per ROI
- **Implementation**: `api/roi_baseline.py`
- **Statistical Mechanics**:
  $$\text{Median} = \text{median}(X)$$
  $$\text{MAD} = \text{median}\left(\left|X_i - \text{median}(X)\right|\right)$$
  $$\text{Robust } Z\text{-Score} = \frac{x - \text{median}}{1.4826 \cdot \max(\text{MAD}, 0.5)}$$
- **Isolation Principle**: Each configured spatial ROI maintains its own independent tracker. High-traffic access roads never desensitize quiet border fence sectors.
- **Version Reset**: Dynamic operator polygon edits increment `roi_version`, automatically clearing stale historical buffers.

### 3.6. Temporal State Machine & Event Lifecycle
- **Implementation**: `api/roi_events.py`, `api/roi_anomaly.py`
- **States**: `NORMAL` $\to$ `TRANSIENT_DEVIATION` $\to$ `SUSTAINED_DEVIATION` $\to$ `RECOVERED`.
- **Deduplication**: Sustained deviation ($\ge 3$ consecutive frames) creates a single event row. Subsequent anomalous frames update duration, peak energy, and current Z-score rather than generating duplicate rows.
- **Recovery Kinetics**: $\ge 5$ consecutive normal frames transitions the event to `RECOVERED`.
- **Operator Audit**: Operators acknowledge events with call-sign and notes, preserved permanently in SQLite `roi_anomaly_events`.

### 3.7. Cross-Camera Topological Correlation Engine
- **Implementation**: `api/cross_camera_correlation.py`, `api/camera_topology.py`
- **Topology Graph**: Directed adjacency edges between cameras with minimum and maximum transit times $[t_{\min}, t_{\max}]$.
- **Spatial Annotation**: Correlated hops capture both camera IDs and active ROI identifiers (`source_roi_id`, `target_roi_id`).
- **Ethical Mandate**: Correlation measures sensor activation proximity across topological edges. It strictly does **NOT** perform person re-identification or biometric matching.

### 3.8. Concurrency & Database Engine
- **Database**: SQLite (`data/reviews.db`).
- **Concurrency Mode**: WAL (`Write-Ahead Logging`) enabled via `PRAGMA journal_mode=WAL;`.
- **Lock Prevention**: `PRAGMA busy_timeout=5000;` prevents `database is locked` operational crashes during high-concurrency ingestion and review querying.

---

## 4. Latency Definitions & Timing Boundaries

The platform strictly differentiates between two latency scopes:

1. **Algorithmic Processing Latency (4.75 ms / frame)**:
   - Measures pure CPU execution time for active frame computation.
   - Comprises differencing (2.10 ms), ROI masking (0.45 ms), baseline updates (0.12 ms), anomaly scoring (0.08 ms), event persistence (0.85 ms), and API serialization (1.10 ms).
2. **End-to-End Pipeline Latency (22.6 ms – 30.9 ms / frame)**:
   - Measures wall-clock elapsed time from the exact instant the video decoder produced the frame in `CameraStreamWorker` (`frame_epoch`), through ring buffer queueing, analytics dispatch, database update, and payload preparation.
   - P95 latency is bounded at 55.9 ms under full 9-camera load (well within the 200 ms budget for 5.0 FPS per camera).

---

## 5. Memory Measurement Methodology & Scope

To ensure scientific comparability, memory is measured using standard `psutil` APIs targeting the dedicated FastAPI server process:
- **Process RSS (Resident Set Size)**: Physical RAM allocated to the server process (584.3 MB for 1 camera $\to$ 853.0 MB for 9 cameras, peak: 856.3 MB).
- **Process VMS (Virtual Memory Size)**: Total address space mapped by the server (1267.2 MB $\to$ 1580.4 MB).
- **System Memory**: Overall operating system RAM usage (12.3 GB / 16.0 GB total, 77.2%).
- **Historical Comparison Note**: Stage 12.3.8 reported 1037.7 MB by summing `WorkingSet64` across all Python processes on the entire Windows operating system using PowerShell. The Stage 12.3.9 measurement measures the single dedicated server process RSS (853.0 MB), reflecting stable, bounded memory growth (~33.5 MB per additional camera feed).

---

## 6. Formal 12-Item Architecture Audit & Issue Classification

| ID | Operational Area | Issue Description | Severity | Technical Resolution |
|---|---|---|---|---|
| **AUD-01** | Frame Lifecycle | Unnecessary defensive frame copying in consumer analytics loops | **HIGH** | Zero-copy retrieval via `get_latest_frame(copy=False)` |
| **AUD-02** | Spatial ROI Filtering | Repeated per-frame `cv2.fillPoly` polygon rasterization | **HIGH** | Memoized versioned composite binary mask cache (`SpatialMotionFilter`) |
| **AUD-03** | Web UI Polling | Dashboard polled $N \times M$ camera/ROI endpoints independently (~45 req/s) | **HIGH** | Batch overview endpoint `GET /api/live/analytics/roi-anomalies/cameras-overview` |
| **AUD-04** | SQLite Concurrency | Multi-threaded writes under rollback journal risked DB lock crashes | **CRITICAL** | SQLite WAL mode (`PRAGMA journal_mode=WAL`) and 5000 ms busy timeout |
| **AUD-05** | Baseline Drift | ROI geometry changes retained stale distribution buffers | **HIGH** | Version-aware reset invalidating buffers upon `roi_version` change |
| **AUD-06** | Temporal Ring Buffers | Risk of unbounded memory growth during long simulation runs | **MEDIUM** | Enforced fixed `collections.deque(maxlen=K)` on all rolling statistics |
| **AUD-07** | Correlation Candidate Search | Unconstrained candidate search could scale quadratically | **MEDIUM** | Pruned candidates by topological adjacency and travel-time bounds $[t_{\min}, t_{\max}]$ |
| **AUD-08** | Worker Thread Decoupling | Downstream analytics latency could stall camera MJPEG streams | **CRITICAL** | Decoupled background analytics workers with adaptive frame-skipping |
| **AUD-09** | Metric Conflation | Risk of blending physical energy with operator priority scores | **HIGH** | Enforced strict three-tier separation: $E_{\text{raw}}$ vs $S_{\text{op}}$ vs $Z$ |
| **AUD-10** | Event Recovery Storms | Noisy intermittent flickering generated duplicate event rows | **MEDIUM** | Hysteresis state machine requiring 3 sustained frames to emit, 5 to recover |
| **AUD-11** | Transient False Alarms | Sudden illumination spikes triggered false anomaly alarms | **MEDIUM** | Robust MAD floor ($0.5$) and transient suppression state machine |
| **AUD-12** | Mobile UI Viewport | Desktop window manager clamped viewport below 480px | **MEDIUM** | Enforced Chrome DevTools Protocol device metrics override (`390x844`), achieving 0px overflow |
