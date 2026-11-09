# SIH26187 — Reproducibility & Execution Guide (RUN.md)

**Ministry of Home Affairs — Border Surveillance Video Scene Structure Discovery**  
Complete step-by-step instructions to set up the environment, place the research dataset, regenerate all models and data artifacts from scratch, and launch the REST API and Streamlit reviewer workstation.

---

## 1. System Requirements & Environment Setup

- **Operating System**: Windows 10/11 x64, Linux (Ubuntu 20.04+), or macOS
- **Python Version**: **Python 3.10 – 3.14** (Development tested on Python 3.14.6 x64)
- **Hardware**:
  - Minimum: 8 GB RAM, 4 CPU cores, 15 GB free disk space
  - Recommended: 16 GB RAM, 8+ CPU cores, optional NVIDIA GPU (CUDA supported via PyTorch)
- **External Binaries**:
  - `ffmpeg`: Required on system `PATH` for video slicing and MP4 H.264 browser re-encoding

### Step 1.1: Clone and Create Virtual Environment

```powershell
# Open terminal in project root (e.g. C:\sih26187)
cd C:\sih26187

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows PowerShell:
.venv\Scripts\Activate.ps1
# On Linux/macOS:
# source .venv/bin/activate
```

### Step 1.2: Install Pinned Dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 2. Dataset Placement

> [!IMPORTANT]
> The dataset directories (`data/raw/`), precomputed features (`data/features/`), trained models (`models/`), and runtime outputs (`outputs/`) are **strictly excluded from git** via `.gitignore` to prevent secret leakage and avoid checking in gigabytes of binary footage.

Place the UCF-Crime surveillance dataset under `data/raw/` with the following expected directory hierarchy:

```
data/
└── raw/
    ├── Temporal_Anomaly_Annotation_for_Testing_Videos.txt
    ├── Anomaly-Videos-Part-1/
    │   └── Anomaly-Videos-Part-1/
    │       ├── Abuse/      # Abuse001_x264.mp4 .. Abuse050_x264.mp4
    │       ├── Arrest/     # Arrest001_x264.mp4 .. Arrest050_x264.mp4
    │       ├── Arson/      # Arson001_x264.mp4 .. Arson050_x264.mp4
    │       └── Assault/    # Assault001_x264.mp4 .. Assault050_x264.mp4
    └── Normal_Videos_event/
        └── Normal_Videos_for_Event_Recognition/
                            # Normal_Videos_001_x264.mp4 .. Normal_Videos_050_x264.mp4
```

---

## 3. End-to-End Pipeline Execution (One Command per Stage)

To regenerate all segments, feature matrices, models, and evaluations from zero, run each command in order:

### Stage 1 — Build Manifest & Segment Index
Scans videos, verifies frame decodability, generates 8s segments (max 10 per video), and assigns official UCF-Crime 70/30 train/test split.
```powershell
python -m data.loader --force
```
- **Outputs**: `data/manifest.csv` (250 videos), `data/segments.csv` (1,899 segments: 1,294 train / 605 test)
- **Time Estimate**: ~30 seconds

### Stage 2 — Motion Energy Baseline
Extracts downsampled frame-differencing motion energy for all 1,899 segments.
```powershell
python -m features.motion_energy --force
```
- **Outputs**: `data/features/motion_energy.csv`
- **Time Estimate**: ~2 minutes on CPU

### Stage 3a — Farneback Optical Flow Histograms
Computes dense optical flow (angle & magnitude histograms) per segment.
```powershell
python -m features.optical_flow
```
- **Outputs**: `data/features/optical_flow.npz` (1,899 x 40)
- **Time Estimate**: ~15 minutes on CPU

### Stage 3b — Deep Visual Embeddings (CLIP ViT-B/32)
Samples 8 frames per 8s segment and extracts 512-dimensional semantic visual embeddings.
```powershell
python -m features.embeddings
```
- **Outputs**: `data/features/embeddings.npz` (1,899 x 512)
- **Time Estimate**: ~20 minutes on CPU (~3 minutes with CUDA GPU)

### Stage 4 — Clustering Grid Search & Model Training
Fits KMeans, Agglomerative, and HDBSCAN across multiple feature sets ($A$, $B$, $C$) and $k \in \{3, 5, 10, 15, 20, 30\}$, fitted **strictly on train split**.
```powershell
python -m eval.evaluate
```
- **Outputs**: `data/results.csv`, `models/v1/model_bundle.joblib`, evaluation curve PNGs in `outputs/`
- **Time Estimate**: ~3 minutes

### Stage 10 — Production Model Unification (`models/v1e`)
Freezes the production model `models/v1e` (Visual Embeddings $A$, KMeans $k=10$), generates 2D UMAP projection, medoid representatives, and cluster profiles.
```powershell
python eval/stage10_unify.py
```
- **Outputs**: `data/representatives.csv`, `data/cluster_profiles.csv`, `data/umap_2d.csv`, `models/v1e/model_bundle.joblib`, `data/stage10_v1e_headline_metrics.json`
- **Time Estimate**: ~45 seconds

### Stage 4f & 4g — Motion-Triggered Clip Recorder Formal Evaluation
Pre-caches continuous stream motion energies for 69 videos, evaluates threshold sweep on Train Normal, computes Test Normal false alerts, event recall, inside vs. outside rate ratios, random Poisson control (1,000 runs), and pooled false-alert rates.
```powershell
# Cache per-window stream motions (if not already cached):
python eval/cache_motions.py

# Run Stage 4f evaluation:
python eval/stage4f_eval.py

# Run Stage 4g scientific control & ratio evaluation:
python eval/stage4g_eval.py
```
- **Outputs**: `data/stage4f_evaluation_report.json`, `data/stage4g_evaluation_report.json`
- **Time Estimate**: ~2 minutes

### Unit Tests
Verify all 24 unit test suites (clustering invariants, review reduction, metrics, stream buffer, alert cooldown):
```powershell
python -m pytest -v
```
- **Time Estimate**: ~4 seconds

---

## 4. Launching Servers (API & Reviewer UI)

Launch both processes in separate terminal windows:

### Terminal 1: FastAPI Backend Server (Port 8000)
```powershell
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```
- **Interactive OpenAPI Documentation**: `http://127.0.0.1:8000/docs`
- **Scientific Metrics JSON**: `http://127.0.0.1:8000/metrics`

### Terminal 2: Streamlit Reviewer Workstation (Port 8501)
```powershell
python -m streamlit run ui/app.py --server.port 8501
```
- **Interactive UI URL**: `http://localhost:8501`

---

## 5. Automated Full Reproduction Script

To run the entire pipeline automatically with a single command, execute the provided PowerShell script:
```powershell
powershell -ExecutionPolicy Bypass -File .\reproduce.ps1
```
This script executes stages in strict dependency order, logs execution times, verifies exit codes, and prints a final summary.

