# SIH26187 — Interactive Demonstration Guide (DEMO.md)

**Border Surveillance Video Scene Structure Discovery & Reviewer Workstation**  
Standard Operating Demonstration Walkthrough for Technical Reviewers and Ministry Officials.

---

## 1. Objective Demo Video Assets (Fixed Selection Rule)

To guarantee that the demonstration is **strictly unbiased and not cherry-picked**, demo videos were selected using a deterministic programmatic rule:
> **Selection Rule**: The first held-out **test-split** video alphabetically by filename for each evaluated category (Normal, Arson, Assault).

| Category | Video ID | Filename | Duration | Native Location |
|---|:---:|---|:---:|---|
| **Normal** | `v00200` | `Normal_Videos_015_x264.mp4` | 16.0 s | `data/raw/Normal_Videos_event/Normal_Videos_for_Event_Recognition/Normal_Videos_015_x264.mp4` |
| **Arson** | `v00104` | `Arson006_x264.mp4` | 93.8 s | `data/raw/Anomaly-Videos-Part-1/Anomaly-Videos-Part-1/Arson/Arson006_x264.mp4` |
| **Assault** | `v00150` | `Assault001_x264.mp4` | 82.9 s | `data/raw/Anomaly-Videos-Part-1/Anomaly-Videos-Part-1/Assault/Assault001_x264.mp4` |

---

## 2. Server Startup

Ensure both backend and frontend servers are running:

```powershell
# Terminal 1: REST API Backend
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit Workstation
python -m streamlit run ui/app.py --server.port 8501
```

Open your browser to: **`http://localhost:8501`**

---

## 3. End-to-End Click Path Walkthrough

The workstation interface is organized into 5 functional tabs. Follow the click path below in sequence:

```
Upload Tab  ──▶  Live Tab  ──▶  Review Tab  ──▶  Feature Map  ──▶  Metrics Tab
```

---

### Step 1: Upload & Video Analysis Tab (`Tab 1`)

**Goal**: Demonstrate automated pipeline ingestion of surveillance footage, 8s windowing, feature extraction via `models/v1e`, within-video motion energy ranking, and FFmpeg group clip merging.

1. Click on the tab: **`🚀 Upload & Video Analysis`**.
2. Under **Select Video Input Source**, select **"Select from Held-out Test Videos"**.
3. Choose the demo video: **`v00104 — Arson006_x264.mp4 (93.8s)`** from the dropdown.
4. Click the primary button: **`🚀 Run Full Pipeline Analysis`**.
5. Observe the automated pipeline execution (~10-15 seconds):
   - Video is sliced into 8s windows (50% overlap, 4s stride = 22 total windows).
   - CLIP ViT-B/32 extracts 512-d embeddings per window.
   - `models/v1e` predicts unsupervised activity groups for each window.
   - FFmpeg cuts merged contiguous clips per discovered group with native H.264 browser encoding.
6. Explore the three detailed sub-tabs:
   - **🔥 Most Active Windows**: Windows ranked by within-video motion energy percentile ("Activity score"), highlighting peak motion bursts.
   - **🎬 Merged Clips & Key Images per Group**: Expand any group (e.g. Group 01) to watch the merged continuous video clip and view the keyframe nearest the visual centroid.
   - **⏱️ Window Timeline & Trajectory**: Inspect chronological progression of activity groups across time.

---

### Step 2: Motion-Triggered Clip Recorder Tab (`Tab 0`)

**Goal**: Demonstrate continuous stream ingestion, circular ring buffering, rolling baseline calibration, real-time motion alert triggering ($z \ge 3.0$ for 2 consecutive windows), and automated incident clip capture.

1. Click on the tab: **`📹 Motion-Triggered Clip Recorder`**.
2. Notice the top policy banner:
   > *"Motion alerts mean unusually high motion compared with this camera's recent baseline. They are not validated detections of incidents."*
3. Under **Select Video Ingestion Source**, choose **"Sample Video (1x Real-Time Playback Demo)"**.
4. Select camera id **`CAM_01`** and choose **`v00104 — Arson006_x264.mp4`** (or **`v00150`**).
5. Ensure Alert Threshold slider is set to **$z = 3.0$** (default from Stage 4f evaluation).
6. Click **`▶️ Start Live Ingestion & Recording`**.
7. Observe the Live Telemetry HUD:
   - **Live Video Feed**: Low-latency MJPEG playback stream from the camera buffer.
   - **Buffer Telemetry**: Rolling 30-second ring buffer maintaining continuous frame history.
   - **Window Latency**: Measured per-window latency (~0.88 s on CPU), well within the 4.0 s stride budget.
   - **Baseline Calibration**: During initial warm-up, baseline status shows "Calibrating".
8. When a motion alert triggers (2 consecutive windows exceeding $z \ge 3.0$):
   - Telemetry HUD flashes red with consecutive alert indicator.
   - A $\pm 10$ s video clip is automatically encoded via FFmpeg (`outputs/alerts/<timestamp>_CAM_01_alert.mp4`).
   - The alert is logged to SQLite database (`data/reviews.db`).
9. Scroll down to the **Motion Alert & Captured Clip Log**:
   - Play the captured alert clip natively in the browser.
   - Click **`✅ Mark Acknowledged`** to update the operational status in SQLite.

---

### Step 3: Activity Groups Review Tab (`Tab 2`)

**Goal**: Demonstrate purity-free unsupervised review view where human operators review one representative medoid clip per group rather than sifting through hundreds of raw recordings.

1. Click on the tab: **`📁 Activity Groups Review`**.
2. Notice the total workload reduction: **98.35%** (reviewer reviews 10 medoid clips instead of 605 individual segments).
3. Select an activity group from the dropdown (e.g., **`Group 01`**):
   - **Representative Video Player**: Plays the exact start-to-end bounds of the group medoid clip.
   - **Group Metadata**: Group size, percentage of total surveillance footage, and source camera spread.
   - **Purity-Free Integrity**: No ground truth incident labels are visible to the reviewer.
4. Test Reviewer Actions:
   - Select an action: **Mark Relevant**, **Mark Irrelevant**, or **Rename Group**.
   - Add review notes and click **`💾 Save Review Decision`**.
   - Notice the decision is persisted to SQLite (`data/reviews.db`) and reflected immediately in the review log.
5. Test Subgroup Splitting (Dynamic Partitioning):
   - If a group contains >25% of footage (broad group), click **`✂️ Split this Broad Group into Subgroups`**.
   - Visual embeddings are re-clustered into 2–4 coherent sub-signatures with new subgroup medoids.

---

### Step 4: 2D UMAP Feature Map Tab (`Tab 3`)

**Goal**: Visualize the semantic embedding geometry of the surveillance footage across cameras.

1. Click on the tab: **`🗺️ UMAP Feature Map`**.
2. Observe the interactive 2D scatter chart:
   - 605 held-out test segments plotted by their low-dimensional visual coordinates.
   - Color indicates unsupervised cluster membership (Groups 00–09 from `models/v1e`).
   - Large markers highlight group medoids shown to the human reviewer.
   - Notice how clips from different cameras blend together within clusters rather than collapsing into camera-specific silos.

---

### Step 5: System Metrics & Validation Tab (`Tab 4`)

**Goal**: Inspect scientific validation against ground-truth labels (UCF-Crime), statistical bootstrap intervals, matched-$k$ ablation comparisons, and motion recorder controls.

1. Click on the tab: **`📊 System Metrics & Validation`**.
2. **Headline Model Performance**:
   - Test Cluster Purity: **0.5405** (95% CI: `[0.5055, 0.6759]`)
   - Test Adjusted Rand Index: **0.1814** (95% CI: `[0.1464, 0.3161]`)
   - Review Reduction: **98.35%**
   - Single-Video Clusters: **0 / 10**
3. **Matched-$k$ Benchmark Table**:
   - Compares Baseline (Motion Energy), Random Assignment, Headline Model (`v1e`, Embeddings-only), and Ablation (`v1`, Combined with optical flow) across $k \in \{5, 10, 20, 30\}$.
4. **Confusion Matrix & Per-Class Recall**:
   - Inspect the $5 \times 10$ contingency table mapping true categories (Abuse, Arrest, Arson, Assault, Normal) against the 10 discovered groups.
5. **Statistical Error Bars & Ablation Analysis**:
   - 10-Seed KMeans stability: Purity = `0.5357 ± 0.0289`, ARI = `0.1808 ± 0.0246`.
   - Paired bootstrap CI between $C_{w0.5}$ and $A$ includes 0 (`[-0.0578, +0.0700]`), proving optical flow does not provide a statistically significant gain.
6. **Motion-Triggered Clip Recorder Pilot Evaluation**:
   - Read the prominent scientific notice:
     > *"Observed event recall is not distinguishable from random alerts at the same rate; this feature is a recording/triage aid, not a validated detector."*
   - Review the 1,000-run Poisson random control numbers (5.7% random recall vs 14.3% observed recall).
   - Review inside vs outside event alert rates (13.14/hr vs 4.88/hr, ratio 2.69x).
   - Review pooled false-alert rate (11.04 alerts/active hr on test pool; 7.00 alerts/active hr across all videos).
   - Verified single-window latency: **0.88 s per window on CPU**.

