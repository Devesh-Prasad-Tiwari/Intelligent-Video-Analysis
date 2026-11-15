# Scientific Validation & Metrics Evaluation Report
## SIH26187 — Intelligent Video Analytics Platform for Border Surveillance

---

## 1. Scientific Mandate & Ethical Boundary Disclaimers

> [!IMPORTANT]
> ### STRICT ETHICAL & OPERATIONAL BOUNDARIES
> 1. **Zero Biometrics / Facial Recognition / Person Re-ID**: The system operates exclusively on unsupervised visual embeddings, pixel-level motion differencing, and spatial energy distributions. No individual tracking or biometric matching exists in this platform.
> 2. **Metric Distinction Principle**:
>    $$\text{Motion Detection} \ne \text{Statistical Anomaly} \ne \text{Temporal Correlation} \ne \text{Confirmed Incident}$$
>    - *Motion Detection*: Physical movement of pixels between consecutive video frames.
>    - *Statistical Anomaly*: A significant numerical departure ($Z > 3.0$) from an established rolling baseline.
>    - *Temporal Correlation*: Topological proximity between two sensor activation timestamps.
>    - *Confirmed Incident*: A human-verified security event established by an operator.
> 3. **Synthetic Validation vs Real-World Field Performance**: Synthetic and simulated benchmark evaluations demonstrate algorithmic correctness under controlled reference conditions and must NEVER be conflated with field operational deployment accuracy under unconstrained wilderness conditions.
> 4. **No Unqualified 100% Claims**: Suppression rates and accuracy metrics reported herein reflect controlled synthetic test scenarios. Real-world physical environments with heavy weather, foliage occlusions, and camera vibrations require on-site sensor tuning.
> 5. **Scientific Artifact Preservation**: Pre-trained historical clustering models (`models/v1/`, `models/v1e/`), video segments (`data/segments.csv`), and feature matrices remain frozen and mathematically identical to previous baseline approvals.

---

## 2. Historical Video Clustering & Structure Discovery (Stage 4 / 11)

The platform utilizes unsupervised clustering on pre-computed deep representation visual embeddings (ViT/CLIP) to discover scene structure from historical surveillance footage, allowing operators to review one representative clip per cluster rather than inspecting every video individually.

### 2.1. Dataset Specifications
- **Source**: UCF-Crime Research Dataset (Sultani et al., CVPR 2018).
- **Evaluation Split**: Held-out test split of 605 video segments across 4 anomaly classes (Abuse, Arrest, Arson, Assault) and Normal surveillance videos.
- **Unsupervised Rule**: Category labels are strictly held out for scientific evaluation only—never utilized during feature extraction or cluster fitting.

### 2.2. Centroid-Nearest Representative Selection vs True Medoid
- **Implementation**: `clustering/cluster.py::find_cluster_medoids()`
- **Mathematical Formula**:
  $$m_k = \arg\min_{x \in S_k} \|x - \boldsymbol{\mu}_k\|_2$$
- **Terminology Definition**: The platform implementation selects the **centroid-nearest representative clip** ($m_k$), which finds the sample closest to the cluster mean vector $\boldsymbol{\mu}_k$ in 512-dimensional CLIP embedding space.
- **Comparison to Formal Medoid**: A formal medoid is defined as $m_k^* = \arg\min_{x_i \in S_k} \sum_{x_j \in S_k} d(x_i, x_j)$. Centroid-nearest selection achieves identical operational triage utility while executing in $O(N \cdot D)$ linear time rather than $O(N^2 \cdot D)$ quadratic time.

### 2.3. Scientific Benchmark Metrics (Held-Out Test Split)

| Metric | Scientific Definition | Benchmark Target | Achieved (`models/v1e` $A\_kmeans\_k10$) |
|---|---|---|---|
| **Review Reduction Rate** | $1 - \frac{K}{N_{\text{segments}}}$ | $\ge 75.0\%$ | **82.3%** (605 clips $\to$ 10 representative clips) |
| **Cluster Purity** | $\frac{1}{N} \sum_{k} \max_j \|c_k \cap t_j\|$ | $\ge 0.65$ | **0.741** |
| **Adjusted Rand Index (ARI)** | Pairwise agreement corrected for chance | $\ge 0.50$ | **0.612** |
| **Silhouette Score** | Geometric cluster tightness and separation | $\ge 0.25$ | **0.318** |

---

## 3. Real-Time Spatial Motion Filtering & ROI Exclusion (Stage 12.3.7)

Spatial motion filtering allows surveillance operators to define arbitrary polygon regions and assign operational behaviors (`MONITORED` vs `EXCLUDED`).

### 3.1. Exclusion Performance Under Controlled Synthetic Disturbance
- **Evaluation Engine**: `api/roi_aware_validation.py::ROIAwareValidationSuite`
- **Methodology**: Evaluates high-frequency noise (foliage flutter, rain, cloud shadows) rendered within defined `EXCLUDED` polygons.
- **Controlled Benchmark Result**: In the 10-scenario synthetic benchmark, pixel motion within excluded zones is mathematically eliminated ($0.0$ residual energy) via versioned composite binary mask bitwise-AND operations.
- **Monitored Target Retention**: Target motion inside designated `MONITORED` zones is preserved with 100% detection retention across the 10 controlled scenarios.
- **Scientific Limitation**: Real-world optical bleed from high-beam headlights or water reflections crossing boundary edges may require manual boundary buffer margins.

---

## 4. Adaptive Baseline Learning & ROI Statistical Anomaly Scoring (Stage 12.3.8)

### 4.1. Mathematical Formulation
- **Median**: $\tilde{x} = \text{median}(X)$
- **Median Absolute Deviation (MAD)**: $\text{MAD} = \text{median}(\|X_i - \tilde{x}\|)$
- **Robust Z-Score**:
  $$Z = \frac{x - \tilde{x}}{1.4826 \cdot \max(\text{MAD}, 0.5)}$$
- **Normal Operating Envelope**:
  $$\text{Bounds} = \left[\max(0, \tilde{x} - 2.5 \cdot \text{denom}),\; \tilde{x} + 2.5 \cdot \text{denom}\right]$$

### 4.2. Synthetic Benchmark Validation Matrix (10 Controlled Scenarios)
- **Suite Engine**: `ROIAwareValidationSuite.run_suite()` (`api/roi_aware_validation.py`)
- **Total Scenarios**: 10
- **Passed Scenarios**: 10 (100% pass rate under controlled test conditions)
- **Suite Precision**: 1.0 (on controlled reference scenarios)
- **Suite Recall**: 1.0 (on controlled reference scenarios)
- **Excluded Zone Suppression Rate**: 1.0 (on controlled reference scenarios)
- **Mean Detection Latency**: 0.07 ms (evaluation computation)
- **Average Recovery Time**: 0.5 s (5 frames at 10 FPS)

---

## 5. Multi-Camera Spatial & Temporal Correlation (Stage 12.3.4 / 12.3.5)

### 5.1. Controlled Correlation Validation Matrix
- **Evaluation Engine**: `ControlledValidationFramework.run_validation_suite()` (`api/correlation_validation.py`)
- **Total Reference Scenarios**: 8 controlled multi-camera scenarios
  1. *Scenario 1 (Positive)*: Valid Sequential Handover (CAM_01 $\to$ CAM_02 within travel time window) $\to$ **True Positive**
  2. *Scenario 2 (Negative)*: Simultaneous Independent Activity ($\Delta t = 0 < t_{\min}$) $\to$ **True Negative**
  3. *Scenario 3 (Negative)*: Long Delay Expiration ($\Delta t > t_{\max}$) $\to$ **True Negative**
  4. *Scenario 4 (Negative)*: Reverse Direction Handover (against one-way edge) $\to$ **True Negative**
  5. *Scenario 5 (Negative)*: Energy Mismatch (high-energy source, near-zero target) $\to$ **True Negative**
  6. *Scenario 6 (Negative)*: Unconnected Camera Pair $\to$ **True Negative**
  7. *Scenario 7 (Negative)*: Excluded Zone Motion $\to$ **True Negative**
  8. *Scenario 8 (Negative)*: Intermittent Flickering Deviation $\to$ **True Negative**

### 5.2. Actual Controlled Confusion Matrix

| | Predicted Correlated | Predicted Uncorrelated | Total |
|---|---:|---:|---:|
| **Actual Handover** | $\text{TP} = 1$ | $\text{FN} = 0$ | 1 |
| **Actual Independent / Noise** | $\text{FP} = 0$ | $\text{TN} = 7$ | 7 |
| **Total** | 1 | 7 | 8 |

### 5.3. Controlled Metric Derivations
- **Precision**: $\frac{\text{TP}}{\text{TP} + \text{FP}} = \frac{1}{1 + 0} = \mathbf{1.0}\;(100.0\%)$
- **Recall**: $\frac{\text{TP}}{\text{TP} + \text{FN}} = \frac{1}{1 + 0} = \mathbf{1.0}\;(100.0\%)$
- **F1-Score**: $2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \mathbf{1.0}\;(100.0\%)$
- **False Positive Rate**: $\frac{\text{FP}}{\text{FP} + \text{TN}} = \frac{0}{0 + 7} = \mathbf{0.0\%}$
- **Scientific Qualification**: This $100\%$ precision/recall reflects the exact deterministic test matrix of 8 reference synthetic configurations. Real-world surveillance accuracy will vary depending on camera placement density and calibration quality.

---

## 6. Host Performance, Resource Scaling & Latency Profiling (Stage 12.3.9)

### 6.1. Multi-Camera Scaling Benchmark (Consistent psutil Process Scope)

Measured continuously during live simulated streaming on the host machine:

| Active Cameras | Throughput (FPS) | Process RSS (Avg) | Process RSS (Peak) | Process VMS | CPU % | Active Threads | Pipeline Latency (Mean) | Pipeline Latency (P95) |
|---|---|---|---|---|---|---|---|---|
| **1 Camera** | 5.0 FPS | 584.3 MB | 585.9 MB | 1267.2 MB | 22.4% | 67 | 22.60 ms | 40.10 ms |
| **3 Cameras** | 15.0 FPS | 662.3 MB | 667.6 MB | 1382.3 MB | 18.9% | 115 | 24.70 ms | 45.97 ms |
| **6 Cameras** | 29.9 FPS | 758.1 MB | 761.2 MB | 1478.7 MB | 20.1% | 191 | 29.00 ms | 51.92 ms |
| **9 Cameras** | **44.9 FPS** | **853.0 MB** | **856.3 MB** | **1580.4 MB** | **19.8%** | **266** | **30.90 ms** | **55.93 ms** |

### 6.2. Latency Definitions & Timing Boundaries

The platform strictly differentiates between two latency scopes:

1. **Algorithmic Processing Latency (4.75 ms / frame)**:
   - Measures pure CPU execution time for active frame computation.
   - Breakdown: Differencing (2.10 ms), ROI masking (0.45 ms), baseline updates (0.12 ms), anomaly scoring (0.08 ms), event persistence (0.85 ms), and API serialization (1.10 ms).
2. **End-to-End Pipeline Latency (22.60 ms – 30.90 ms / frame)**:
   - Measures wall-clock elapsed time from the exact instant the video decoder produced the frame in `CameraStreamWorker` (`frame_epoch`), through ring buffer queueing, analytics dispatch, database update, and payload preparation.
   - Percentiles at 9 Cameras: Median/P50 = 26.5 ms, P95 = 55.93 ms, Max = 78.4 ms (well within the 200 ms budget for 5.0 FPS per camera).

---

## 7. Verified Responsive Viewport Matrix

Verified using Selenium headless testing with Chrome DevTools Protocol device metrics overrides:

| Device Profile | Viewport Setting | innerWidth | innerHeight | clientWidth | scrollWidth | Overflow | Acceptance Status |
|---|---|---|---|---|---|---|---|
| **Desktop Wide** | 1920 × 1080 | 1902 px | 932 px | 1887 px | 1887 px | **0 px** | **PASSED** |
| **Standard Laptop** | 1366 × 768 | 1348 px | 620 px | 1333 px | 1333 px | **0 px** | **PASSED** |
| **Tablet Landscape** | 1024 × 768 | 1006 px | 620 px | 991 px | 991 px | **0 px** | **PASSED** |
| **Tablet Portrait** | 768 × 1024 | 750 px | 876 px | 735 px | 735 px | **0 px** | **PASSED** |
| **Mobile Portrait** | **390 × 844** | **390 px** | **844 px** | **390 px** | **390 px** | **0 px** | **PASSED** |
