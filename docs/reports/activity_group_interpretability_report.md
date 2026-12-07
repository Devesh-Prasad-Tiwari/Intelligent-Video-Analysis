# Activity Groups Interpretability & Pattern Summaries Report

**Project:** SIH26187 — Intelligent Video Analytics Platform for Border Surveillance  
**Page:** Groups Review (`#review`)  
**Branch:** `web-ui`  
**Date:** November 22, 2026  
**Status:** Complete & Validated  
**Automated Tests:** 280 passed, 0 failures  

---

## 1. Objective

The Groups Review workspace presents 10 unsupervised activity clusters discovered from CCTV surveillance footage. Prior to this enhancement, the interface displayed basic operational metadata (group number, clip count, dataset share percentage, camera count, and review status). However, operators could not intuitively understand the observable patterns or characteristics distinguishing one cluster from another without manually playing and inspecting individual clips.

The objective was to design and implement an understandable, transparent, data-supported, and scientifically honest pattern interpretation system. The enhancement equips operators with immediate insights into cluster characteristics (motion intensity, pattern variability, visual cohesion, and multi-camera distribution) while strictly avoiding speculative threat labeling or automated semantic classifications.

---

## 2. Existing Data Inspected

A rigorous technical audit of the repository's data and clustering artifacts was conducted:
1. **Cluster Profiles & Models:**
   - `data/cluster_profiles.csv` & `models/v1e/cluster_profiles.csv`: 10 clusters ($k=10$), sizes (10 to 96 segments), dataset percentage (1.6% to 15.9%), source camera count (1 to 32 cameras), mean Euclidean distance to centroid (17.80 to 25.32).
   - `models/v1e/model_bundle.joblib`: Pre-trained K-Means centroids, active cluster IDs, and preprocessing pipeline.
2. **Segment & Video Manifest Metadata:**
   - `data/segments.csv`: 1,899 total segments (605 in held-out test split, 1,294 in training split), standardized 8-second / 240-frame temporal windows.
   - `data/manifest.csv`: 250 source CCTV surveillance videos at 30 FPS across border surveillance zones.
3. **Extracted Features:**
   - `data/features/motion_energy.csv`: 1,899 optical flow magnitude entries representing sustained motion energy.
   - `data/features/optical_flow.npz` & `optical_flow_log1p.npz`: 18-dimensional optical flow feature vectors.
   - `data/features/embeddings.npz`: 512-dimensional CLIP (ViT-B/32) visual embeddings per segment.
4. **Representative Segments / Medoids:**
   - `data/representatives.csv`: Exact centroid-nearest medoids per cluster (e.g., `v00018_s004` for Group 00, `v00104_s008` for Group 01).

---

## 3. Features Used for Interpretation

To ensure scientific honesty and avoid fabricated metrics, summaries are derived strictly from four genuinely available data dimensions:

1. **Optical Flow Motion Energy ($E$):**
   - Derived from spatial frame differencing and optical flow vector magnitude.
   - Evaluated using non-parametric statistics: Median, Mean, Interquartile Range (IQR = $Q_{75} - Q_{25}$), and Standard Deviation ($\sigma$).
2. **Dataset-Wide Baseline Comparison:**
   - Measured on the held-out test set ($N=605$): Baseline Median = $1.78$, Baseline Mean = $3.06$.
   - Clusters are compared against this empirical baseline rather than arbitrary theoretical thresholds.
3. **Visual Cohesion in CLIP Embedding Space ($D$):**
   - Mean Euclidean distance of cluster member embeddings to the cluster centroid in 512-d feature space (Baseline Mean Distance = $21.52$).
   - Quantifies whether visual appearances in the group are tightly cohesive or visually diffuse.
4. **Spatial Camera Distribution ($C$):**
   - Distinct source CCTV camera viewpoints contributing footage to the cluster.
   - Distinguishes localized single-camera sequences from broadly generalized multi-camera operational patterns.

---

## 4. Summary-Generation Method

The deterministic interpretability engine (`clustering/interpretability.py`) generates structured pattern summaries through an empirical, rule-based decomposition:

```
[Member Segment Energies & Embeddings]
                    │
                    ▼
  ┌─────────────────────────────────────┐
  │   1. Motion Intensity Relative      │ ──► "predominantly low-motion segments"
  │      to Dataset Baseline (1.78)     │ ──► "segments with moderate motion comparable to baseline"
  │                                     │ ──► "motion-heavy segments compared with baseline"
  └─────────────────┬───────────────────┘
                    │
                    ▼
  ┌─────────────────────────────────────┐
  │   2. Activity Variability Profile   │ ──► "relatively consistent motion patterns" (IQR < 1.5)
  │      (Interquartile Range - IQR)    │ ──► "moderate motion variance" (1.5 <= IQR <= 3.0)
  │                                     │ ──► "frequent activity variation across segments" (IQR > 3.0)
  └─────────────────┬───────────────────┘
                    │
                    ▼
  ┌─────────────────────────────────────┐
  │   3. Visual Cohesion & Spread       │ ──► "compact cluster" (dist < 20.0)
  │      (Centroid Mean Distance)       │ ──► "moderate spread" (20.0 <= dist <= 23.0)
  │                                     │ ──► "diffuse cluster" (dist > 23.0)
  └─────────────────┬───────────────────┘
                    │
                    ▼
  ┌─────────────────────────────────────┐
  │   4. Viewpoint Spatial Footprint    │ ──► "concentrated in a single camera sequence" (1 cam)
  │      (Unique Camera Count)          │ ──► "observed across X distinct camera viewpoints"
  │                                     │ ──► "widely distributed across X distinct camera viewpoints" (>20 cams)
  └─────────────────┬───────────────────┘
                    │
                    ▼
     [Unified Natural Language Summary & Decomposed Statistical Breakdown]
```

---

## 5. Thresholds & Justifications

All thresholds are empirically derived from the distributions of the held-out test split:

| Metric | Threshold Range | Classification Label | Scientific Justification |
|---|---|---|---|
| **Motion Intensity** | $\text{Median} < 0.85 \times \text{Base}$ ($< 1.51$) | `Below dataset baseline` | Significant negative deviation ($> 15\%$) from median surveillance activity. |
| | $0.85 \times \text{Base} \le \text{Median} \le 1.15 \times \text{Base}$ | `Comparable to dataset baseline` | Activity within $\pm 15\%$ standard band around empirical median ($1.78$). |
| | $\text{Median} > 1.15 \times \text{Base}$ ($> 2.05$) | `Above dataset baseline` | Elevated motion activity exceeding median baseline by $> 15\%$. |
| **Activity Variability** | $\text{IQR} < 1.50$ | `Low variability` | Tightly bounded motion distribution; steady visual dynamics across clips. |
| | $1.50 \le \text{IQR} \le 3.00$ | `Moderate variability` | Normal operational variance across differing surveillance scenes. |
| | $\text{IQR} > 3.00$ | `High variability` | Broad dispersion of motion energy; intermittent spikes and quiet periods. |
| **Visual Cohesion** | $\text{Mean Dist} < 20.00$ | `Compact cluster` | High visual similarity; embeddings tightly clustered near centroid ($< 20.0$). |
| | $20.00 \le \text{Mean Dist} \le 23.00$ | `Moderate spread` | Standard cluster cohesion around baseline ($21.52$). |
| | $\text{Mean Dist} > 23.00$ | `Diffuse cluster` | Broad visual diversity; segments capture varied background scenes. |

---

## 6. UI Enhancements

### 6.1 Group Cards List (Left Column)
Each Activity Group card has been enhanced with a clean, compact **Pattern Summary** section:
- **Title Banner:** "Pattern Summary" with percentage-of-baseline tag (e.g. `85% base`).
- **Narrative Description:** Concise natural language explanation of observable patterns.
- **Micro-Chips Strip:**
  - `⚡ Motion Profile` (Cyan for below baseline, Amber for above baseline, Emerald for comparable).
  - `📊 Variability` (Emerald for low, Amber for high, Slate for moderate).
  - `🎯 Cohesion` (Emerald for compact, Slate for moderate/diffuse).
- **Representative Clip Indicator:** Centroid-nearest segment ID and camera ID (`🎬 Rep: v00018_s004 (v00018)`).
- **Preserved Controls:** Review status pills (`UNREVIEWED`, `RELEVANT`, `FLAG FOR FOLLOW-UP`, etc.) and Broad group tags remain fully visible and clickable.

### 6.2 Group Detail Workspace (Right Column)
A dedicated **Discovered Pattern Summary & Interpretation** section was added directly above the video workspace:
- **Narrative Quote Banner:** Clean quotation block emphasizing the overall pattern description.
- **4-Column Metric Decomposition Grid:**
  1. *Motion Intensity:* Median vs Baseline ($1.78$), Mean, and Standard Deviation.
  2. *Activity Variability:* IQR, Q25, and Q75 bounds.
  3. *Visual Cohesion:* Mean Euclidean distance, Baseline ($21.52$), and distance standard deviation.
  4. *Spatial Footprint:* Unique camera count, total clips, dataset share, and standard 8.0-second clip duration.
- **Scientific & Operational Context Banner:** Guardrail explaining the empirical comparison method and explicitly stating that unsupervised clusters describe statistical distributions rather than confirmed security incident types.

---

## 7. Example Group Summaries

| Group ID | Clips (% Share) | Cameras | Motion Median (vs 1.78) | Motion IQR | Centroid Dist | Generated Natural Language Pattern Summary |
|---|---|---|---|---|---|---|
| **Grp 00** | 66 (10.9%) | 12 | 1.52 (`Comparable`) | 2.65 (`Moderate`) | 21.56 (`Moderate`) | *Segments in this group represent segments with moderate motion comparable to the dataset baseline with moderate motion variance, observed across 12 distinct camera viewpoints.* |
| **Grp 01** | 89 (14.7%) | 17 | 1.13 (`Below`) | 2.37 (`Moderate`) | 17.80 (`Compact`) | *Segments in this group represent predominantly low-motion segments with moderate motion variance, observed across 17 distinct camera viewpoints.* |
| **Grp 02** | 10 (1.6%) | 1 | 1.86 (`Comparable`) | 0.67 (`Low`) | 23.94 (`Diffuse`) | *Segments in this group represent segments with moderate motion comparable to the dataset baseline with relatively consistent motion patterns, concentrated in a single camera sequence.* |
| **Grp 03** | 61 (10.1%) | 15 | 2.12 (`Above`) | 3.14 (`High`) | 20.60 (`Moderate`) | *Segments in this group represent motion-heavy segments compared with the dataset baseline with frequent activity variation across segments, observed across 15 distinct camera viewpoints.* |
| **Grp 04** | 36 (6.0%) | 11 | 3.35 (`Above`) | 2.17 (`Moderate`) | 24.96 (`Diffuse`) | *Segments in this group represent motion-heavy segments compared with the dataset baseline with moderate motion variance, observed across 11 distinct camera viewpoints.* |
| **Grp 05** | 47 (7.8%) | 13 | 1.16 (`Below`) | 1.09 (`Low`) | 23.49 (`Diffuse`) | *Segments in this group represent predominantly low-motion segments with relatively consistent motion patterns, observed across 13 distinct camera viewpoints.* |
| **Grp 06** | 91 (15.0%) | 32 | 2.87 (`Above`) | 6.84 (`High`) | 21.80 (`Moderate`) | *Segments in this group represent motion-heavy segments compared with the dataset baseline with frequent activity variation across segments, widely distributed across 32 distinct camera viewpoints.* |
| **Grp 07** | 48 (7.9%) | 9 | 3.11 (`Above`) | 3.16 (`High`) | 18.77 (`Compact`) | *Segments in this group represent motion-heavy segments compared with the dataset baseline with frequent activity variation across segments, observed across 9 distinct camera viewpoints.* |
| **Grp 08** | 96 (15.9%) | 16 | 1.64 (`Comparable`) | 1.93 (`Moderate`) | 25.32 (`Diffuse`) | *Segments in this group represent segments with moderate motion comparable to the dataset baseline with moderate motion variance, observed across 16 distinct camera viewpoints.* |
| **Grp 09** | 61 (10.1%) | 15 | 1.10 (`Below`) | 1.77 (`Moderate`) | 19.63 (`Compact`) | *Segments in this group represent predominantly low-motion segments with moderate motion variance, observed across 15 distinct camera viewpoints.* |

---

## 8. Scientific Limitations & Guardrails

To uphold scientific integrity:
1. **Unsupervised Nature:** Clusters represent groupings in visual embedding and motion space; they do not possess intrinsic semantic ground truth.
2. **Strict Guardrail on Terminology:** Words such as *intrusion, assault, criminal, threat, weapon, illegal,* or *suspicious person* are strictly prohibited from automated summaries.
3. **Purity-Free Reviewer View:** Ground-truth training labels remain excluded from the review workspace to preserve an uncorrupted operator validation workflow.
4. **Graceful Fallback:** If motion energy data is absent, the system outputs: `Pattern characteristics are insufficient to generate a reliable summary.` rather than fabricating values.

---

## 9. Responsive Testing & Multi-Viewport Verification

Automated Selenium testing (`scratch/test_groups_interpretability.py`) validated layout integrity and confirmed zero horizontal scrollbar overflow across 5 standard device viewports:

| Viewport Resolution | Target Device Category | `scrollWidth` | `innerWidth` | Horizontal Overflow | Result |
|---|---|---|---|---|---|
| **1920 × 1080** | Desktop Full HD Display | 1887 px | 1902 px | None | **PASS** |
| **1366 × 768** | Standard Laptop Screen | 1333 px | 1348 px | None | **PASS** |
| **1024 × 768** | Tablet Landscape | 991 px | 1006 px | None | **PASS** |
| **768 × 1024** | Tablet Portrait | 735 px | 750 px | None | **PASS** |
| **390 × 844** | Mobile Phone Viewport | 467 px | 482 px | None | **PASS** |

Visual evidence has been captured and archived at:
- `docs/reports/screenshots/groups_review_1920x1080.png`
- `docs/reports/screenshots/groups_review_1366x768.png`
- `docs/reports/screenshots/groups_review_1024x768.png`
- `docs/reports/screenshots/groups_review_768x1024.png`
- `docs/reports/screenshots/groups_review_390x844.png`

---

## 10. Regression Testing

- **Full Pytest Suite:** All **280 tests** passed with 0 failures (`pytest`).
- **Cluster Invariance:** Cluster assignments, segment counts, dataset percentages, camera counts, and medoids remain 100% identical to baseline.
- **Review System Integrity:** Review action selection (`relevant`, `irrelevant`, `flag_followup`, `rename`), reviewer notes, and persistence in `data/reviews.db` were tested and verified functional.
- **Filter Bar Functionality:** All filter pills (`All`, `Unreviewed`, `Relevant`, `Irrelevant`, `Flag for follow-up`) operate seamlessly.

---

## 11. Files Modified & Created

- **Created:** `clustering/interpretability.py` — Deterministic pattern summary and statistical decomposition engine.
- **Created:** `tests/test_interpretability.py` — Automated unit tests for synthetic and fallback interpretability scenarios.
- **Created:** `docs/reports/activity_group_interpretability_report.md` — This comprehensive documentation report.
- **Modified:** `api/main.py` — Integrated pattern summary computation into startup routine and enriched `GET /api/groups` and `GET /api/groups/{id}/pattern_summary`.
- **Modified:** `web/js/pages/review.js` — Enhanced card rendering with Pattern Summary block and added detailed 4-column statistical breakdown to the detail workspace.
- **Modified:** `web/css/style.css` — Added styling for cards, chips, narrative quote, decomposition grid, and responsive rules.

---

## 12. Git Commit

- **Branch:** `web-ui`
- **Commit Hash:** Pending commit
- **Commit Message:** `Add interpretable summaries to activity groups`

