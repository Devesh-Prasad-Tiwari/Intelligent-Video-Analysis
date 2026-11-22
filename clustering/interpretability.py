"""
clustering/interpretability.py
==============================
Data-driven interpretability engine for unsupervised activity clusters.

Provides transparent, deterministic pattern summaries based on:
  1. Optical flow motion energy distributions (median, mean, IQR, std dev).
  2. Dataset baseline comparisons (relative to held-out test split baseline).
  3. Visual cohesion in 512-d feature space (Euclidean distance to centroid).
  4. Spatial distribution (camera viewpoint count and dispersion).

Scientific Principles:
  - Clusters are discovered without supervision.
  - Descriptions reflect empirical statistical distributions, not semantic labels.
  - Strictly no automatic threat classification (no "intrusion", "threat", "assault").
  - Clear distinction between measured statistics and descriptive summaries.
"""

from typing import Dict, Any, Optional
import numpy as np
import pandas as pd


def compute_cluster_pattern_summaries(
    test_segment_ids: np.ndarray,
    test_predictions: np.ndarray,
    test_distances: np.ndarray,
    motion_energy_df: Optional[pd.DataFrame],
    segments_df: pd.DataFrame,
    cluster_profiles: pd.DataFrame,
) -> Dict[int, Dict[str, Any]]:
    """
    Compute transparent, data-supported pattern summaries for each discovered cluster.

    Parameters:
      test_segment_ids: Array of segment IDs in test split (shape [N])
      test_predictions: Cluster assignment per segment (shape [N], values 0..K-1)
      test_distances: Euclidean distance to assigned cluster centroid (shape [N])
      motion_energy_df: DataFrame indexed by segment_id with 'energy' column, or None
      segments_df: DataFrame indexed by segment_id with 'video_id' column
      cluster_profiles: DataFrame containing cluster_id, size, pct_of_dataset, n_source_videos

    Returns:
      Dict mapping cluster_id (int) -> pattern summary dict
    """
    summaries: Dict[int, Dict[str, Any]] = {}

    has_motion = (
        motion_energy_df is not None
        and not motion_energy_df.empty
        and "energy" in motion_energy_df.columns
    )

    # Compute baseline metrics on test set
    if has_motion:
        # Align test segments with motion energy
        valid_mask = [sid in motion_energy_df.index for sid in test_segment_ids]
        if any(valid_mask):
            test_energies = motion_energy_df.loc[test_segment_ids[valid_mask], "energy"].values
            base_median_energy = float(np.median(test_energies))
            base_mean_energy = float(np.mean(test_energies))
            base_std_energy = float(np.std(test_energies))
        else:
            has_motion = False
            base_median_energy = 0.0
            base_mean_energy = 0.0
            base_std_energy = 0.0
    else:
        base_median_energy = 0.0
        base_mean_energy = 0.0
        base_std_energy = 0.0

    base_dist_mean = float(np.mean(test_distances)) if len(test_distances) > 0 else 0.0

    # Process each cluster
    cluster_ids = sorted(list(set(int(cid) for cid in cluster_profiles["cluster_id"]))) if not cluster_profiles.empty else list(range(10))

    for gid in cluster_ids:
        mask = (test_predictions == gid)
        g_sids = test_segment_ids[mask]
        g_dists = test_distances[mask]
        n_clips = len(g_sids)

        # Camera count from segments metadata
        if len(g_sids) > 0 and "video_id" in segments_df.columns:
            valid_cams = [sid for sid in g_sids if sid in segments_df.index]
            g_cams = int(segments_df.loc[valid_cams, "video_id"].nunique()) if valid_cams else 0
        else:
            g_cams = 0

        # Mean centroid distance
        mean_dist = float(np.mean(g_dists)) if len(g_dists) > 0 else 0.0
        dist_std = float(np.std(g_dists)) if len(g_dists) > 0 else 0.0

        # Fallback if motion energy is unavailable
        if not has_motion or len(g_sids) == 0:
            summaries[gid] = {
                "summary_text": "Pattern characteristics are insufficient to generate a reliable summary.",
                "has_sufficient_data": False,
                "motion_profile": {
                    "classification": "Data unavailable",
                    "description": "Motion energy data unavailable",
                    "median": None,
                    "mean": None,
                    "std": None,
                    "baseline_median": None,
                    "baseline_mean": None,
                    "ratio_to_baseline": None,
                },
                "variability_profile": {
                    "classification": "Data unavailable",
                    "description": "Motion variability data unavailable",
                    "iqr": None,
                    "std": None,
                    "q25": None,
                    "q75": None,
                },
                "visual_consistency": {
                    "classification": "Moderate spread" if mean_dist <= 23.0 else "Diffuse cluster",
                    "description": f"Mean centroid distance: {mean_dist:.2f}",
                    "mean_distance": round(mean_dist, 2),
                    "std_distance": round(dist_std, 2),
                    "baseline_mean_distance": round(base_dist_mean, 2),
                },
                "camera_distribution": {
                    "unique_cameras": g_cams,
                    "description": f"Observed across {g_cams} distinct camera viewpoints" if g_cams > 1 else "Concentrated in a single camera sequence",
                },
                "clip_duration_sec": 8.0,
                "derivation_method": "Empirical comparison against held-out test split baselines.",
                "scientific_disclaimer": "Unsupervised cluster summaries describe empirical statistical distributions and do not infer operational incident types or threat levels.",
            }
            continue

        # Extract motion energies for this cluster
        valid_g_sids = [sid for sid in g_sids if sid in motion_energy_df.index]
        g_energies = motion_energy_df.loc[valid_g_sids, "energy"].values if valid_g_sids else np.array([])

        if len(g_energies) == 0:
            med_energy = 0.0
            mean_energy = 0.0
            std_energy = 0.0
            iqr_energy = 0.0
            q25, q75 = 0.0, 0.0
        else:
            med_energy = float(np.median(g_energies))
            mean_energy = float(np.mean(g_energies))
            std_energy = float(np.std(g_energies))
            q25 = float(np.percentile(g_energies, 25))
            q75 = float(np.percentile(g_energies, 75))
            iqr_energy = float(q75 - q25)

        # 1. Motion Intensity Classification relative to baseline (1.78)
        # Threshold justification: ±15% deviation from test set median baseline
        if med_energy < base_median_energy * 0.85:
            motion_class = "Below dataset baseline"
            motion_desc = "predominantly low-motion segments"
        elif med_energy > base_median_energy * 1.15:
            motion_class = "Above dataset baseline"
            motion_desc = "motion-heavy segments compared with the dataset baseline"
        else:
            motion_class = "Comparable to dataset baseline"
            motion_desc = "segments with moderate motion comparable to the dataset baseline"

        # 2. Activity Variability Classification
        # Threshold justification: IQR < 1.5 indicates tightly bounded variance; IQR > 3.0 indicates wide operational dispersion
        if iqr_energy < 1.5:
            var_class = "Low variability"
            var_desc = "relatively consistent motion patterns"
        elif iqr_energy > 3.0:
            var_class = "High variability"
            var_desc = "frequent activity variation across segments"
        else:
            var_class = "Moderate variability"
            var_desc = "moderate motion variance"

        # 3. Visual Cohesion / Centroid Spread Classification
        # Mean Euclidean distance in 512-d CLIP feature space
        if mean_dist < 20.0:
            cohesion_class = "Compact cluster"
            cohesion_desc = "high visual cohesion (close proximity to cluster centroid)"
        elif mean_dist > 23.0:
            cohesion_class = "Diffuse cluster"
            cohesion_desc = "broader visual dispersion around centroid"
        else:
            cohesion_class = "Moderate spread"
            cohesion_desc = "moderate visual similarity across segments"

        # 4. Camera Viewpoint Distribution
        if g_cams == 1:
            cam_desc = "concentrated in a single camera sequence"
        elif g_cams >= 20:
            cam_desc = f"widely distributed across {g_cams} distinct camera viewpoints"
        else:
            cam_desc = f"observed across {g_cams} distinct camera viewpoints"

        # Natural language summary sentence (scientifically neutral, non-accusatory)
        summary_sentence = (
            f"Segments in this group represent {motion_desc} with {var_desc}, {cam_desc}."
        )

        ratio = round(med_energy / base_median_energy, 2) if base_median_energy > 0 else 1.0

        summaries[gid] = {
            "summary_text": summary_sentence,
            "has_sufficient_data": True,
            "motion_profile": {
                "classification": motion_class,
                "description": motion_desc,
                "median": round(med_energy, 2),
                "mean": round(mean_energy, 2),
                "std": round(std_energy, 2),
                "baseline_median": round(base_median_energy, 2),
                "baseline_mean": round(base_mean_energy, 2),
                "ratio_to_baseline": ratio,
            },
            "variability_profile": {
                "classification": var_class,
                "description": var_desc,
                "iqr": round(iqr_energy, 2),
                "std": round(std_energy, 2),
                "q25": round(q25, 2),
                "q75": round(q75, 2),
            },
            "visual_consistency": {
                "classification": cohesion_class,
                "description": cohesion_desc,
                "mean_distance": round(mean_dist, 2),
                "std_distance": round(dist_std, 2),
                "baseline_mean_distance": round(base_dist_mean, 2),
            },
            "camera_distribution": {
                "unique_cameras": g_cams,
                "description": cam_desc,
            },
            "clip_duration_sec": 8.0,
            "derivation_method": (
                "Empirical comparison against held-out test split baselines. "
                "Motion intensity is derived from optical flow magnitude; "
                "visual spread is measured by Euclidean distance in 512-d CLIP feature space."
            ),
            "scientific_disclaimer": (
                "Unsupervised cluster summaries describe empirical statistical distributions "
                "and do not infer operational incident types or threat levels."
            ),
        }

    return summaries

