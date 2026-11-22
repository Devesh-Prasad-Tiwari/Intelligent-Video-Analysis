"""
Unit tests for data-driven cluster pattern summaries and interpretability
"""
import pytest
import pandas as pd
import numpy as np
from clustering.interpretability import compute_cluster_pattern_summaries


def test_compute_cluster_pattern_summaries_synthetic():
    test_ids = np.array([f"s_{i}" for i in range(20)])
    test_preds = np.array([0]*10 + [1]*10)
    test_dists = np.array([18.0]*10 + [25.0]*10)

    motion_df = pd.DataFrame({
        "energy": [1.0]*10 + [5.0]*10
    }, index=test_ids)

    segments_df = pd.DataFrame({
        "video_id": [f"vid_{i % 3}" for i in range(20)]
    }, index=test_ids)

    profiles = pd.DataFrame({
        "cluster_id": [0, 1],
        "size": [10, 10],
        "pct_of_dataset": [50.0, 50.0],
        "n_source_videos": [3, 3]
    })

    summaries = compute_cluster_pattern_summaries(
        test_ids, test_preds, test_dists, motion_df, segments_df, profiles
    )

    assert len(summaries) == 2
    assert 0 in summaries
    assert 1 in summaries

    # Group 0 has low energy (1.0 vs median ~3.0), should be below baseline
    assert summaries[0]["motion_profile"]["classification"] == "Below dataset baseline"
    assert summaries[0]["visual_consistency"]["classification"] == "Compact cluster"
    assert "summary_text" in summaries[0]

    # Group 1 has high energy (5.0 vs median ~3.0), should be above baseline
    assert summaries[1]["motion_profile"]["classification"] == "Above dataset baseline"
    assert summaries[1]["visual_consistency"]["classification"] == "Diffuse cluster"


def test_compute_cluster_pattern_summaries_missing_data():
    test_ids = np.array([f"s_{i}" for i in range(10)])
    test_preds = np.array([0]*10)
    test_dists = np.array([21.0]*10)
    segments_df = pd.DataFrame({"video_id": ["vid_0"]*10}, index=test_ids)
    profiles = pd.DataFrame({"cluster_id": [0], "size": [10], "pct_of_dataset": [100.0], "n_source_videos": [1]})

    summaries = compute_cluster_pattern_summaries(
        test_ids, test_preds, test_dists, None, segments_df, profiles
    )

    assert 0 in summaries
    assert summaries[0]["has_sufficient_data"] is False
    assert "Pattern characteristics are insufficient" in summaries[0]["summary_text"]

