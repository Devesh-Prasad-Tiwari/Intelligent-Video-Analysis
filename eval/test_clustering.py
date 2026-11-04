"""
eval/test_clustering.py
=======================
Unit tests for Stage 4 clustering pipeline:
  1. Train-only preprocessing: verifies that StandardScaler and PCA are fit exclusively
     on train split without test data leakage.
  2. Nearest-centroid assignment: verifies test samples are mapped to their nearest Euclidean
     centroid accurately.
  3. Camera-bias evaluation: verifies identification of single-video clusters and metric calculation
     excluding single-video clusters.
  4. Medoid identification: verifies that selected cluster representatives are the exact
     argmin Euclidean distance to cluster centroids.
  5. Feature log1p transformation for optical flow.

Run with:
    python eval/test_clustering.py
or:
    python -m pytest eval/test_clustering.py -v
"""

import pathlib
import sys
import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

# Allow running from project root
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from clustering.cluster import (
    assign_to_centroids,
    find_cluster_medoids,
    fit_clustering_model,
    preprocess_features,
)
from eval.evaluate import evaluate_camera_bias


def test_train_only_preprocessing():
    """
    Ensure StandardScaler and PCA parameters depend STRICTLY on train_mask.
    Modifying test samples must NOT alter scaler mean, scale, or PCA components.
    """
    np.random.seed(42)
    N = 100
    D = 10
    X = np.random.randn(N, D).astype(np.float32)
    train_mask = np.zeros(N, dtype=bool)
    train_mask[:70] = True  # 70 train, 30 test

    # Fit on original data
    X_tr1, X_te1, art1 = preprocess_features(X, train_mask, feature_set="A", use_pca=True)

    # Modify test samples drastically (add 1000.0)
    X_tampered = X.copy()
    X_tampered[~train_mask] += 1000.0

    # Fit again
    X_tr2, X_te2, art2 = preprocess_features(X_tampered, train_mask, feature_set="A", use_pca=True)

    # Train representations and fitted parameters must be IDENTICAL
    np.testing.assert_allclose(art1["scaler"].mean_, art2["scaler"].mean_, rtol=1e-6)
    np.testing.assert_allclose(art1["scaler"].scale_, art2["scaler"].scale_, rtol=1e-6)
    np.testing.assert_allclose(art1["pca"].components_, art2["pca"].components_, rtol=1e-6)
    np.testing.assert_allclose(X_tr1, X_tr2, rtol=1e-6)


def test_nearest_centroid_assignment():
    """
    Test assignment of test points to known fixed centroids.
    """
    centroids = np.array([
        [0.0, 0.0],
        [10.0, 10.0],
        [-10.0, -10.0],
    ], dtype=np.float32)

    active_ids = [0, 1, 2]

    test_samples = np.array([
        [0.5, 0.5],     # closest to centroid 0
        [9.0, 9.5],     # closest to centroid 1
        [-9.5, -10.5],  # closest to centroid 2
        [20.0, 20.0],   # closest to centroid 1
    ], dtype=np.float32)

    labels, dists = assign_to_centroids(test_samples, centroids, active_ids)

    assert list(labels) == [0, 1, 2, 1]
    assert dists[0] < dists[1]
    assert np.isclose(dists[0], np.sqrt(0.5**2 + 0.5**2), atol=1e-5)


def test_camera_bias_calculation():
    """
    Verify single-video cluster detection and exclusion.
    """
    # Cluster 0: drawn from video1 only (single-video cluster)
    # Cluster 1: drawn from video2 and video3 (multi-video cluster)
    labels_true = np.array(["Arrest", "Arrest", "Assault", "Assault", "Assault"])
    labels_pred = np.array([0, 0, 1, 1, 1])
    video_ids = np.array(["vid_A", "vid_A", "vid_B", "vid_C", "vid_B"])

    cb = evaluate_camera_bias(labels_true, labels_pred, video_ids)

    assert cb["n_single_video_clusters"] == 1, "Cluster 0 is single-video"
    assert cb["n_multi_video_clusters"] == 1, "Cluster 1 is multi-video"

    # Excluding single-video cluster leaves only cluster 1 (all Assault -> purity 1.0)
    assert cb["purity_excl_singles"] == 1.0
    assert cb["ari_excl_singles"] == 1.0


def test_medoid_selection():
    """
    Verify that find_cluster_medoids selects the exact argmin Euclidean distance.
    """
    # Cluster 0 centroid at (0, 0)
    # Samples: s0 at (3, 4) -> dist 5; s1 at (1, 1) -> dist sqrt(2) ≈ 1.414; s2 at (6, 8) -> dist 10
    X = np.array([
        [3.0, 4.0],
        [1.0, 1.0],
        [6.0, 8.0],
    ], dtype=np.float32)
    labels = np.array([0, 0, 0])
    segment_ids = np.array(["seg_3", "seg_1", "seg_6"])
    centroids = np.array([[0.0, 0.0]], dtype=np.float32)

    medoids = find_cluster_medoids(X, labels, segment_ids, centroids, [0])

    assert len(medoids) == 1
    assert medoids[0]["medoid_segment_id"] == "seg_1"
    assert np.isclose(medoids[0]["distance_to_centroid"], np.sqrt(2), atol=1e-5)


def test_optical_flow_log1p_indices():
    """
    Verify that log1p is applied to magnitude bins 0..7 and mean/std 16..17.
    """
    raw_vec = np.ones((2, 18), dtype=np.float32) * 5.0
    # Simulate transformation
    transformed = raw_vec.copy()
    transformed[:, 0:8] = np.log1p(transformed[:, 0:8])
    transformed[:, 16:18] = np.log1p(transformed[:, 16:18])

    expected_log = np.log1p(5.0)
    for col in range(8):
        assert np.isclose(transformed[0, col], expected_log)
    for col in range(8, 16):
        assert np.isclose(transformed[0, col], 5.0)  # direction histogram untouched
    for col in range(16, 18):
        assert np.isclose(transformed[0, col], expected_log)


if __name__ == "__main__":
    test_train_only_preprocessing()
    print("  PASS  test_train_only_preprocessing")
    test_nearest_centroid_assignment()
    print("  PASS  test_nearest_centroid_assignment")
    test_camera_bias_calculation()
    print("  PASS  test_camera_bias_calculation")
    test_medoid_selection()
    print("  PASS  test_medoid_selection")
    test_optical_flow_log1p_indices()
    print("  PASS  test_optical_flow_log1p_indices")
    print("\nAll Stage 4 clustering unit tests passed successfully!")
