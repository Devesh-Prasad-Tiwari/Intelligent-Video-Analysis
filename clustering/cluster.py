"""
clustering/cluster.py
=====================
Stage 4 – Activity Signature Discovery / Unsupervised Clustering

Loads feature representations (embeddings, optical flow, or combined),
applies train-only preprocessing (StandardScaler + optional PCA),
fits clustering models (KMeans, Agglomerative, HDBSCAN),
assigns test segments to the nearest train centroid, and finds cluster medoids.

IMPORTANT: Labels are NEVER loaded or used in this module.
Evaluation with labels is performed exclusively inside eval/.

Usage:
------
    python -m clustering.cluster --features A --method kmeans --k 10
    python -m clustering.cluster --features B_log1p --method agglomerative --k 5
    python -m clustering.cluster --features C_w1 --method kmeans --k 15 --pca
"""

from __future__ import annotations

import argparse
import logging
import pathlib
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import AgglomerativeClustering, HDBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FEATURES_DIR = DATA_DIR / "features"
MODELS_DIR = ROOT / "models"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Feature Loading
# ─────────────────────────────────────────────────────────────────────────────

def load_feature_matrix(
    feature_set: str,
    features_dir: pathlib.Path = FEATURES_DIR,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Load segment feature vectors without labels.

    Feature options:
      - 'A' / 'embeddings': 512-d CLIP embeddings
      - 'B_raw': 18-d optical flow without log transform
      - 'B' / 'B_log1p': 18-d optical flow with log1p on magnitude columns (0..7 and 16..17)
      - 'C_w0.5': Combined (standardized B_log1p * 0.5 + standardized embeddings)
      - 'C_w1': Combined (standardized B_log1p * 1.0 + standardized embeddings)
      - 'C_w2': Combined (standardized B_log1p * 2.0 + standardized embeddings)

    Returns:
      (segment_ids, vectors) where segment_ids is shape (N,) str, vectors is (N, D) float32.
    """
    feature_set = feature_set.strip()

    if feature_set in ("A", "embeddings"):
        emb_path = features_dir / "embeddings.npz"
        if not emb_path.exists():
            raise FileNotFoundError(f"Missing embeddings cache: {emb_path}")
        with np.load(emb_path) as data:
            ids = data["segment_ids"].astype(str)
            vecs = data["vectors"].astype(np.float32)
        return ids, vecs

    elif feature_set == "B_raw":
        flow_path = features_dir / "optical_flow.npz"
        if not flow_path.exists():
            raise FileNotFoundError(f"Missing optical flow cache: {flow_path}")
        with np.load(flow_path) as data:
            ids = data["segment_ids"].astype(str)
            vecs = data["vectors"].astype(np.float32)
        return ids, vecs

    elif feature_set in ("B", "B_log1p", "motion"):
        flow_path = features_dir / "optical_flow.npz"
        if not flow_path.exists():
            raise FileNotFoundError(f"Missing optical flow cache: {flow_path}")
        with np.load(flow_path) as data:
            ids = data["segment_ids"].astype(str)
            vecs = data["vectors"].astype(np.float32).copy()
        # Apply log1p to magnitude histogram bins (0..7) and mean/std (16..17)
        vecs[:, 0:8] = np.log1p(vecs[:, 0:8])
        vecs[:, 16:18] = np.log1p(vecs[:, 16:18])
        return ids, vecs

    elif feature_set.startswith("C"):
        # Combined features require weighting motion block and concatenating
        # Determine weight w
        if "w0.5" in feature_set:
            w = 0.5
        elif "w2" in feature_set:
            w = 2.0
        else:
            w = 1.0  # default C_w1

        ids_flow, vecs_flow = load_feature_matrix("B_log1p", features_dir=features_dir)
        ids_emb, vecs_emb = load_feature_matrix("A", features_dir=features_dir)

        # Align segment IDs
        flow_map = dict(zip(ids_flow, vecs_flow))
        emb_map = dict(zip(ids_emb, vecs_emb))
        common_ids = [sid for sid in ids_flow if sid in emb_map]

        aligned_flow = np.stack([flow_map[sid] for sid in common_ids], axis=0)
        aligned_emb = np.stack([emb_map[sid] for sid in common_ids], axis=0)

        # Note: standardization will be done split-aware in preprocess_splits,
        # but to provide a unified raw matrix we store the blocks tuple or raw concat
        # We can return concatenated unstandardized with metadata, or handle cleanly.
        # Here we return concatenated [flow, emb] with shape (N, 18 + 512)
        # and let preprocess_combined handle block-wise standardization with weight w.
        vecs_combined = np.hstack([aligned_flow, aligned_emb])
        return np.array(common_ids, dtype=str), vecs_combined

    else:
        raise ValueError(f"Unknown feature set: {feature_set}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Preprocessing (Train-only Fit)
# ─────────────────────────────────────────────────────────────────────────────

def preprocess_features(
    X: np.ndarray,
    train_mask: np.ndarray,
    feature_set: str,
    use_pca: bool = False,
    pca_variance: float = 0.95,
    max_pca_components: int = 50,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """
    Standardize and optionally apply PCA, fitting strictly on train_mask.

    For combined features (C_*), the motion block (18-d) and embeddings block (512-d)
    are each standardized separately on train, motion is scaled by w, and concatenated.

    Parameters:
      X: (N, D) float32 feature matrix
      train_mask: (N,) bool array indicating train split
      feature_set: feature descriptor (e.g. 'A', 'B_log1p', 'C_w1')
      use_pca: whether to fit PCA after standardization
      pca_variance: target explained variance (default 0.95)
      max_pca_components: maximum components allowed (default 50)

    Returns:
      (X_train_proc, X_test_proc, artifacts_dict)
      artifacts_dict contains fitted scalers, pca (if used), and transformation pipeline.
    """
    artifacts: dict[str, Any] = {
        "feature_set": feature_set,
        "use_pca": use_pca,
    }

    X_train = X[train_mask]
    test_mask = ~train_mask
    X_test = X[test_mask] if np.any(test_mask) else np.empty((0, X.shape[1]), dtype=np.float32)

    if feature_set.startswith("C"):
        # Combined: split into motion (18-d) and embeddings (512-d)
        w = 1.0
        if "w0.5" in feature_set:
            w = 0.5
        elif "w2" in feature_set:
            w = 2.0

        flow_dim = 18
        X_flow_train = X_train[:, :flow_dim]
        X_emb_train = X_train[:, flow_dim:]
        X_flow_test = X_test[:, :flow_dim] if len(X_test) > 0 else np.empty((0, flow_dim), dtype=np.float32)
        X_emb_test = X_test[:, flow_dim:] if len(X_test) > 0 else np.empty((0, X.shape[1] - flow_dim), dtype=np.float32)

        scaler_flow = StandardScaler()
        scaler_flow.fit(X_flow_train)
        scaler_emb = StandardScaler()
        scaler_emb.fit(X_emb_train)

        X_flow_train_std = scaler_flow.transform(X_flow_train) * w
        X_emb_train_std = scaler_emb.transform(X_emb_train)
        X_train_std = np.hstack([X_flow_train_std, X_emb_train_std]).astype(np.float32)

        if len(X_test) > 0:
            X_flow_test_std = scaler_flow.transform(X_flow_test) * w
            X_emb_test_std = scaler_emb.transform(X_emb_test)
            X_test_std = np.hstack([X_flow_test_std, X_emb_test_std]).astype(np.float32)
        else:
            X_test_std = np.empty((0, X_train_std.shape[1]), dtype=np.float32)

        artifacts["scaler_motion"] = scaler_flow
        artifacts["scaler_emb"] = scaler_emb
        artifacts["weight_w"] = w
        artifacts["scaler"] = None  # block-wise scalers stored above
    else:
        scaler = StandardScaler()
        scaler.fit(X_train)
        X_train_std = scaler.transform(X_train).astype(np.float32)
        X_test_std = scaler.transform(X_test).astype(np.float32) if len(X_test) > 0 else np.empty((0, X.shape[1]), dtype=np.float32)
        artifacts["scaler"] = scaler

    # PCA step (if requested)
    pca = None
    if use_pca:
        # Fit PCA on train to explain 95% variance or max 50 components, whichever is fewer
        pca_temp = PCA(n_components=pca_variance, random_state=42)
        pca_temp.fit(X_train_std)
        n_comp = min(max_pca_components, pca_temp.n_components_)
        # Also ensure n_comp does not exceed number of input features or samples
        n_comp = min(n_comp, X_train_std.shape[1], X_train_std.shape[0])

        pca = PCA(n_components=n_comp, random_state=42)
        pca.fit(X_train_std)
        X_train_proc = pca.transform(X_train_std).astype(np.float32)
        X_test_proc = pca.transform(X_test_std).astype(np.float32) if len(X_test_std) > 0 else np.empty((0, n_comp), dtype=np.float32)
        artifacts["pca"] = pca
        artifacts["n_pca_components"] = n_comp
        artifacts["pca_explained_variance_ratio_sum"] = float(pca.explained_variance_ratio_.sum())
    else:
        X_train_proc = X_train_std
        X_test_proc = X_test_std
        artifacts["pca"] = None

    return X_train_proc, X_test_proc, artifacts


def transform_new_samples(
    X_new: np.ndarray,
    artifacts: dict[str, Any],
) -> np.ndarray:
    """
    Transform new segments using pre-fitted artifacts (scaler + PCA).
    """
    feature_set = artifacts.get("feature_set", "A")
    if feature_set.startswith("C"):
        w = artifacts.get("weight_w", 1.0)
        scaler_flow = artifacts["scaler_motion"]
        scaler_emb = artifacts["scaler_emb"]
        flow_dim = 18
        X_flow = scaler_flow.transform(X_new[:, :flow_dim]) * w
        X_emb = scaler_emb.transform(X_new[:, flow_dim:])
        X_std = np.hstack([X_flow, X_emb]).astype(np.float32)
    else:
        scaler = artifacts["scaler"]
        X_std = scaler.transform(X_new).astype(np.float32)

    pca = artifacts.get("pca")
    if pca is not None:
        return pca.transform(X_std).astype(np.float32)
    return X_std


# ─────────────────────────────────────────────────────────────────────────────
# 3. Model Fitting & Centroids
# ─────────────────────────────────────────────────────────────────────────────

def fit_clustering_model(
    X_train: np.ndarray,
    method: str = "kmeans",
    k: int = 10,
    min_cluster_size: int = 15,
    seed: int = 42,
) -> tuple[Any, np.ndarray, np.ndarray, list[int]]:
    """
    Fit clustering model on train features only.

    Parameters:
      X_train: (N_train, D) feature array
      method: 'kmeans', 'agglomerative', or 'hdbscan'
      k: number of clusters for kmeans / agglomerative
      min_cluster_size: parameter for hdbscan
      seed: random state

    Returns:
      (fitted_model, train_labels, centroids, active_cluster_ids)
      centroids shape: (n_clusters, D)
    """
    method = method.lower().strip()

    if method == "kmeans":
        model = KMeans(n_clusters=k, n_init=10, random_state=seed)
        train_labels = model.fit_predict(X_train)
        centroids = model.cluster_centers_.astype(np.float32)
        active_ids = list(range(k))
        return model, train_labels, centroids, active_ids

    elif method == "agglomerative":
        model = AgglomerativeClustering(n_clusters=k, linkage="ward")
        train_labels = model.fit_predict(X_train)
        active_ids = sorted(list(np.unique(train_labels)))
        # Compute cluster centroids as the mean of train points in each cluster
        centroids_list = []
        for cid in active_ids:
            mask = train_labels == cid
            centroids_list.append(X_train[mask].mean(axis=0))
        centroids = np.stack(centroids_list, axis=0).astype(np.float32)
        return model, train_labels, centroids, active_ids

    elif method == "hdbscan":
        model = HDBSCAN(min_cluster_size=min_cluster_size)
        train_labels = model.fit_predict(X_train)
        # HDBSCAN may assign -1 to noise
        unique_labels = sorted(list(np.unique(train_labels)))
        non_noise_ids = [cid for cid in unique_labels if cid >= 0]

        centroids_list = []
        for cid in non_noise_ids:
            mask = train_labels == cid
            centroids_list.append(X_train[mask].mean(axis=0))

        if len(centroids_list) > 0:
            centroids = np.stack(centroids_list, axis=0).astype(np.float32)
            active_ids = non_noise_ids
        else:
            # Fallback if everything is noise
            centroids = np.empty((0, X_train.shape[1]), dtype=np.float32)
            active_ids = []

        return model, train_labels, centroids, active_ids

    else:
        raise ValueError(f"Unsupported clustering method: {method}")


def assign_to_centroids(
    X_samples: np.ndarray,
    centroids: np.ndarray,
    active_cluster_ids: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Assign samples to the nearest train centroid using Euclidean distance.

    Parameters:
      X_samples: (N, D)
      centroids: (C, D)
      active_cluster_ids: list of cluster IDs matching rows of centroids.

    Returns:
      (assigned_labels, min_distances)
    """
    if len(X_samples) == 0:
        return np.array([], dtype=int), np.array([], dtype=np.float32)
    if len(centroids) == 0:
        return np.full(len(X_samples), -1, dtype=int), np.full(len(X_samples), np.inf, dtype=np.float32)

    # Compute pairwise Euclidean distances
    dist_matrix = cdist(X_samples, centroids, metric="euclidean")
    nearest_idx = np.argmin(dist_matrix, axis=1)
    min_dist = dist_matrix[np.arange(len(X_samples)), nearest_idx]

    if active_cluster_ids is not None:
        assigned_labels = np.array([active_cluster_ids[idx] for idx in nearest_idx], dtype=int)
    else:
        assigned_labels = nearest_idx.astype(int)

    return assigned_labels, min_dist.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Representatives / Centroid-Nearest Clips
# ─────────────────────────────────────────────────────────────────────────────

def find_cluster_medoids(
    X: np.ndarray,
    labels: np.ndarray,
    segment_ids: np.ndarray,
    centroids: np.ndarray,
    active_cluster_ids: list[int],
) -> list[dict[str, Any]]:
    """
    Find the centroid-nearest representative segment (closest sample to cluster centroid) for each cluster.

    Mathematical definition:
        m_k = argmin_{x in S_k} ||x - mu_k||_2

    Returns list of dicts with cluster_id, medoid_segment_id, distance_to_centroid, cluster_size.
    """
    results = []
    for idx, cid in enumerate(active_cluster_ids):
        mask = labels == cid
        c_size = int(mask.sum())
        if c_size == 0:
            continue
        c_X = X[mask]
        c_ids = segment_ids[mask]
        c_centroid = centroids[idx:idx + 1]

        dists = cdist(c_X, c_centroid, metric="euclidean").squeeze(axis=1)
        best_i = int(np.argmin(dists))
        results.append({
            "cluster_id": int(cid),
            "medoid_segment_id": str(c_ids[best_i]),
            "distance_to_centroid": float(dists[best_i]),
            "cluster_size": c_size,
        })
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 5. CLI Execution
# ─────────────────────────────────────────────────────────────────────────────

def run_clustering_cli() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 – Activity Signature Discovery")
    parser.add_argument("--features", default="A", choices=["A", "B_raw", "B_log1p", "C_w0.5", "C_w1", "C_w2"],
                        help="Feature representation")
    parser.add_argument("--method", default="kmeans", choices=["kmeans", "agglomerative", "hdbscan"],
                        help="Clustering algorithm")
    parser.add_argument("--k", type=int, default=10, help="Number of clusters for KMeans / Agglomerative")
    parser.add_argument("--min_cluster_size", type=int, default=15, help="min_cluster_size for HDBSCAN")
    parser.add_argument("--pca", action="store_true", help="Apply PCA (95 percent variance or max 50 components)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save_model", action="store_true", default=True, help="Save model artifacts")

    args = parser.parse_args()

    # Load splits from segments.csv (for split assignment only; NO labels used!)
    segments_path = DATA_DIR / "segments.csv"
    if not segments_path.exists():
        raise FileNotFoundError(f"Missing segments file: {segments_path}")

    segments_df = pd.read_csv(segments_path)
    split_map = dict(zip(segments_df["segment_id"].astype(str), segments_df["split"].astype(str)))

    # Load features
    segment_ids, X = load_feature_matrix(args.features)
    train_mask = np.array([split_map.get(sid, "train") == "train" for sid in segment_ids], dtype=bool)

    log.info("Loaded feature %s with shape %s (%d train, %d test).",
             args.features, X.shape, train_mask.sum(), (~train_mask).sum())

    # Preprocess strictly on train
    X_train_proc, X_test_proc, artifacts = preprocess_features(
        X,
        train_mask=train_mask,
        feature_set=args.features,
        use_pca=args.pca,
    )

    # Fit model on train
    model, train_labels, centroids, active_ids = fit_clustering_model(
        X_train_proc,
        method=args.method,
        k=args.k,
        min_cluster_size=args.min_cluster_size,
        seed=args.seed,
    )

    log.info("Fitted %s on train split: %d clusters formed.", args.method, len(active_ids))

    # Assign test samples to nearest train centroid
    test_labels, test_dists = assign_to_centroids(
        X_test_proc,
        centroids=centroids,
        active_cluster_ids=active_ids,
    )

    # Find medoids on train
    train_ids = segment_ids[train_mask]
    medoids = find_cluster_medoids(X_train_proc, train_labels, train_ids, centroids, active_ids)

    log.info("Identified %d cluster medoids.", len(medoids))
    for m in medoids[:5]:
        log.info("  Cluster %d (size %d) -> medoid %s (dist %.4f)",
                 m["cluster_id"], m["cluster_size"], m["medoid_segment_id"], m["distance_to_centroid"])
    if len(medoids) > 5:
        log.info("  ... and %d more clusters.", len(medoids) - 5)

    if args.save_model:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = MODELS_DIR / f"{args.features}_{args.method}_k{args.k}{'_pca' if args.pca else ''}.joblib"
        bundle = {
            "feature_set": args.features,
            "method": args.method,
            "k": args.k,
            "use_pca": args.pca,
            "artifacts": artifacts,
            "model": model,
            "centroids": centroids,
            "active_cluster_ids": active_ids,
            "medoids": medoids,
        }
        joblib.dump(bundle, out_path)
        log.info("Saved model bundle to %s", out_path)


if __name__ == "__main__":
    run_clustering_cli()
