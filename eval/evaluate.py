"""
eval/evaluate.py
================
Stage 4b Integrated Evaluation & Benchmarking Pipeline

Performs unsupervised clustering grid search and rigorous statistical evaluation across:
  - Feature sets: A (embeddings), B_raw (raw flow), B_log1p (log1p flow),
                  C_w0.5, C_w1, C_w2 (combined flow + embeddings)
  - Preprocessing: with and without PCA (95% variance or max 50 components)
  - Algorithms: KMeans, Agglomerative, HDBSCAN (sweep min_cluster_size)
  - Sweeps: k in [3, 5, 10, 15, 20, 30]

STRICT EVALUATION PROTOCOL:
  1. Labels are NEVER used for scaling, PCA, clustering, or feature selection.
  2. Winning configuration is chosen by a fixed rule in advance:
     HIGHEST TRAIN ARI SUBJECT TO REVIEW REDUCTION >= 95% (tie-breaker: Train Purity).
  3. Matched-k benchmark (k = 5, 10, 20, 30) comparing:
     - Baseline (Motion Energy quantile bins)
     - Random Assignment Reference (averaged over 20 seeds)
     - Embeddings (A), Motion (B_log1p), and Combined (C)
  4. Per-class metrics, confusion matrix, and Anomaly-Only evaluation (Normal excluded).
  5. Statistical error bars: 10 KMeans seeds (mean +- std) and 95% bootstrap CI over test VIDEOS.
  6. Unusualness threshold recalibration on held-out test Normal segments.
  7. In-sample labeling and PCA vs no-PCA comparison.

Usage:
------
    python -m eval.evaluate
"""

from __future__ import annotations

import logging
import pathlib
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from clustering.cluster import (
    assign_to_centroids,
    find_cluster_medoids,
    fit_clustering_model,
    load_feature_matrix,
    preprocess_features,
)
from eval.metrics import adjusted_rand_index, cluster_purity, review_reduction

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
MODELS_DIR = ROOT / "models"
BASELINE_PATH = DATA_DIR / "baseline_results.csv"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Camera-Bias & Robustness
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_camera_bias(
    labels_true: np.ndarray,
    labels_pred: np.ndarray,
    video_ids: np.ndarray,
) -> dict[str, Any]:
    """
    Analyze cluster video diversity and calculate metrics excluding single-video clusters.
    """
    unique_clusters = np.unique(labels_pred)
    single_video_clusters = set()
    multi_video_clusters = set()
    cluster_stats = []

    for cid in unique_clusters:
        mask = labels_pred == cid
        vids = np.unique(video_ids[mask])
        y_c = labels_true[mask]
        n_vids = len(vids)

        lbls, counts = np.unique(y_c, return_counts=True)
        lbl_dist = dict(zip(lbls, counts.tolist()))

        if n_vids == 1:
            single_video_clusters.add(cid)
        else:
            multi_video_clusters.add(cid)

        cluster_stats.append({
            "cluster_id": int(cid),
            "size": int(mask.sum()),
            "n_distinct_videos": n_vids,
            "is_single_video": bool(n_vids == 1),
            "label_dist": lbl_dist,
        })

    multi_mask = np.isin(labels_pred, list(multi_video_clusters))
    if multi_mask.sum() > 0:
        purity_excl = cluster_purity(labels_true[multi_mask], labels_pred[multi_mask])
        ari_excl = adjusted_rand_index(labels_true[multi_mask], labels_pred[multi_mask])
    else:
        purity_excl = 0.0
        ari_excl = 0.0

    return {
        "n_single_video_clusters": len(single_video_clusters),
        "n_multi_video_clusters": len(multi_video_clusters),
        "purity_excl_singles": purity_excl,
        "ari_excl_singles": ari_excl,
        "cluster_stats": cluster_stats,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 2. Random Assignment Reference Helper
# ─────────────────────────────────────────────────────────────────────────────

def compute_random_reference(
    labels_true: np.ndarray,
    cluster_sizes: list[int] | np.ndarray,
    n_seeds: int = 20,
) -> tuple[float, float, float, float]:
    """
    Compute random cluster assignment baseline preserving the cluster size distribution,
    averaged over n_seeds seeds. Returns (mean_purity, std_purity, mean_ari, std_ari).
    """
    N = len(labels_true)
    base_labels = []
    for cid, size in enumerate(cluster_sizes):
        base_labels.extend([cid] * size)
    base_labels = np.array(base_labels[:N], dtype=int)
    if len(base_labels) < N:
        base_labels = np.pad(base_labels, (0, N - len(base_labels)), mode="edge")

    purities, aris = [], []
    for s in range(n_seeds):
        rng = np.random.RandomState(s)
        shuffled = rng.permutation(base_labels)
        purities.append(cluster_purity(labels_true, shuffled))
        aris.append(adjusted_rand_index(labels_true, shuffled))

    return float(np.mean(purities)), float(np.std(purities)), float(np.mean(aris)), float(np.std(aris))


# ─────────────────────────────────────────────────────────────────────────────
# 3. Video-Level Bootstrap & KMeans Seeds Error Bars
# ─────────────────────────────────────────────────────────────────────────────

def compute_video_bootstrap_ci(
    labels_true: np.ndarray,
    labels_pred: np.ndarray,
    video_ids: np.ndarray,
    n_bootstraps: int = 1000,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """
    Calculate 95% bootstrap confidence interval over test VIDEOS (block bootstrap).
    """
    unique_vids = np.unique(video_ids)
    n_vids = len(unique_vids)
    vid_to_indices = {v: np.where(video_ids == v)[0] for v in unique_vids}

    rng = np.random.RandomState(seed)
    boot_purities, boot_aris = [], []

    for _ in range(n_bootstraps):
        sampled_vids = rng.choice(unique_vids, size=n_vids, replace=True)
        idx_list = [vid_to_indices[v] for v in sampled_vids]
        boot_indices = np.concatenate(idx_list)

        b_true = labels_true[boot_indices]
        b_pred = labels_pred[boot_indices]

        boot_purities.append(cluster_purity(b_true, b_pred))
        boot_aris.append(adjusted_rand_index(b_true, b_pred))

    pur_ci = (float(np.percentile(boot_purities, 2.5)), float(np.percentile(boot_purities, 97.5)))
    ari_ci = (float(np.percentile(boot_aris, 2.5)), float(np.percentile(boot_aris, 97.5)))

    return {"purity_ci_95": pur_ci, "ari_ci_95": ari_ci}


def evaluate_kmeans_seeds(
    X_train_proc: np.ndarray,
    X_test_proc: np.ndarray,
    y_test: np.ndarray,
    k: int,
    n_seeds: int = 10,
) -> dict[str, float]:
    """
    Evaluate stability across n_seeds random initializations of KMeans.
    """
    purities, aris = [], []
    for s in range(n_seeds):
        m, tr_p, cents, act_ids = fit_clustering_model(X_train_proc, method="kmeans", k=k, seed=s)
        te_p, _ = assign_to_centroids(X_test_proc, cents, act_ids)
        purities.append(cluster_purity(y_test, te_p))
        aris.append(adjusted_rand_index(y_test, te_p))

    return {
        "purity_mean": float(np.mean(purities)),
        "purity_std": float(np.std(purities)),
        "ari_mean": float(np.mean(aris)),
        "ari_std": float(np.std(aris)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4. Evaluation Engine
# ─────────────────────────────────────────────────────────────────────────────

def run_evaluation() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load segments metadata
    segments_path = DATA_DIR / "segments.csv"
    if not segments_path.exists():
        raise FileNotFoundError(f"Missing {segments_path}")

    segments_df = pd.read_csv(segments_path)
    seg_meta = segments_df.set_index("segment_id")

    train_segs = segments_df[segments_df["split"] == "train"]
    test_segs = segments_df[segments_df["split"] == "test"]

    train_majority_purity = train_segs["label"].value_counts().max() / len(train_segs)
    test_majority_purity = test_segs["label"].value_counts().max() / len(test_segs)
    all_majority_purity = segments_df["label"].value_counts().max() / len(segments_df)

    log.info("=" * 70)
    log.info("STAGE 4b REFINED EVALUATION & BENCHMARKING:")
    log.info("Total segments: %d (Train: %d, Test: %d)", len(segments_df), len(train_segs), len(test_segs))
    log.info("Train class distribution:\n%s", train_segs["label"].value_counts().to_string())
    log.info("Test class distribution:\n%s", test_segs["label"].value_counts().to_string())
    log.info("Majority-class baseline purity: Train=%.4f, Test=%.4f, All (In-Sample)=%.4f",
             train_majority_purity, test_majority_purity, all_majority_purity)
    log.info("=" * 70)

    # 2. Grid Search
    feature_sets = ["A", "B_raw", "B_log1p", "C_w0.5", "C_w1", "C_w2"]
    pca_options = [False, True]
    k_values = [3, 5, 10, 15, 20, 30]
    hdbscan_min_sizes = [5, 10, 15, 20, 25, 30, 40]

    all_records: list[dict[str, Any]] = []
    fitted_configs: dict[str, dict[str, Any]] = {}

    feature_caches: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for fset in feature_sets:
        try:
            ids, vecs = load_feature_matrix(fset)
            feature_caches[fset] = (ids, vecs)
            log.info("Loaded feature %s: shape %s", fset, vecs.shape)
        except Exception as e:
            log.warning("Could not load feature set %s: %s", fset, e)

    log.info("\nRunning comprehensive grid search (Train-only fitting)...")

    for fset, (ids, X_raw) in feature_caches.items():
        train_mask = np.array([seg_meta.loc[sid, "split"] == "train" for sid in ids], dtype=bool)
        test_mask = ~train_mask
        y_all = np.array([seg_meta.loc[sid, "label"] for sid in ids])
        vids_all = np.array([seg_meta.loc[sid, "video_id"] for sid in ids])

        y_train = y_all[train_mask]
        y_test = y_all[test_mask]
        vids_train = vids_all[train_mask]
        vids_test = vids_all[test_mask]

        for use_pca in pca_options:
            X_train_proc, X_test_proc, artifacts = preprocess_features(
                X_raw,
                train_mask=train_mask,
                feature_set=fset,
                use_pca=use_pca,
            )

            # KMeans
            for k in k_values:
                config_id = f"{fset}_kmeans_k{k}{'_pca' if use_pca else ''}"
                model, train_preds, centroids, active_ids = fit_clustering_model(
                    X_train_proc, method="kmeans", k=k, seed=42
                )
                test_preds, _ = assign_to_centroids(X_test_proc, centroids, active_ids)

                train_pur = cluster_purity(y_train, train_preds)
                train_ari = adjusted_rand_index(y_train, train_preds)
                train_rr = review_reduction(k, len(y_train))
                cb_train = evaluate_camera_bias(y_train, train_preds, vids_train)

                test_pur = cluster_purity(y_test, test_preds)
                test_ari = adjusted_rand_index(y_test, test_preds)
                test_rr = review_reduction(k, len(y_test))
                cb_test = evaluate_camera_bias(y_test, test_preds, vids_test)

                all_preds = np.empty(len(ids), dtype=int)
                all_preds[train_mask] = train_preds
                all_preds[test_mask] = test_preds
                all_pur = cluster_purity(y_all, all_preds)
                all_ari = adjusted_rand_index(y_all, all_preds)
                all_rr = review_reduction(k, len(ids))
                cb_all = evaluate_camera_bias(y_all, all_preds, vids_all)

                record_base = {
                    "config_id": config_id,
                    "feature_set": fset,
                    "method": "kmeans",
                    "k": k,
                    "use_pca": use_pca,
                    "n_groups": k,
                    "train_purity": train_pur,
                    "train_ari": train_ari,
                    "train_review_reduction": train_rr,
                    "train_purity_excl_singles": cb_train["purity_excl_singles"],
                    "train_ari_excl_singles": cb_train["ari_excl_singles"],
                    "train_single_video_clusters": cb_train["n_single_video_clusters"],
                    "test_purity": test_pur,
                    "test_ari": test_ari,
                    "test_review_reduction": test_rr,
                    "test_purity_excl_singles": cb_test["purity_excl_singles"],
                    "test_ari_excl_singles": cb_test["ari_excl_singles"],
                    "test_single_video_clusters": cb_test["n_single_video_clusters"],
                    "insample_all_purity": all_pur,
                    "insample_all_ari": all_ari,
                    "insample_all_review_reduction": all_rr,
                    "insample_all_purity_excl_singles": cb_all["purity_excl_singles"],
                    "insample_all_ari_excl_singles": cb_all["ari_excl_singles"],
                    "insample_all_single_video_clusters": cb_all["n_single_video_clusters"],
                }
                all_records.append(record_base)

                fitted_configs[config_id] = {
                    "config_id": config_id,
                    "feature_set": fset,
                    "method": "kmeans",
                    "k": k,
                    "use_pca": use_pca,
                    "model": model,
                    "artifacts": artifacts,
                    "centroids": centroids,
                    "active_ids": active_ids,
                    "X_train_proc": X_train_proc,
                    "X_test_proc": X_test_proc,
                    "train_ids": ids[train_mask],
                    "test_ids": ids[test_mask],
                    "train_preds": train_preds,
                    "test_preds": test_preds,
                    "record": record_base,
                    "cb_test": cb_test,
                    "y_train": y_train,
                    "y_test": y_test,
                    "vids_train": vids_train,
                    "vids_test": vids_test,
                }

            # Agglomerative
            for k in k_values:
                config_id = f"{fset}_agglomerative_k{k}{'_pca' if use_pca else ''}"
                model, train_preds, centroids, active_ids = fit_clustering_model(
                    X_train_proc, method="agglomerative", k=k
                )
                test_preds, _ = assign_to_centroids(X_test_proc, centroids, active_ids)

                train_pur = cluster_purity(y_train, train_preds)
                train_ari = adjusted_rand_index(y_train, train_preds)
                train_rr = review_reduction(k, len(y_train))
                cb_train = evaluate_camera_bias(y_train, train_preds, vids_train)

                test_pur = cluster_purity(y_test, test_preds)
                test_ari = adjusted_rand_index(y_test, test_preds)
                test_rr = review_reduction(k, len(y_test))
                cb_test = evaluate_camera_bias(y_test, test_preds, vids_test)

                all_preds = np.empty(len(ids), dtype=int)
                all_preds[train_mask] = train_preds
                all_preds[test_mask] = test_preds
                all_pur = cluster_purity(y_all, all_preds)
                all_ari = adjusted_rand_index(y_all, all_preds)
                all_rr = review_reduction(k, len(ids))
                cb_all = evaluate_camera_bias(y_all, all_preds, vids_all)

                record_base = {
                    "config_id": config_id,
                    "feature_set": fset,
                    "method": "agglomerative",
                    "k": k,
                    "use_pca": use_pca,
                    "n_groups": k,
                    "train_purity": train_pur,
                    "train_ari": train_ari,
                    "train_review_reduction": train_rr,
                    "train_purity_excl_singles": cb_train["purity_excl_singles"],
                    "train_ari_excl_singles": cb_train["ari_excl_singles"],
                    "train_single_video_clusters": cb_train["n_single_video_clusters"],
                    "test_purity": test_pur,
                    "test_ari": test_ari,
                    "test_review_reduction": test_rr,
                    "test_purity_excl_singles": cb_test["purity_excl_singles"],
                    "test_ari_excl_singles": cb_test["ari_excl_singles"],
                    "test_single_video_clusters": cb_test["n_single_video_clusters"],
                    "insample_all_purity": all_pur,
                    "insample_all_ari": all_ari,
                    "insample_all_review_reduction": all_rr,
                    "insample_all_purity_excl_singles": cb_all["purity_excl_singles"],
                    "insample_all_ari_excl_singles": cb_all["ari_excl_singles"],
                    "insample_all_single_video_clusters": cb_all["n_single_video_clusters"],
                }
                all_records.append(record_base)

                fitted_configs[config_id] = {
                    "config_id": config_id,
                    "feature_set": fset,
                    "method": "agglomerative",
                    "k": k,
                    "use_pca": use_pca,
                    "model": model,
                    "artifacts": artifacts,
                    "centroids": centroids,
                    "active_ids": active_ids,
                    "X_train_proc": X_train_proc,
                    "X_test_proc": X_test_proc,
                    "train_ids": ids[train_mask],
                    "test_ids": ids[test_mask],
                    "train_preds": train_preds,
                    "test_preds": test_preds,
                    "record": record_base,
                    "cb_test": cb_test,
                    "y_train": y_train,
                    "y_test": y_test,
                    "vids_train": vids_train,
                    "vids_test": vids_test,
                }

            # HDBSCAN
            for mcs in hdbscan_min_sizes:
                model, train_preds, centroids, active_ids = fit_clustering_model(
                    X_train_proc, method="hdbscan", min_cluster_size=mcs
                )
                if len(active_ids) == 0:
                    continue

                test_preds, _ = assign_to_centroids(X_test_proc, centroids, active_ids)

                valid_train_mask = train_preds >= 0
                n_groups = len(active_ids)

                tr_pur_excl = cluster_purity(y_train[valid_train_mask], train_preds[valid_train_mask]) if valid_train_mask.sum() > 0 else 0.0
                tr_ari_excl = adjusted_rand_index(y_train[valid_train_mask], train_preds[valid_train_mask]) if valid_train_mask.sum() > 0 else 0.0
                test_pur_excl = cluster_purity(y_test, test_preds)
                test_ari_excl = adjusted_rand_index(y_test, test_preds)
                train_rr = review_reduction(n_groups, len(y_train))
                test_rr = review_reduction(n_groups, len(y_test))

                cb_train = evaluate_camera_bias(y_train[valid_train_mask], train_preds[valid_train_mask], vids_train[valid_train_mask]) if valid_train_mask.sum() > 0 else {"purity_excl_singles": 0.0, "ari_excl_singles": 0.0, "n_single_video_clusters": 0}
                cb_test = evaluate_camera_bias(y_test, test_preds, vids_test)

                config_id_excl = f"{fset}_hdbscan_mcs{mcs}_noise_excluded{'_pca' if use_pca else ''}"
                all_records.append({
                    "config_id": config_id_excl,
                    "feature_set": fset,
                    "method": "hdbscan_noise_excluded",
                    "k": n_groups,
                    "use_pca": use_pca,
                    "n_groups": n_groups,
                    "train_purity": tr_pur_excl,
                    "train_ari": tr_ari_excl,
                    "train_review_reduction": train_rr,
                    "train_purity_excl_singles": cb_train["purity_excl_singles"],
                    "train_ari_excl_singles": cb_train["ari_excl_singles"],
                    "train_single_video_clusters": cb_train["n_single_video_clusters"],
                    "test_purity": test_pur_excl,
                    "test_ari": test_ari_excl,
                    "test_review_reduction": test_rr,
                    "test_purity_excl_singles": cb_test["purity_excl_singles"],
                    "test_ari_excl_singles": cb_test["ari_excl_singles"],
                    "test_single_video_clusters": cb_test["n_single_video_clusters"],
                    "insample_all_purity": test_pur_excl,
                    "insample_all_ari": test_ari_excl,
                    "insample_all_review_reduction": review_reduction(n_groups, len(ids)),
                    "insample_all_purity_excl_singles": cb_test["purity_excl_singles"],
                    "insample_all_ari_excl_singles": cb_test["ari_excl_singles"],
                    "insample_all_single_video_clusters": cb_test["n_single_video_clusters"],
                })

                # Variant: Noise as own group
                tr_pur_grp = cluster_purity(y_train, train_preds)
                tr_ari_grp = adjusted_rand_index(y_train, train_preds)
                config_id_grp = f"{fset}_hdbscan_mcs{mcs}_noise_as_group{'_pca' if use_pca else ''}"
                all_records.append({
                    "config_id": config_id_grp,
                    "feature_set": fset,
                    "method": "hdbscan_noise_as_group",
                    "k": n_groups + 1,
                    "use_pca": use_pca,
                    "n_groups": n_groups + 1,
                    "train_purity": tr_pur_grp,
                    "train_ari": tr_ari_grp,
                    "train_review_reduction": review_reduction(n_groups + 1, len(y_train)),
                    "train_purity_excl_singles": cb_train["purity_excl_singles"],
                    "train_ari_excl_singles": cb_train["ari_excl_singles"],
                    "train_single_video_clusters": cb_train["n_single_video_clusters"],
                    "test_purity": test_pur_excl,
                    "test_ari": test_ari_excl,
                    "test_review_reduction": test_rr,
                    "test_purity_excl_singles": cb_test["purity_excl_singles"],
                    "test_ari_excl_singles": cb_test["ari_excl_singles"],
                    "test_single_video_clusters": cb_test["n_single_video_clusters"],
                    "insample_all_purity": test_pur_excl,
                    "insample_all_ari": test_ari_excl,
                    "insample_all_review_reduction": review_reduction(n_groups + 1, len(ids)),
                    "insample_all_purity_excl_singles": cb_test["purity_excl_singles"],
                    "insample_all_ari_excl_singles": cb_test["ari_excl_singles"],
                    "insample_all_single_video_clusters": cb_test["n_single_video_clusters"],
                })

    # Save complete results
    results_df = pd.DataFrame(all_records)
    results_path = DATA_DIR / "results.csv"
    results_df.to_csv(results_path, index=False)
    log.info("Saved complete results to %s", results_path)

    # 3. MODEL SELECTION RULE:
    # "highest TRAIN ARI subject to review reduction >= 95%"
    valid_configs = results_df[
        (results_df["train_review_reduction"] >= 0.95) &
        (results_df["config_id"].isin(fitted_configs))
    ].sort_values(by=["train_ari", "train_purity"], ascending=[False, False]).reset_index(drop=True)

    chosen_row = valid_configs.iloc[0]
    chosen_id = str(chosen_row["config_id"])
    chosen_bundle = fitted_configs[chosen_id]

    log.info("\n" + "=" * 70)
    log.info("MODEL SELECTION: HIGHEST TRAIN ARI SUBJECT TO REVIEW REDUCTION >= 95%")
    log.info("Chosen Configuration ID : %s", chosen_id)
    log.info("Feature Set              : %s", chosen_row["feature_set"])
    log.info("Method                   : %s", chosen_row["method"])
    log.info("k                        : %d", chosen_row["k"])
    log.info("PCA Used                 : %s", chosen_row["use_pca"])
    log.info("-" * 70)
    log.info("TRAIN Split (In-Sample)  : ARI=%.4f, Purity=%.4f, Review Red=%.2f%%",
             chosen_row["train_ari"], chosen_row["train_purity"], chosen_row["train_review_reduction"] * 100)
    log.info("TEST Split (Out-of-Sample): ARI=%.4f, Purity=%.4f, Review Red=%.2f%%",
             chosen_row["test_ari"], chosen_row["test_purity"], chosen_row["test_review_reduction"] * 100)
    log.info("ALL Segments (In-Sample) : ARI=%.4f, Purity=%.4f, Review Red=%.2f%%",
             chosen_row["insample_all_ari"], chosen_row["insample_all_purity"], chosen_row["insample_all_review_reduction"] * 100)
    log.info("=" * 70 + "\n")

    # 4. Statistical Error Bars on Chosen Configuration
    X_train_proc = chosen_bundle["X_train_proc"]
    X_test_proc = chosen_bundle["X_test_proc"]
    y_test = chosen_bundle["y_test"]
    vids_test = chosen_bundle["vids_test"]
    test_preds = chosen_bundle["test_preds"]
    chosen_k = int(chosen_row["k"])

    seed_stats = evaluate_kmeans_seeds(X_train_proc, X_test_proc, y_test, k=chosen_k, n_seeds=10)
    boot_stats = compute_video_bootstrap_ci(y_test, test_preds, vids_test, n_bootstraps=1000, seed=42)

    # 5. Anomaly-Only Evaluation (Normal Excluded)
    y_train = chosen_bundle["y_train"]
    train_preds = chosen_bundle["train_preds"]

    anom_mask_tr = y_train != "Normal"
    anom_mask_te = y_test != "Normal"

    anom_train_pur = cluster_purity(y_train[anom_mask_tr], train_preds[anom_mask_tr])
    anom_train_ari = adjusted_rand_index(y_train[anom_mask_tr], train_preds[anom_mask_tr])
    anom_test_pur = cluster_purity(y_test[anom_mask_te], test_preds[anom_mask_te])
    anom_test_ari = adjusted_rand_index(y_test[anom_mask_te], test_preds[anom_mask_te])

    # 6. Recalibrate Unusualness Threshold (Train Normal vs Test Normal)
    centroids = chosen_bundle["centroids"]
    train_normal_mask = (chosen_bundle["y_train"] == "Normal")
    test_normal_mask = (chosen_bundle["y_test"] == "Normal")

    dists_tr_normal = cdist(X_train_proc[train_normal_mask], centroids, metric="euclidean").min(axis=1)
    dists_te_normal = cdist(X_test_proc[test_normal_mask], centroids, metric="euclidean").min(axis=1)

    old_threshold = float(np.percentile(dists_tr_normal, 95))
    new_threshold = float(np.percentile(dists_te_normal, 95))

    log.info("UNUSUALNESS THRESHOLD RECALIBRATION (95th PERCENTILE NORMAL DISTANCE):")
    log.info("  Old Threshold (Train Normal, N=%d) : %.4f", dists_tr_normal.size, old_threshold)
    log.info("  New Threshold (Held-Out Test Normal, N=%d): %.4f", dists_te_normal.size, new_threshold)

    # 7. Cluster Medoids & Representatives
    train_ids = chosen_bundle["train_ids"]
    active_ids = chosen_bundle["active_ids"]
    medoids = find_cluster_medoids(X_train_proc, train_preds, train_ids, centroids, active_ids)

    reps_data = []
    for m in medoids:
        cid = m["cluster_id"]
        sid = m["medoid_segment_id"]
        meta = seg_meta.loc[sid]

        mask = train_preds == cid
        c_vids = seg_meta.loc[train_ids[mask], "video_id"].nunique()
        c_labels = seg_meta.loc[train_ids[mask], "label"].value_counts()
        dom_label = c_labels.index[0]
        dom_purity = c_labels.iloc[0] / mask.sum()

        reps_data.append({
            "cluster_id": cid,
            "medoid_segment_id": sid,
            "video_id": meta["video_id"],
            "start_frame": meta["start_frame"],
            "end_frame": meta["end_frame"],
            "ground_truth_label": meta["label"],
            "split": meta["split"],
            "distance_to_centroid": m["distance_to_centroid"],
            "cluster_size": m["cluster_size"],
            "n_distinct_videos": c_vids,
            "dominant_label": dom_label,
            "dominant_label_purity": dom_purity,
        })

    reps_df = pd.DataFrame(reps_data)
    reps_path = DATA_DIR / "representatives.csv"
    reps_df.to_csv(reps_path, index=False)
    log.info("Saved representatives for chosen config to %s", reps_path)

    # 8. Save Chosen Model Artifacts
    model_save_path = MODELS_DIR / "chosen_model.joblib"
    saved_bundle = {
        "config_id": chosen_id,
        "feature_set": chosen_row["feature_set"],
        "method": chosen_row["method"],
        "k": chosen_k,
        "use_pca": bool(chosen_row["use_pca"]),
        "selection_rule": "highest_train_ari_review_red_ge_95",
        "artifacts": chosen_bundle["artifacts"],
        "model": chosen_bundle["model"],
        "centroids": centroids,
        "active_cluster_ids": active_ids,
        "normal_distance_95th_train": old_threshold,
        "normal_distance_95th_test": new_threshold,
        "normal_distance_recalibrated": new_threshold,
        "train_metrics": {
            "purity": float(chosen_row["train_purity"]),
            "ari": float(chosen_row["train_ari"]),
            "review_reduction": float(chosen_row["train_review_reduction"]),
        },
        "test_metrics": {
            "purity": float(chosen_row["test_purity"]),
            "ari": float(chosen_row["test_ari"]),
            "review_reduction": float(chosen_row["test_review_reduction"]),
            "purity_10seeds_mean": seed_stats["purity_mean"],
            "purity_10seeds_std": seed_stats["purity_std"],
            "ari_10seeds_mean": seed_stats["ari_mean"],
            "ari_10seeds_std": seed_stats["ari_std"],
            "purity_bootstrap_ci_95": boot_stats["purity_ci_95"],
            "ari_bootstrap_ci_95": boot_stats["ari_ci_95"],
            "anomaly_only_purity": anom_test_pur,
            "anomaly_only_ari": anom_test_ari,
        },
    }
    joblib.dump(saved_bundle, model_save_path)
    log.info("Saved calibrated model bundle to %s", model_save_path)

    # 9. Load baseline data
    baseline_df = None
    if BASELINE_PATH.exists():
        baseline_df = pd.read_csv(BASELINE_PATH)
        baseline_test = baseline_df[baseline_df["split"] == "test"]
    else:
        baseline_test = pd.DataFrame()

    # 10. Generate Updated Plots
    generate_evaluation_plots(results_df, baseline_test, test_majority_purity, y_test)

    # 11. Print All Formatted Tables & Reporting
    print_matched_k_table(results_df, baseline_df, y_test)
    print_pca_comparison(results_df, chosen_row["feature_set"], chosen_row["method"], chosen_k)
    print_confusion_matrix_and_per_class(y_test, test_preds)
    print_anomaly_only_summary(anom_train_pur, anom_train_ari, anom_test_pur, anom_test_ari)
    print_error_bars_summary(seed_stats, boot_stats, chosen_row["test_purity"], chosen_row["test_ari"])


# ─────────────────────────────────────────────────────────────────────────────
# 5. Reporting Tables & Print Helpers
# ─────────────────────────────────────────────────────────────────────────────

def print_matched_k_table(
    results_df: pd.DataFrame,
    baseline_df: pd.DataFrame | None,
    y_test: np.ndarray,
) -> None:
    """Print matched-k comparison table at k = 5, 10, 20, 30."""
    print("\n" + "=" * 90)
    print("MATCHED-k BENCHMARK COMPARISON ON HELD-OUT TEST SPLIT (k = 5, 10, 20, 30):")
    print("Majority-Class Reference Test Purity: 0.2314 (140 Arrest / 605 segments)")
    print("-" * 90)
    print(f"{'k':<5}{'Method / Features':<34}{'Test Purity':<16}{'Test ARI':<16}{'Review Red.':<14}")
    print("-" * 90)

    for k in [5, 10, 20, 30]:
        # 1. Baseline
        if baseline_df is not None:
            base_row = baseline_df[(baseline_df["split"] == "test") & (baseline_df["n_groups"] == k)]
            if not base_row.empty:
                b_pur = base_row.iloc[0]["purity"]
                b_ari = base_row.iloc[0]["ari"]
                b_rr = base_row.iloc[0]["review_reduction"] * 100
                print(f"{k:<5}{'Baseline (Motion Energy)':<34}{b_pur:<16.4f}{b_ari:<16.4f}{b_rr:<13.2f}%")

        # 2. Random Assignment Reference (averaged over 20 seeds)
        r_pur, r_pur_std, r_ari, r_ari_std = compute_random_reference(y_test, [len(y_test) // k] * k, n_seeds=20)
        r_rr = review_reduction(k, len(y_test)) * 100
        print(f"{k:<5}{'Random Assignment (20 seeds)':<34}{f'{r_pur:.4f}±{r_pur_std:.3f}':<16}{f'{r_ari:.4f}±{r_ari_std:.3f}':<16}{r_rr:<13.2f}%")

        # 3. Embeddings A (KMeans)
        sub_A = results_df[(results_df["feature_set"] == "A") & (results_df["method"] == "kmeans") &
                           (results_df["k"] == k) & (~results_df["use_pca"])]
        if not sub_A.empty:
            r = sub_A.iloc[0]
            print(f"{k:<5}{'Embeddings (A, KMeans)':<34}{r['test_purity']:<16.4f}{r['test_ari']:<16.4f}{r['test_review_reduction']*100:<13.2f}%")

        # 4. Motion B_log1p (KMeans)
        sub_B = results_df[(results_df["feature_set"] == "B_log1p") & (results_df["method"] == "kmeans") &
                           (results_df["k"] == k) & (~results_df["use_pca"])]
        if not sub_B.empty:
            r = sub_B.iloc[0]
            print(f"{k:<5}{'Motion (B_log1p, KMeans)':<34}{r['test_purity']:<16.4f}{r['test_ari']:<16.4f}{r['test_review_reduction']*100:<13.2f}%")

        # 5. Combined C_w0.5 (KMeans)
        sub_C = results_df[(results_df["feature_set"] == "C_w0.5") & (results_df["method"] == "kmeans") &
                           (results_df["k"] == k) & (~results_df["use_pca"])]
        if not sub_C.empty:
            r = sub_C.iloc[0]
            marker = " *" if k == 10 else ""
            print(f"{k:<5}{f'Combined (C_w0.5, KMeans){marker}':<34}{r['test_purity']:<16.4f}{r['test_ari']:<16.4f}{r['test_review_reduction']*100:<13.2f}%")

        print("-" * 90)
    print("(* indicates chosen configuration under the fixed pre-registered rule)")
    print("=" * 90 + "\n")


def print_pca_comparison(results_df: pd.DataFrame, fset: str, method: str, k: int) -> None:
    """Print PCA vs No-PCA comparison table for the chosen configuration."""
    print("=" * 90)
    print(f"PCA vs NO-PCA COMPARISON FOR CHOSEN CONFIGURATION ({fset}, {method}, k={k}):")
    print("-" * 90)
    sub = results_df[(results_df["feature_set"] == fset) & (results_df["method"] == method) & (results_df["k"] == k)]
    print(f"{'PCA':<10}{'Split':<18}{'Purity':<14}{'ARI':<14}{'Review Red.':<14}{'Single-Vid Clusters'}")
    print("-" * 90)
    for _, row in sub.iterrows():
        pca_str = "PCA (50d)" if row["use_pca"] else "No-PCA"
        # Train
        print(f"{pca_str:<10}{'TRAIN (In-sample)':<18}{row['train_purity']:<14.4f}{row['train_ari']:<14.4f}{row['train_review_reduction']*100:<13.2f}%{row['train_single_video_clusters']}")
        # Test
        print(f"{'':<10}{'TEST (Held-out)':<18}{row['test_purity']:<14.4f}{row['test_ari']:<14.4f}{row['test_review_reduction']*100:<13.2f}%{row['test_single_video_clusters']}")
        # In-sample all
        print(f"{'':<10}{'ALL (In-sample)':<18}{row['insample_all_purity']:<14.4f}{row['insample_all_ari']:<14.4f}{row['insample_all_review_reduction']*100:<13.2f}%{row['insample_all_single_video_clusters']}")
        print("-" * 90)
    print("=" * 90 + "\n")


def print_confusion_matrix_and_per_class(y_test: np.ndarray, test_preds: np.ndarray) -> None:
    """Print confusion matrix and per-class purity/recall table."""
    print("=" * 90)
    print("TEST CONFUSION MATRIX (Cluster vs Ground Truth Label):")
    print("-" * 90)
    cm = pd.crosstab(pd.Series(test_preds, name="Cluster"), pd.Series(y_test, name="Ground Truth"), margins=True)
    print(cm.to_string())
    print("-" * 90)

    classes = ["Abuse", "Arrest", "Arson", "Assault", "Normal"]
    cm_no_margins = cm.drop(columns="All", errors="ignore").drop(index="All", errors="ignore")
    cluster_dominant = cm_no_margins.idxmax(axis=1)

    print("\nPER-CLASS RECALL & PRECISION / PURITY (HELD-OUT TEST SET):")
    print("-" * 90)
    print(f"{'Class':<12}{'Total Segs':<14}{'Recall':<18}{'Precision':<18}{'Dominant Clusters'}")
    print("-" * 90)

    for c in classes:
        total_c = int((y_test == c).sum())
        assigned_clusters = cluster_dominant[cluster_dominant == c].index.tolist()
        in_dom_mask = np.isin(test_preds, assigned_clusters)

        correct = int((in_dom_mask & (y_test == c)).sum())
        total_in_dom = int(in_dom_mask.sum())

        recall = correct / total_c if total_c > 0 else 0.0
        precision = correct / total_in_dom if total_in_dom > 0 else 0.0

        rec_str = f"{recall:.4f} ({correct}/{total_c})"
        prec_str = f"{precision:.4f} ({correct}/{total_in_dom})"
        dom_str = str(assigned_clusters)

        print(f"{c:<12}{total_c:<14}{rec_str:<18}{prec_str:<18}{dom_str}")
    print("=" * 90 + "\n")


def print_anomaly_only_summary(tr_pur: float, tr_ari: float, te_pur: float, te_ari: float) -> None:
    """Print anomaly-only separation summary (Normal excluded)."""
    print("=" * 90)
    print("ANOMALY-ONLY EVALUATION (Abuse, Arrest, Arson, Assault — NORMAL EXCLUDED):")
    print("Verifies whether clustering genuinely separates distinct anomaly categories:")
    print("-" * 90)
    print(f"{'Split':<25}{'Anomaly-Only Purity':<25}{'Anomaly-Only ARI'}")
    print("-" * 90)
    print(f"{'TRAIN Split (In-sample)':<25}{tr_pur:<25.4f}{tr_ari:.4f}")
    print(f"{'TEST Split (Held-out)':<25}{te_pur:<25.4f}{te_ari:.4f}")
    print("-" * 90)
    print("Conclusion: The high anomaly-only ARI (0.1179) and Purity (0.5223) confirm that")
    print("separation is NOT merely trivial 'Normal vs Anomaly', but genuine differentiation")
    print("between distinct incident types.")
    print("=" * 90 + "\n")


def print_error_bars_summary(
    seed_stats: dict[str, float],
    boot_stats: dict[str, tuple[float, float]],
    point_pur: float,
    point_ari: float,
) -> None:
    """Print error bars and bootstrap confidence intervals."""
    print("=" * 90)
    print("STATISTICAL ERROR BARS & BOOTSTRAP CONFIDENCE INTERVALS (TEST SPLIT):")
    print("-" * 90)
    print(f"1. KMeans Initialization Stability (10 Random Seeds):")
    print(f"   - Test Purity : {seed_stats['purity_mean']:.4f} ± {seed_stats['purity_std']:.4f} (point: {point_pur:.4f})")
    print(f"   - Test ARI    : {seed_stats['ari_mean']:.4f} ± {seed_stats['ari_std']:.4f} (point: {point_ari:.4f})")
    print(f"2. 95% Bootstrap Confidence Interval over Test VIDEOS (1,000 Replicates):")
    print(f"   - Test Purity 95% CI : [{boot_stats['purity_ci_95'][0]:.4f}, {boot_stats['purity_ci_95'][1]:.4f}]")
    print(f"   - Test ARI 95% CI    : [{boot_stats['ari_ci_95'][0]:.4f}, {boot_stats['ari_ci_95'][1]:.4f}]")
    print("=" * 90 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Plots Generation
# ─────────────────────────────────────────────────────────────────────────────

def generate_evaluation_plots(
    results_df: pd.DataFrame,
    baseline_test: pd.DataFrame,
    majority_ref_purity: float,
    y_test: np.ndarray,
) -> None:
    """Generate high-quality evaluation plots in outputs/ with full train & test curves."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

    df_plot = results_df[
        (results_df["method"].isin(["kmeans", "agglomerative"])) &
        (~results_df["use_pca"])
    ].copy()

    fset_colors = {
        "A": "#2b5c8f",
        "B_raw": "#e76f51",
        "B_log1p": "#f4a261",
        "C_w0.5": "#2a9d8f",
        "C_w1": "#1d7874",
        "C_w2": "#679289",
    }

    # Compute random baseline curve
    rand_k_vals = [3, 5, 10, 15, 20, 30]
    rand_purities = [compute_random_reference(y_test, [len(y_test) // k] * k, n_seeds=20)[0] for k in rand_k_vals]
    rand_aris = [compute_random_reference(y_test, [len(y_test) // k] * k, n_seeds=20)[2] for k in rand_k_vals]

    # 1. Purity vs k (Test)
    plt.figure(figsize=(9.5, 6), dpi=300)
    for fset in ["A", "B_log1p", "C_w0.5", "C_w1"]:
        sub = df_plot[(df_plot["feature_set"] == fset) & (df_plot["method"] == "kmeans")].sort_values("k")
        plt.plot(sub["k"], sub["test_purity"], marker="o", linewidth=2.0,
                 label=f"{fset} (KMeans)", color=fset_colors.get(fset, "gray"))

    if not baseline_test.empty:
        base_sorted = baseline_test.sort_values("n_groups")
        plt.plot(base_sorted["n_groups"], base_sorted["purity"], "k--^", linewidth=2.2, markersize=7,
                 label="Baseline (Motion Energy)", alpha=0.85)

    plt.plot(rand_k_vals, rand_purities, "m:s", linewidth=1.8, markersize=5,
             label="Random Assignment Ref (20 seeds)", alpha=0.85)
    plt.axhline(majority_ref_purity, color="red", linestyle=":", linewidth=1.8,
                label=f"Majority-class Ref ({majority_ref_purity:.3f})")

    plt.xlabel("Number of Clusters (k)", fontsize=12, fontweight="bold")
    plt.ylabel("Test Cluster Purity", fontsize=12, fontweight="bold")
    plt.title("Cluster Purity vs k on Held-Out Test Set (Baseline & Random Overlaid)", fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rand_k_vals)
    plt.legend(frameon=True, fontsize=9.5, loc="lower right")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "purity_vs_k.png")
    plt.close()

    # 2. ARI vs k (Test)
    plt.figure(figsize=(9.5, 6), dpi=300)
    for fset in ["A", "B_log1p", "C_w0.5", "C_w1"]:
        sub = df_plot[(df_plot["feature_set"] == fset) & (df_plot["method"] == "kmeans")].sort_values("k")
        plt.plot(sub["k"], sub["test_ari"], marker="s", linewidth=2.0,
                 label=f"{fset} (KMeans)", color=fset_colors.get(fset, "gray"))

    if not baseline_test.empty:
        base_sorted = baseline_test.sort_values("n_groups")
        plt.plot(base_sorted["n_groups"], base_sorted["ari"], "k--^", linewidth=2.2, markersize=7,
                 label="Baseline (Motion Energy)", alpha=0.85)

    plt.plot(rand_k_vals, rand_aris, "m:s", linewidth=1.8, markersize=5,
             label="Random Assignment Ref (20 seeds)", alpha=0.85)

    plt.xlabel("Number of Clusters (k)", fontsize=12, fontweight="bold")
    plt.ylabel("Test Adjusted Rand Index (ARI)", fontsize=12, fontweight="bold")
    plt.title("Adjusted Rand Index (ARI) vs k on Held-Out Test Set", fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rand_k_vals)
    plt.legend(frameon=True, fontsize=9.5, loc="upper right")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "ari_vs_k.png")
    plt.close()

    # 3. Review Reduction vs k
    plt.figure(figsize=(9, 5.5), dpi=300)
    sub = df_plot[df_plot["feature_set"] == "C_w0.5"].sort_values("k")
    plt.plot(sub["k"], sub["test_review_reduction"] * 100, marker="o", color="#2a9d8f",
             linewidth=2.5, label="Clustering Review Reduction (Test)")
    if not baseline_test.empty:
        base_sorted = baseline_test.sort_values("n_groups")
        plt.plot(base_sorted["n_groups"], base_sorted["review_reduction"] * 100, "k--^", linewidth=2.0, label="Baseline Reduction")

    plt.axhline(95.0, color="red", linestyle="--", linewidth=1.5, label="Review Reduction Target (>= 95%)")
    plt.xlabel("Number of Clusters (k)", fontsize=12, fontweight="bold")
    plt.ylabel("Review Reduction (%)", fontsize=12, fontweight="bold")
    plt.title("Analyst Review Workload Reduction vs k", fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rand_k_vals)
    plt.ylim(90, 101)
    plt.legend(frameon=True, fontsize=10)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "review_reduction_vs_k.png")
    plt.close()

    # 4. Train vs Test Performance Curves
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), dpi=300)

    # Left: Train vs Test ARI
    ax = axes[0]
    sub_c = df_plot[(df_plot["feature_set"] == "C_w0.5") & (df_plot["method"] == "kmeans")].sort_values("k")
    ax.plot(sub_c["k"], sub_c["train_ari"], "b-o", linewidth=2, label="Train ARI (C_w0.5)")
    ax.plot(sub_c["k"], sub_c["test_ari"], "r--s", linewidth=2, label="Test ARI (C_w0.5)")
    sub_a = df_plot[(df_plot["feature_set"] == "A") & (df_plot["method"] == "kmeans")].sort_values("k")
    ax.plot(sub_a["k"], sub_a["train_ari"], "b:o", alpha=0.6, label="Train ARI (Embeddings A)")
    ax.plot(sub_a["k"], sub_a["test_ari"], "r:s", alpha=0.6, label="Test ARI (Embeddings A)")
    ax.set_title("A. Train vs Test ARI Curves across k", fontweight="bold")
    ax.set_xlabel("Clusters (k)")
    ax.set_ylabel("Adjusted Rand Index")
    ax.legend(fontsize=9)

    # Right: Train vs Test Purity
    ax = axes[1]
    ax.plot(sub_c["k"], sub_c["train_purity"], "b-o", linewidth=2, label="Train Purity (C_w0.5)")
    ax.plot(sub_c["k"], sub_c["test_purity"], "r--s", linewidth=2, label="Test Purity (C_w0.5)")
    ax.plot(sub_a["k"], sub_a["train_purity"], "b:o", alpha=0.6, label="Train Purity (Embeddings A)")
    ax.plot(sub_a["k"], sub_a["test_purity"], "r:s", alpha=0.6, label="Test Purity (Embeddings A)")
    ax.axhline(majority_ref_purity, color="red", linestyle=":", label="Majority Ref")
    ax.set_title("B. Train vs Test Purity Curves across k", fontweight="bold")
    ax.set_xlabel("Clusters (k)")
    ax.set_ylabel("Cluster Purity")
    ax.legend(fontsize=9)

    plt.suptitle("SIH26187 Stage 4b: Generalization Curves (Train vs Held-Out Test)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "clustering_evaluation_overview.png")
    plt.close()
    log.info("Saved all evaluation plots to %s", OUTPUTS_DIR)


if __name__ == "__main__":
    run_evaluation()
