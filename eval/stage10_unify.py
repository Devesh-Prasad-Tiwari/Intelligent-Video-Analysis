import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json
import logging
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, confusion_matrix
import umap

from clustering.cluster import load_feature_matrix, preprocess_features
from eval.metrics import cluster_purity, review_reduction

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("stage10")

DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"


def main():
    log.info("Starting Stage 10 unification on models/v1e...")

    # 1. Load segments and manifest
    manifest_df = pd.read_csv(DATA_DIR / "manifest.csv").set_index("video_id")
    segments_df = pd.read_csv(DATA_DIR / "segments.csv").set_index("segment_id")

    # 2. Load feature set A
    ids_A, X_A = load_feature_matrix("A")
    seg_split = [segments_df.loc[sid, "split"] for sid in ids_A]
    train_mask = np.array([s == "train" for s in seg_split])
    test_mask = ~train_mask

    test_sids = ids_A[test_mask]
    test_vids = np.array([segments_df.loc[sid, "video_id"] for sid in test_sids])
    test_labels = np.array([segments_df.loc[sid, "label"] for sid in test_sids])

    # 3. Load v1e model bundle
    v1e_bundle = joblib.load(MODELS_DIR / "v1e" / "model_bundle.joblib")
    scaler = v1e_bundle["artifacts"]["scaler"]
    model_k10 = v1e_bundle["model"]
    centroids = v1e_bundle["centroids"]

    # Preprocess test features using v1e scaler
    X_train_scaled = scaler.transform(X_A[train_mask])
    X_test_scaled = scaler.transform(X_A[test_mask])

    # Predictions
    test_preds = model_k10.predict(X_test_scaled)
    # Distances to centroids
    dists_to_centroids = cdist(X_test_scaled, centroids, metric="euclidean")
    min_dists = dists_to_centroids[np.arange(len(test_preds)), test_preds]

    # Calculate Purity and ARI at k=10
    pur_k10 = cluster_purity(test_labels, test_preds)
    ari_k10 = adjusted_rand_score(test_labels, test_preds)
    rr_k10 = review_reduction(10, len(test_preds))

    log.info("v1e at k=10: Test Purity=%.4f, Test ARI=%.4f, RR=%.2f%%", pur_k10, ari_k10, rr_k10 * 100)

    # 4. Bootstrap 95% CIs over test videos (B=2000)
    unique_vids = np.unique(test_vids)
    rng = np.random.RandomState(42)
    B = 2000
    b_purs = []
    b_aris = []

    for _ in range(B):
        samp_vids = rng.choice(unique_vids, size=len(unique_vids), replace=True)
        # Select all segments belonging to sampled videos
        samp_indices = []
        for v in samp_vids:
            samp_indices.extend(np.where(test_vids == v)[0])
        
        b_labels = test_labels[samp_indices]
        b_preds = test_preds[samp_indices]
        b_purs.append(cluster_purity(b_labels, b_preds))
        b_aris.append(adjusted_rand_score(b_labels, b_preds))

    ci_pur = (float(np.percentile(b_purs, 2.5)), float(np.percentile(b_purs, 97.5)))
    ci_ari = (float(np.percentile(b_aris, 2.5)), float(np.percentile(b_aris, 97.5)))
    log.info("v1e Purity 95%% CI: [%.4f, %.4f]", ci_pur[0], ci_pur[1])
    log.info("v1e ARI 95%% CI: [%.4f, %.4f]", ci_ari[0], ci_ari[1])

    # 5. 10-seed mean +/- std for KMeans initialization stability
    seed_purs = []
    seed_aris = []
    for s in range(10):
        km = KMeans(n_clusters=10, n_init=10, random_state=s)
        km.fit(X_train_scaled)
        p = km.predict(X_test_scaled)
        seed_purs.append(cluster_purity(test_labels, p))
        seed_aris.append(adjusted_rand_score(test_labels, p))

    pur_seed_mean, pur_seed_std = float(np.mean(seed_purs)), float(np.std(seed_purs))
    ari_seed_mean, ari_seed_std = float(np.mean(seed_aris)), float(np.std(seed_aris))
    log.info("10-seed Purity: %.4f +/- %.4f", pur_seed_mean, pur_seed_std)
    log.info("10-seed ARI   : %.4f +/- %.4f", ari_seed_mean, ari_seed_std)

    # 6. Confusion Matrix (Contingency table: true category vs discovered cluster)
    df_conf = pd.crosstab(
        pd.Series(test_labels, name="True Category"),
        pd.Series([f"Group {c:02d}" for c in test_preds], name="Discovered Cluster")
    )
    # Ensure all 10 clusters are present as columns
    for c in range(10):
        c_col = f"Group {c:02d}"
        if c_col not in df_conf.columns:
            df_conf[c_col] = 0
    df_conf = df_conf[[f"Group {c:02d}" for c in range(10)]]

    classes = sorted(list(set(test_labels)))

    # Per-class recall: dominant cluster assignment recall or cluster purity
    # For each class, find which cluster it is dominant in, or evaluate recall
    class_stats = {}
    for c in classes:
        c_mask = (test_labels == c)
        c_total = int(c_mask.sum())
        # Most frequent cluster for this class
        c_preds = test_preds[c_mask]
        vals, counts = np.unique(c_preds, return_counts=True)
        top_cluster = int(vals[np.argmax(counts)])
        top_count = int(np.max(counts))
        recall = top_count / c_total
        class_stats[c] = {
            "total_segments": c_total,
            "top_cluster": top_cluster,
            "top_cluster_count": top_count,
            "recall": recall,
        }

    # 7. Anomaly-Only ARI (excluding Normal)
    anom_mask = (test_labels != "Normal")
    anom_ari = float(adjusted_rand_score(test_labels[anom_mask], test_preds[anom_mask]))
    anom_purity = float(cluster_purity(test_labels[anom_mask], test_preds[anom_mask]))
    log.info("Anomaly-Only (Normal excluded): Purity=%.4f, ARI=%.4f", anom_purity, anom_ari)

    # 8. Matched-k Benchmark Table (k = 5, 10, 20, 30)
    matched_k_rows = []
    # Baseline Motion Energy
    # Let's compute or load matched k for Baseline, Random, Embeddings (A), and Combined (C_w0.5)
    results_df = pd.read_csv(DATA_DIR / "results.csv")
    for k_val in [5, 10, 20, 30]:
        # Baseline
        base_row = results_df[(results_df["feature_set"] == "motion_energy") & (results_df["k"] == k_val)]
        if not base_row.empty:
            b_r = base_row.iloc[0]
            matched_k_rows.append({
                "k": k_val,
                "Method": "Baseline (Motion Energy)",
                "Test Purity": f"{b_r['test_purity']:.4f}",
                "Test ARI": f"{b_r['test_ari']:.4f}",
                "Review Reduction": f"{b_r['test_review_reduction']*100:.2f}%",
                "Role": "Baseline",
            })
        # Random assignment reference (20 seeds)
        rand_purs, rand_aris = [], []
        for r_seed in range(20):
            r_rng = np.random.RandomState(r_seed)
            r_preds = r_rng.randint(0, k_val, size=len(test_labels))
            rand_purs.append(cluster_purity(test_labels, r_preds))
            rand_aris.append(adjusted_rand_score(test_labels, r_preds))
        matched_k_rows.append({
            "k": k_val,
            "Method": "Random Assignment (20 seeds)",
            "Test Purity": f"{np.mean(rand_purs):.4f} +/- {np.std(rand_purs):.3f}",
            "Test ARI": f"{np.mean(rand_aris):.4f} +/- {np.std(rand_aris):.3f}",
            "Review Reduction": f"{review_reduction(k_val, len(test_preds))*100:.2f}%",
            "Role": "Random Reference",
        })
        # Embeddings A (KMeans) - Headline Model
        a_row = results_df[(results_df["feature_set"] == "A") & (results_df["method"] == "kmeans") & (results_df["k"] == k_val)]
        if not a_row.empty:
            ar = a_row.iloc[0]
            star = "⭐ " if k_val == 10 else ""
            suffix = " [Headline / Deployed]" if k_val == 10 else ""
            matched_k_rows.append({
                "k": k_val,
                "Method": f"{star}Embeddings (A, KMeans){suffix}",
                "Test Purity": f"{ar['test_purity']:.4f}",
                "Test ARI": f"{ar['test_ari']:.4f}",
                "Review Reduction": f"{ar['test_review_reduction']*100:.2f}%",
                "Role": "Headline Model (v1e)",
            })
        # Combined C_w0.5 (KMeans) - Ablation Row
        c_row = results_df[(results_df["feature_set"] == "C_w0.5") & (results_df["method"] == "kmeans") & (results_df["k"] == k_val)]
        if not c_row.empty:
            cr = c_row.iloc[0]
            matched_k_rows.append({
                "k": k_val,
                "Method": "Ablation: Combined + Flow (C_w0.5, KMeans)",
                "Test Purity": f"{cr['test_purity']:.4f}",
                "Test ARI": f"{cr['test_ari']:.4f}",
                "Review Reduction": f"{cr['test_review_reduction']*100:.2f}%",
                "Role": "Ablation Only (v1)",
            })

    df_matched_k = pd.DataFrame(matched_k_rows)

    # 9. Regenerate cluster_profiles.csv and representatives.csv for v1e
    reps_data = []
    profiles_data = []

    for c in range(10):
        c_mask = (test_preds == c)
        c_size = int(c_mask.sum())
        pct = (c_size / len(test_preds)) * 100.0

        c_sids = test_sids[c_mask]
        c_X = X_test_scaled[c_mask]
        c_labels = test_labels[c_mask]
        c_vids = test_vids[c_mask]

        # Dominant label
        lbl_series = pd.Series(c_labels).value_counts()
        dom_label = lbl_series.index[0]
        dom_purity = lbl_series.iloc[0] / c_size

        # Medoid (closest to centroid c)
        dists_to_c = cdist(c_X, centroids[c:c+1], metric="euclidean").squeeze()
        medoid_idx = int(np.argmin(dists_to_c))
        medoid_sid = str(c_sids[medoid_idx])
        medoid_dist = float(dists_to_c[medoid_idx])
        mean_dist = float(np.mean(dists_to_c))

        meta = segments_df.loc[medoid_sid]
        vid_id = meta["video_id"]
        start_frame = int(meta["start_frame"])
        end_frame = int(meta["end_frame"])

        n_distinct_videos = int(len(np.unique(c_vids)))
        is_broad = bool(pct > 25.0)

        reps_data.append({
            "cluster_id": c,
            "medoid_segment_id": medoid_sid,
            "video_id": vid_id,
            "start_frame": start_frame,
            "end_frame": end_frame,
            "ground_truth_label": meta["label"],
            "split": meta["split"],
            "distance_to_centroid": round(medoid_dist, 4),
            "cluster_size": c_size,
            "n_distinct_videos": n_distinct_videos,
            "dominant_label": dom_label,
            "dominant_label_purity": round(dom_purity, 4),
        })

        profiles_data.append({
            "cluster_id": c,
            "size": c_size,
            "pct_of_dataset": round(pct, 2),
            "dominant_label": dom_label,
            "purity": round(dom_purity, 4),
            "n_source_videos": n_distinct_videos,
            "is_broad_group": is_broad,
            "representative_segment_id": medoid_sid,
            "rep_video_id": vid_id,
            "rep_start_frame": start_frame,
            "rep_end_frame": end_frame,
            "mean_distance": round(mean_dist, 4),
        })

    df_reps = pd.DataFrame(reps_data)
    df_profiles = pd.DataFrame(profiles_data)

    # Save to data/ and models/v1e/
    df_reps.to_csv(DATA_DIR / "representatives.csv", index=False)
    df_reps.to_csv(MODELS_DIR / "v1e" / "representatives.csv", index=False)
    df_profiles.to_csv(DATA_DIR / "cluster_profiles.csv", index=False)
    df_profiles.to_csv(MODELS_DIR / "v1e" / "cluster_profiles.csv", index=False)
    log.info("Saved representatives.csv and cluster_profiles.csv to data/ and models/v1e/")

    # 10. Regenerate umap_2d.csv for v1e
    log.info("Computing UMAP 2D projection for 605 test segments...")
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1, metric="euclidean")
    embedding_2d = reducer.fit_transform(X_test_scaled)

    medoid_sids_set = set(df_reps["medoid_segment_id"].values)
    umap_records = []
    for i, sid in enumerate(test_sids):
        umap_records.append({
            "segment_id": sid,
            "video_id": test_vids[i],
            "cluster_id": int(test_preds[i]),
            "is_representative": bool(sid in medoid_sids_set),
            "x": float(embedding_2d[i, 0]),
            "y": float(embedding_2d[i, 1]),
            "distance_to_centroid": round(float(min_dists[i]), 4),
            "is_unusual": False,
            "ground_truth_label": test_labels[i],
        })

    df_umap = pd.DataFrame(umap_records)
    df_umap.to_csv(DATA_DIR / "umap_2d.csv", index=False)
    df_umap.to_csv(MODELS_DIR / "v1e" / "umap_2d.csv", index=False)
    log.info("Saved umap_2d.csv to data/ and models/v1e/ (rows=%d, clusters=%d, representatives=%d)",
             len(df_umap), df_umap["cluster_id"].nunique(), df_umap["is_representative"].sum())

    # 11. Compile complete report dictionary
    report = {
        "model": "models/v1e (Embeddings-only A, KMeans k=10)",
        "headline_metrics": {
            "test_purity": round(pur_k10, 4),
            "test_purity_ci_95": [round(ci_pur[0], 4), round(ci_pur[1], 4)],
            "test_ari": round(ari_k10, 4),
            "test_ari_ci_95": [round(ci_ari[0], 4), round(ci_ari[1], 4)],
            "review_reduction_pct": round(rr_k10 * 100, 2),
            "seeds_10_purity_mean": round(pur_seed_mean, 4),
            "seeds_10_purity_std": round(pur_seed_std, 4),
            "seeds_10_ari_mean": round(ari_seed_mean, 4),
            "seeds_10_ari_std": round(ari_seed_std, 4),
            "anomaly_only_purity": round(anom_purity, 4),
            "anomaly_only_ari": round(anom_ari, 4),
        },
        "confusion_matrix": df_conf.to_dict(),
        "per_class_stats": class_stats,
        "matched_k_table": matched_k_rows,
    }

    out_json = DATA_DIR / "stage10_v1e_headline_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    log.info("Saved headline metrics report to %s", out_json)

    print("\n==================== STAGE 10 HEADLINE METRICS (v1e, k=10) ====================")
    print(f"Test Cluster Purity : {pur_k10:.4f} (95% CI: [{ci_pur[0]:.4f}, {ci_pur[1]:.4f}])")
    print(f"Test ARI            : {ari_k10:.4f} (95% CI: [{ci_ari[0]:.4f}, {ci_ari[1]:.4f}])")
    print(f"10-Seed Stability   : Purity = {pur_seed_mean:.4f} +/- {pur_seed_std:.4f} | ARI = {ari_seed_mean:.4f} +/- {ari_seed_std:.4f}")
    print(f"Anomaly-Only ARI    : {anom_ari:.4f} (Purity = {anom_purity:.4f})")
    print(f"Review Reduction    : {rr_k10*100:.2f}%")
    print("\n--- Confusion Matrix (True Label vs Discovered Cluster) ---")
    print(df_conf)
    print("\n--- Per-Class Top Cluster & Recall ---")
    for c, stat in class_stats.items():
        print(f"  {c:8s}: {stat['top_cluster_count']}/{stat['total_segments']} segments in Group {stat['top_cluster']:02d} ({stat['recall']*100:.1f}%)")


if __name__ == "__main__":
    main()
