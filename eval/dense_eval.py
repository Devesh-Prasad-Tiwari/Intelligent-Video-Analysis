"""
eval/dense_eval.py
==================
STAGE 4e - Dense Window Feature Extraction & Within-Video Unusualness Evaluation

- Extracts dense windows (8 s window, 4 s stride / 50% overlap) for the 19 annotated anomaly videos.
- Resumable: saves per-video cache to data/dense_features/{video_id}.npz.
- Logs extraction progress to logs/dense_extraction.log.
- Evaluates label-free candidate scores within each video:
    (a) 1 - cosine similarity to video median CLIP embedding
    (b) mean distance to 3 nearest non-adjacent windows (|i - j| > 1)
    (c) within-video z-score of optical-flow / motion energy
    (d1) rank-average of (a) and (c)
    (d2) rank-average of (b) and (c)
- Computes AUROC per video (for videos with both event & non-event windows).
- Reports fraction of windows inside an event per video.
- Computes mean, median, and 95% bootstrap CI over videos.
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import sys
import time

import cv2
import numpy as np
import open_clip
import pandas as pd
from PIL import Image
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
LOGS_DIR = ROOT / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
DENSE_DIR = DATA_DIR / "dense_features"
DENSE_DIR.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOGS_DIR / "dense_extraction.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("dense_eval")


def parse_annotations(ann_path: pathlib.Path) -> dict[str, dict]:
    annotations = {}
    with open(ann_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 6:
                fn = parts[0]
                label = parts[1]
                s1, e1, s2, e2 = int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
                intervals = []
                if s1 != -1 and e1 != -1:
                    intervals.append((s1, e1))
                if s2 != -1 and e2 != -1:
                    intervals.append((s2, e2))
                annotations[fn] = {"label": label, "intervals": intervals}
    return annotations


def extract_video_dense_features(
    video_path: str,
    intervals: list[tuple[int, int]],
    clip_model,
    clip_preprocess,
    device: torch.device,
) -> dict:
    """
    Extract dense 8s windows (4s stride) with CLIP embeddings and optical flow magnitudes.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    win_len = int(round(8.0 * fps))
    step = int(round(4.0 * fps))
    flow_step = max(1, int(round(fps / 5.0)))  # ~5 fps

    n_win = max(0, (total_frames - win_len) // step + 1)
    if n_win == 0:
        cap.release()
        return {}

    # Pre-calculate target frame indices for CLIP
    # For each window w: 8 evenly spaced frame indices
    window_clip_indices = []
    needed_clip_frames = set()
    for w in range(n_win):
        s_f = w * step
        e_f = s_f + win_len
        idxs = np.linspace(s_f, e_f - 1, 8, dtype=int).tolist()
        window_clip_indices.append(idxs)
        needed_clip_frames.update(idxs)

    # Read video sequentially
    clip_frames_cache = {}
    gray_flow_frames = []  # list of (frame_idx, 160x90 gray)

    curr_frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        # CLIP frame cache
        if curr_frame_idx in needed_clip_frames:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            clip_frames_cache[curr_frame_idx] = clip_preprocess(Image.fromarray(rgb))

        # Flow frame cache (at 5 fps)
        if curr_frame_idx % flow_step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray_sm = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
            gray_flow_frames.append((curr_frame_idx, gray_sm))

        curr_frame_idx += 1
    cap.release()

    # Compute consecutive Farneback flow mean magnitudes across video
    pair_flow_mags = []
    pair_flow_midpoints = []
    for i in range(len(gray_flow_frames) - 1):
        idx_prev, g_prev = gray_flow_frames[i]
        idx_curr, g_curr = gray_flow_frames[i + 1]
        flow = cv2.calcOpticalFlowFarneback(
            g_prev, g_curr, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        dx, dy = flow[..., 0], flow[..., 1]
        mag = np.sqrt(dx * dx + dy * dy)
        pair_flow_mags.append(float(np.mean(mag)))
        pair_flow_midpoints.append(0.5 * (idx_prev + idx_curr))

    pair_flow_mags = np.array(pair_flow_mags, dtype=np.float32)
    pair_flow_midpoints = np.array(pair_flow_midpoints, dtype=np.float32)

    # Build window tensors for CLIP batch encoding
    window_tensors = []
    for w in range(n_win):
        idxs = window_clip_indices[w]
        w_tensors = [clip_frames_cache[idx] for idx in idxs if idx in clip_frames_cache]
        # Fallback if any frame missing
        while len(w_tensors) < 8:
            w_tensors.append(torch.zeros(3, 224, 224))
        window_tensors.append(torch.stack(w_tensors))

    all_tensors = torch.cat(window_tensors, dim=0)  # (n_win * 8, 3, 224, 224)

    # Batch encode CLIP
    batch_size = 64
    all_embs = []
    with torch.no_grad():
        for b_start in range(0, len(all_tensors), batch_size):
            batch = all_tensors[b_start : b_start + batch_size].to(device)
            emb = clip_model.encode_image(batch)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            all_embs.append(emb.cpu().numpy())

    all_embs = np.concatenate(all_embs, axis=0)  # (n_win * 8, 512)
    all_embs = all_embs.reshape(n_win, 8, -1)

    # Average 8 frames and L2 normalize
    window_embeddings = np.mean(all_embs, axis=1)  # (n_win, 512)
    window_embeddings = window_embeddings / (np.linalg.norm(window_embeddings, axis=-1, keepdims=True) + 1e-9)

    # Flow magnitudes and overlap per window
    window_motions = []
    window_overlaps = []
    window_is_event = []
    window_starts = []
    window_ends = []

    for w in range(n_win):
        s_f = w * step
        e_f = s_f + win_len
        window_starts.append(s_f)
        window_ends.append(e_f)

        # Flow pairs falling inside this window
        mask = (pair_flow_midpoints >= s_f) & (pair_flow_midpoints <= e_f)
        if np.any(mask):
            w_motion = float(np.mean(pair_flow_mags[mask]))
        else:
            w_motion = 0.0
        window_motions.append(w_motion)

        # Overlap with event intervals
        max_ov = 0.0
        for i_start, i_end in intervals:
            ov = max(0, min(e_f, i_end) - max(s_f, i_start))
            frac = ov / win_len
            if frac > max_ov:
                max_ov = frac
        window_overlaps.append(max_ov)
        window_is_event.append(1 if max_ov >= 0.5 else 0)

    return {
        "n_win": n_win,
        "embeddings": window_embeddings.astype(np.float32),
        "motions": np.array(window_motions, dtype=np.float32),
        "overlaps": np.array(window_overlaps, dtype=np.float32),
        "is_event": np.array(window_is_event, dtype=np.int32),
        "starts": np.array(window_starts, dtype=np.int32),
        "ends": np.array(window_ends, dtype=np.int32),
        "fps": fps,
    }


def evaluate_dense_video(
    embs: np.ndarray,
    motions: np.ndarray,
    is_event: np.ndarray,
) -> dict:
    """
    Compute candidate scores within a video and return AUROC values if valid.
    """
    n_segs = len(embs)
    y_true = is_event

    # (a) 1 - cosine similarity to median embedding
    v_median = np.median(embs, axis=0)
    v_median = v_median / (np.linalg.norm(v_median) + 1e-9)
    cos_sim = np.sum(embs * v_median, axis=1)
    score_a = 1.0 - cos_sim

    # (b) mean distance to 3 nearest non-adjacent windows (|i - j| > 1)
    dist_matrix = cdist(embs, embs, metric="euclidean")
    score_b = []
    for i in range(n_segs):
        non_adj = [j for j in range(n_segs) if abs(i - j) > 1]
        if len(non_adj) >= 3:
            dists = np.sort(dist_matrix[i, non_adj])[:3]
            score_b.append(float(np.mean(dists)))
        elif len(non_adj) > 0:
            score_b.append(float(np.mean(dist_matrix[i, non_adj])))
        else:
            score_b.append(0.0)
    score_b = np.array(score_b)

    # (c) within-video z-score of motion
    std_m = np.std(motions)
    score_c = (motions - np.mean(motions)) / (std_m + 1e-9) if std_m > 1e-6 else np.zeros_like(motions)

    # (d1) rank-average of (a) and (c)
    rank_a = rankdata(score_a) / n_segs
    rank_b = rankdata(score_b) / n_segs
    rank_c = rankdata(score_c) / n_segs
    score_d1 = 0.5 * (rank_a + rank_c)
    score_d2 = 0.5 * (rank_b + rank_c)

    # AUROC
    n_events = int(np.sum(y_true))
    has_both = 0 < n_events < n_segs

    res = {
        "n_win": n_segs,
        "n_events": n_events,
        "fraction_event": float(n_events / n_segs),
        "has_both": has_both,
    }

    if has_both:
        res["auc_a"] = float(roc_auc_score(y_true, score_a))
        res["auc_b"] = float(roc_auc_score(y_true, score_b))
        res["auc_c"] = float(roc_auc_score(y_true, score_c))
        res["auc_d1"] = float(roc_auc_score(y_true, score_d1))
        res["auc_d2"] = float(roc_auc_score(y_true, score_d2))
    else:
        res["auc_a"] = np.nan
        res["auc_b"] = np.nan
        res["auc_c"] = np.nan
        res["auc_d1"] = np.nan
        res["auc_d2"] = np.nan

    return res


def run_pipeline():
    ann_path = DATA_DIR / "raw" / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt"
    manifest = pd.read_csv(DATA_DIR / "manifest.csv")
    manifest["filename"] = manifest["path"].apply(lambda p: pathlib.Path(p).name)

    annotations = parse_annotations(ann_path)
    anomaly_manifest = manifest[manifest["filename"].isin(annotations) & (manifest["label"] != "Normal")].copy()
    anomaly_manifest = anomaly_manifest.sort_values("video_id").reset_index(drop=True)

    log.info("Starting dense extraction on %d annotated anomaly videos...", len(anomaly_manifest))

    # Initialize CLIP
    device = torch.device("cpu")
    log.info("Loading CLIP ViT-B/32 on %s...", device)
    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", device=device)
    clip_model.eval()

    video_results = []
    total_t0 = time.time()

    for idx, row in anomaly_manifest.iterrows():
        vid = row["video_id"]
        fn = row["filename"]
        label = row["label"]
        cache_file = DENSE_DIR / f"{vid}.npz"

        intervals = annotations[fn]["intervals"]

        if cache_file.exists():
            log.info("[%d/%d] Loading cached %s (%s)...", idx + 1, len(anomaly_manifest), vid, fn)
            cached = np.load(cache_file)
            embs = cached["embeddings"]
            motions = cached["motions"]
            is_event = cached["is_event"]
            n_win = len(embs)
        else:
            log.info("[%d/%d] Extracting dense windows for %s (%s, %d frames)...",
                     idx + 1, len(anomaly_manifest), vid, fn, int(row["total_frames"]))
            t0 = time.time()
            data = extract_video_dense_features(row["path"], intervals, clip_model, clip_preprocess, device)
            el = time.time() - t0
            n_win = data["n_win"]
            log.info("  -> Extracted %d dense windows in %.1fs (%.2fs/win)", n_win, el, el / max(1, n_win))

            # Save cache
            np.savez_compressed(
                cache_file,
                embeddings=data["embeddings"],
                motions=data["motions"],
                overlaps=data["overlaps"],
                is_event=data["is_event"],
                starts=data["starts"],
                ends=data["ends"],
                fps=data["fps"],
            )
            embs = data["embeddings"]
            motions = data["motions"]
            is_event = data["is_event"]

        eval_res = evaluate_dense_video(embs, motions, is_event)
        eval_res["video_id"] = vid
        eval_res["filename"] = fn
        eval_res["label"] = label
        video_results.append(eval_res)

    total_el = time.time() - total_t0
    log.info("Completed dense extraction and evaluation in %.1fs (~%.1f min)", total_el, total_el / 60)

    df_res = pd.DataFrame(video_results)
    out_csv = DATA_DIR / "dense_evaluation_results.csv"
    df_res.to_csv(out_csv, index=False)
    log.info("Saved per-video results to %s", out_csv)

    # Print summary
    print("\n" + "=" * 80)
    print("STAGE 4e - DENSE WINDOW WITHIN-VIDEO EVALUATION RESULTS (19 ANOMALY VIDEOS)")
    print("=" * 80)

    print("\nPER-VIDEO FRACTION OF WINDOWS INSIDE AN EVENT & AUROCs:")
    disp_cols = ["video_id", "filename", "label", "n_win", "n_events", "fraction_event", "auc_a", "auc_b", "auc_c", "auc_d1", "auc_d2"]
    print(df_res[disp_cols].to_string(index=False))

    valid_df = df_res[df_res["has_both"]].copy()
    print(f"\nEvaluated AUROC across {len(valid_df)} videos with both event & non-event windows (out of {len(df_res)} total):")

    score_names = {
        "auc_a": "(a) Cosine to median",
        "auc_b": "(b) Dist to 3 non-adj",
        "auc_c": "(c) Motion z-score",
        "auc_d1": "(d1) Rank-avg (a)+(c)",
        "auc_d2": "(d2) Rank-avg (b)+(c)",
    }

    summary_rows = []
    rng = np.random.RandomState(42)

    for col, name in score_names.items():
        vals = valid_df[col].values
        mean_val = float(np.mean(vals))
        median_val = float(np.median(vals))

        boot_means = []
        for _ in range(1000):
            samp = rng.choice(vals, size=len(vals), replace=True)
            boot_means.append(np.mean(samp))
        ci_low = float(np.percentile(boot_means, 2.5))
        ci_high = float(np.percentile(boot_means, 97.5))
        excludes_05 = bool(ci_low > 0.5 or ci_high < 0.5)

        summary_rows.append({
            "score": name,
            "mean_auroc": mean_val,
            "median_auroc": median_val,
            "ci_95": f"[{ci_low:.4f}, {ci_high:.4f}]",
            "ci_low": ci_low,
            "ci_high": ci_high,
            "excludes_05": excludes_05,
            "diff_vs_05": mean_val - 0.5,
            "diff_vs_c": mean_val - float(np.mean(valid_df["auc_c"].values)),
        })

    sum_df = pd.DataFrame(summary_rows)
    print("\n" + sum_df[["score", "mean_auroc", "median_auroc", "ci_95", "excludes_05", "diff_vs_05", "diff_vs_c"]].to_string(index=False))

    print("\nPER-CLASS MEAN AUROC:")
    print(valid_df.groupby("label")[["auc_a", "auc_b", "auc_c", "auc_d1", "auc_d2"]].mean().to_string())

    # Decision rule check
    print("\nDECISION RULE CHECK:")
    for _, r in sum_df.iterrows():
        meets = (r["mean_auroc"] >= 0.65) and r["excludes_05"]
        print(f"  {r['score']:<25}: Mean={r['mean_auroc']:.4f}, CI={r['ci_95']} -> Meets Alert Rule (>=0.65 & excludes 0.5): {meets}")


if __name__ == "__main__":
    run_pipeline()
