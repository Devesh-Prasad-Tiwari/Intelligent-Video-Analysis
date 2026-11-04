"""
eval/benchmark_latency.py
=========================
STAGE 4e - End-to-End Latency Benchmark for v1 and v1e

Measures end-to-end single-window latency on CPU over 30 distinct 8 s windows:
- v1e (Embeddings only):
    Frame decode (8 frames) + CLIP ViT-B/32 + StandardScaler + KMeans k=10 assignment
- v1 (Combined C_w0.5):
    Frame decode (8 frames CLIP + 40 frames flow) + CLIP ViT-B/32 + Farneback optical flow (18-d) + log1p
    + StandardScaler (motion & emb) + KMeans k=10 assignment

Reports median, mean, std, min, max and per-component breakdown over 30 windows.
"""

from __future__ import annotations

import logging
import pathlib
import sys
import time

import cv2
import joblib
import numpy as np
import open_clip
import pandas as pd
from PIL import Image
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

log = logging.getLogger("latency_bench")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def run_benchmark():
    manifest = pd.read_csv(ROOT / "data" / "manifest.csv")
    test_manifest = manifest[manifest["split"] == "TEST"].copy()
    if len(test_manifest) < 10:
        test_manifest = manifest.copy()

    log.info("Loading model bundles...")
    b1 = joblib.load(ROOT / "models" / "v1" / "model_bundle.joblib")
    b1e = joblib.load(ROOT / "models" / "v1e" / "model_bundle.joblib")

    log.info("Loading CLIP ViT-B/32 on CPU...")
    device = torch.device("cpu")
    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", device=device)
    clip_model.eval()

    # Select 30 distinct windows across test videos
    rng = np.random.RandomState(42)
    sample_videos = test_manifest.sample(n=min(30, len(test_manifest)), random_state=42, replace=False)

    windows = []
    for _, row in sample_videos.iterrows():
        vpath = row["path"]
        tot_f = int(row["total_frames"])
        fps = float(row["fps"]) or 30.0
        win_len = int(round(8.0 * fps))
        if tot_f <= win_len:
            continue
        max_start = tot_f - win_len
        s_f = int(rng.randint(0, max_start))
        windows.append((vpath, s_f, s_f + win_len, fps))
        if len(windows) >= 30:
            break

    # If fewer than 30, add more windows from same videos
    while len(windows) < 30:
        row = sample_videos.sample(n=1, random_state=rng.randint(10000)).iloc[0]
        vpath = row["path"]
        tot_f = int(row["total_frames"])
        fps = float(row["fps"]) or 30.0
        win_len = int(round(8.0 * fps))
        max_start = max(1, tot_f - win_len)
        s_f = int(rng.randint(0, max_start))
        windows.append((vpath, s_f, s_f + win_len, fps))

    log.info("Selected %d windows for latency benchmark. Running warmup...", len(windows))

    # Warmup
    warm_vpath, warm_s, warm_e, warm_fps = windows[0]
    cap = cv2.VideoCapture(warm_vpath)
    cap.set(cv2.CAP_PROP_POS_FRAMES, warm_s)
    _, f = cap.read()
    cap.release()
    if f is not None:
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        t = clip_preprocess(Image.fromarray(rgb)).unsqueeze(0).to(device)
        with torch.no_grad():
            _ = clip_model.encode_image(t)

    log.info("Benchmarking v1 and v1e across 30 windows...")

    v1e_records = []
    v1_records = []

    for i, (vpath, s_f, e_f, fps) in enumerate(windows):
        win_len = e_f - s_f

        # ---------------------------------------------------------------------
        # 1. Benchmark v1e (Embeddings Only Pipeline)
        # ---------------------------------------------------------------------
        t0 = time.perf_counter()

        # Step 1a: Frame decode (8 frames)
        cap = cv2.VideoCapture(vpath)
        clip_indices = np.linspace(s_f, e_f - 1, 8, dtype=int)
        clip_frames = []
        for c_idx in clip_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, c_idx)
            ret, frame = cap.read()
            if ret and frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                clip_frames.append(clip_preprocess(Image.fromarray(rgb)))
            else:
                clip_frames.append(torch.zeros(3, 224, 224))
        cap.release()
        t_decode_v1e = time.perf_counter() - t0

        # Step 1b: CLIP inference
        t1 = time.perf_counter()
        tensors = torch.stack(clip_frames).to(device)
        with torch.no_grad():
            emb = clip_model.encode_image(tensors)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            emb_mean = emb.mean(dim=0, keepdim=True)
            emb_mean = emb_mean / emb_mean.norm(dim=-1, keepdim=True)
            emb_np = emb_mean.cpu().numpy()  # (1, 512)
        t_clip_v1e = time.perf_counter() - t1

        # Step 1c: Scaler
        t2 = time.perf_counter()
        scaler_v1e = b1e["artifacts"]["scaler"]
        scaled_emb = scaler_v1e.transform(emb_np)
        t_scaler_v1e = time.perf_counter() - t2

        # Step 1d: KMeans assignment
        t3 = time.perf_counter()
        kmeans_v1e = b1e["model"]
        _ = kmeans_v1e.predict(scaled_emb)
        t_assign_v1e = time.perf_counter() - t3

        t_total_v1e = time.perf_counter() - t0

        v1e_records.append({
            "decode": t_decode_v1e,
            "clip": t_clip_v1e,
            "scaler": t_scaler_v1e,
            "assign": t_assign_v1e,
            "total": t_total_v1e,
        })

        # ---------------------------------------------------------------------
        # 2. Benchmark v1 (Combined C_w0.5 Pipeline: Flow + CLIP)
        # ---------------------------------------------------------------------
        t0 = time.perf_counter()

        # Step 2a: Frame decode (8 frames for CLIP + 40 frames for flow at 5 fps)
        cap = cv2.VideoCapture(vpath)
        flow_step = max(1, int(round(fps / 5.0)))
        flow_indices = list(range(s_f, e_f, flow_step))
        flow_grays = []
        clip_frames_v1 = []

        # Read frames for flow and clip
        for f_idx in flow_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ret, frame = cap.read()
            if ret and frame is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                flow_grays.append(cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA))
                if len(clip_frames_v1) < 8 and (f_idx - s_f) >= len(clip_frames_v1) * (win_len / 8):
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    clip_frames_v1.append(clip_preprocess(Image.fromarray(rgb)))
        cap.release()

        while len(clip_frames_v1) < 8:
            clip_frames_v1.append(torch.zeros(3, 224, 224))
        t_decode_v1 = time.perf_counter() - t0

        # Step 2b: CLIP inference
        t1 = time.perf_counter()
        tensors_v1 = torch.stack(clip_frames_v1).to(device)
        with torch.no_grad():
            emb1 = clip_model.encode_image(tensors_v1)
            emb1 = emb1 / emb1.norm(dim=-1, keepdim=True)
            emb1_mean = emb1.mean(dim=0, keepdim=True)
            emb1_mean = emb1_mean / emb1_mean.norm(dim=-1, keepdim=True)
            emb1_np = emb1_mean.cpu().numpy()  # (1, 512)
        t_clip_v1 = time.perf_counter() - t1

        # Step 2c: Optical flow (Farneback flow on 160x90 frames)
        t2 = time.perf_counter()
        all_mags, all_angs = [], []
        for j in range(len(flow_grays) - 1):
            fl = cv2.calcOpticalFlowFarneback(
                flow_grays[j], flow_grays[j + 1], None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            dx, dy = fl[..., 0], fl[..., 1]
            mag, ang = cv2.cartToPolar(dx, dy, angleInDegrees=False)
            all_mags.append(mag.ravel())
            all_angs.append(ang.ravel())

        if all_mags:
            flat_mags = np.concatenate(all_mags)
            flat_angs = np.concatenate(all_angs)
            mag_hist, _ = np.histogram(flat_mags, bins=8, range=(0.0, 20.0))
            mag_hist = mag_hist.astype(np.float32)
            if mag_hist.sum() > 0:
                mag_hist /= mag_hist.sum()

            dir_hist, _ = np.histogram(flat_angs, bins=8, range=(0.0, 2 * np.pi), weights=flat_mags)
            dir_hist = dir_hist.astype(np.float32)
            if dir_hist.sum() > 0:
                dir_hist /= dir_hist.sum()

            mean_mag = float(np.mean(flat_mags))
            std_mag = float(np.std(flat_mags))
            raw_flow = np.concatenate([mag_hist, dir_hist, [mean_mag, std_mag]]).astype(np.float32)
        else:
            raw_flow = np.zeros(18, dtype=np.float32)

        # log1p on magnitude features (first 8 bins and last 2 columns)
        proc_flow = raw_flow.copy()
        proc_flow[:8] = np.log1p(proc_flow[:8])
        proc_flow[16:18] = np.log1p(proc_flow[16:18])
        proc_flow = proc_flow.reshape(1, -1)
        t_flow_v1 = time.perf_counter() - t2

        # Step 2d: Scalers & weighting (w=0.5)
        t3 = time.perf_counter()
        scaler_motion = b1["artifacts"]["scaler_motion"]
        scaler_emb = b1["artifacts"]["scaler_emb"]
        w = b1["artifacts"].get("weight_w", 0.5)

        scaled_motion = scaler_motion.transform(proc_flow)
        scaled_emb1 = scaler_emb.transform(emb1_np)
        combined = np.concatenate([w * scaled_motion, scaled_emb1], axis=1)
        t_scaler_v1 = time.perf_counter() - t3

        # Step 2e: KMeans assignment
        t4 = time.perf_counter()
        kmeans_v1 = b1["model"]
        _ = kmeans_v1.predict(combined)
        t_assign_v1 = time.perf_counter() - t4

        t_total_v1 = time.perf_counter() - t0

        v1_records.append({
            "decode": t_decode_v1,
            "clip": t_clip_v1,
            "flow": t_flow_v1,
            "scaler": t_scaler_v1,
            "assign": t_assign_v1,
            "total": t_total_v1,
        })

    df_v1e = pd.DataFrame(v1e_records)
    df_v1 = pd.DataFrame(v1_records)

    print("\n" + "=" * 80)
    print("STAGE 4e - END-TO-END LATENCY BENCHMARK (MEDIAN OVER 30 WINDOWS, CPU)")
    print("=" * 80)

    print("\n[v1e - Embeddings Only (Feature Set A)]")
    print(f"  Frame Decode (8 frames)        : Median = {df_v1e['decode'].median():.4f}s  (Mean: {df_v1e['decode'].mean():.4f}s)")
    print(f"  CLIP ViT-B/32 Inference (8 f)  : Median = {df_v1e['clip'].median():.4f}s  (Mean: {df_v1e['clip'].mean():.4f}s)")
    print(f"  StandardScaler Transform       : Median = {df_v1e['scaler'].median():.6f}s (Mean: {df_v1e['scaler'].mean():.6f}s)")
    print(f"  KMeans k=10 Assignment         : Median = {df_v1e['assign'].median():.6f}s (Mean: {df_v1e['assign'].mean():.6f}s)")
    print(f"  TOTAL END-TO-END LATENCY (v1e) : Median = {df_v1e['total'].median():.4f}s  (Mean: {df_v1e['total'].mean():.4f}s, Std: {df_v1e['total'].std():.4f}s)")

    print("\n[v1 - Combined C_w0.5 (Embeddings + Optical Flow)]")
    print(f"  Frame Decode (CLIP + Flow)     : Median = {df_v1['decode'].median():.4f}s  (Mean: {df_v1['decode'].mean():.4f}s)")
    print(f"  CLIP ViT-B/32 Inference (8 f)  : Median = {df_v1['clip'].median():.4f}s  (Mean: {df_v1['clip'].mean():.4f}s)")
    print(f"  Farneback Optical Flow (18-d)  : Median = {df_v1['flow'].median():.4f}s  (Mean: {df_v1['flow'].mean():.4f}s)")
    print(f"  StandardScalers + Concat (w=0.5): Median = {df_v1['scaler'].median():.6f}s (Mean: {df_v1['scaler'].mean():.6f}s)")
    print(f"  KMeans k=10 Assignment         : Median = {df_v1['assign'].median():.6f}s (Mean: {df_v1['assign'].mean():.6f}s)")
    print(f"  TOTAL END-TO-END LATENCY (v1)  : Median = {df_v1['total'].median():.4f}s  (Mean: {df_v1['total'].mean():.4f}s, Std: {df_v1['total'].std():.4f}s)")

    out_csv = ROOT / "data" / "latency_benchmark_30windows.csv"
    res_summary = pd.DataFrame([
        {
            "model": "v1e (embeddings only)",
            "median_total_sec": df_v1e["total"].median(),
            "mean_total_sec": df_v1e["total"].mean(),
            "median_decode_sec": df_v1e["decode"].median(),
            "median_clip_sec": df_v1e["clip"].median(),
            "median_scaler_sec": df_v1e["scaler"].median(),
            "median_assign_sec": df_v1e["assign"].median(),
        },
        {
            "model": "v1 (combined C_w0.5)",
            "median_total_sec": df_v1["total"].median(),
            "mean_total_sec": df_v1["total"].mean(),
            "median_decode_sec": df_v1["decode"].median(),
            "median_clip_sec": df_v1["clip"].median(),
            "median_flow_sec": df_v1["flow"].median(),
            "median_scaler_sec": df_v1["scaler"].median(),
            "median_assign_sec": df_v1["assign"].median(),
        },
    ])
    res_summary.to_csv(out_csv, index=False)
    log.info("Saved latency benchmark summary to %s", out_csv)


if __name__ == "__main__":
    run_benchmark()
