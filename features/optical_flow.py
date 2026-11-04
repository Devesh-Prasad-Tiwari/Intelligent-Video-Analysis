"""
features/optical_flow.py
========================
Stage 3a – Farneback Optical Flow Features

Extracts motion features per segment:
  - Sample ~5 fps, resized to 160x90.
  - Farneback dense optical flow between consecutive sampled frames.
  - Features per segment (18-dimensional vector):
      * magnitude histogram: 8 bins (range 0..20, normalized)
      * direction histogram: 8 bins over [0, 2*pi), magnitude-weighted (normalized)
      * mean of magnitude
      * std of magnitude

Cache contract
--------------
  - Keyed by segment_id only.
  - Wide features stored as .npz parts in data/features/optical_flow_parts/
    and merged into data/features/optical_flow.npz.
  - Resumable: checks existing parts and final cache before extracting.
  - Protected by atomic writes and corrupted-part safeguards.

Usage
-----
  python -m features.optical_flow --benchmark     # time on 20 segments & estimate total
  python -m features.optical_flow                 # resumable full extraction
  python -m features.optical_flow --force         # start fresh
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import time

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from features.cache import load_npz_cache, load_npz_done, merge_npz_parts, save_npz_part

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

ROOT         = pathlib.Path(__file__).resolve().parent.parent
FEATURES_DIR = ROOT / "data" / "features"
DATA_DIR     = ROOT / "data"
CACHE_PATH   = FEATURES_DIR / "optical_flow.npz"
PARTS_DIR    = FEATURES_DIR / "optical_flow_parts"

SAMPLE_FPS   = 5.0
RESIZE_W     = 160
RESIZE_H     = 90
FLUSH_EVERY  = 50
FEATURE_DIM  = 18    # 8 mag bins + 8 dir bins + mean + std


# ─────────────────────────────────────────────────────────────────────────────
# Core Feature Computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_segment_flow(video_path: str,
                         start_frame: int,
                         end_frame: int,
                         native_fps: float) -> np.ndarray:
    """
    Compute Farneback flow features for a single segment.

    Returns
    -------
    18-dim float32 vector:
        [0..7]   : magnitude histogram (8 bins, range 0-20)
        [8..15]  : direction histogram (8 bins, magnitude-weighted)
        [16]     : magnitude mean
        [17]     : magnitude std
    """
    step = max(1, round(native_fps / SAMPLE_FPS))
    frame_indices = list(range(start_frame, end_frame, step))

    if len(frame_indices) < 2:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    sampled_grays: list[np.ndarray] = []
    try:
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (RESIZE_W, RESIZE_H), interpolation=cv2.INTER_AREA)
            sampled_grays.append(gray)
    finally:
        cap.release()

    if len(sampled_grays) < 2:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    all_mags: list[np.ndarray] = []
    all_angs: list[np.ndarray] = []

    for i in range(len(sampled_grays) - 1):
        prev = sampled_grays[i]
        curr = sampled_grays[i + 1]

        flow = cv2.calcOpticalFlowFarneback(
            prev, curr, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        dx = flow[..., 0]
        dy = flow[..., 1]

        mag, ang = cv2.cartToPolar(dx, dy, angleInDegrees=False)  # ang in [0, 2*pi)
        all_mags.append(mag.ravel())
        all_angs.append(ang.ravel())

    if not all_mags:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    flat_mags = np.concatenate(all_mags)
    flat_angs = np.concatenate(all_angs)

    # 1. Magnitude histogram (8 bins in [0, 20])
    mag_hist, _ = np.histogram(flat_mags, bins=8, range=(0.0, 20.0))
    mag_hist = mag_hist.astype(np.float32)
    mag_hist_sum = mag_hist.sum()
    if mag_hist_sum > 0:
        mag_hist /= mag_hist_sum

    # 2. Direction histogram (8 bins in [0, 2*pi), magnitude-weighted)
    dir_hist, _ = np.histogram(flat_angs, bins=8, range=(0.0, 2 * np.pi), weights=flat_mags)
    dir_hist = dir_hist.astype(np.float32)
    dir_hist_sum = dir_hist.sum()
    if dir_hist_sum > 0:
        dir_hist /= dir_hist_sum

    # 3. Mean & std of magnitude
    mean_mag = float(np.mean(flat_mags))
    std_mag  = float(np.std(flat_mags))

    vector = np.concatenate([mag_hist, dir_hist, [mean_mag, std_mag]]).astype(np.float32)
    return vector


# ─────────────────────────────────────────────────────────────────────────────
# Benchmark & Timing (20 segments)
# ─────────────────────────────────────────────────────────────────────────────

def benchmark(n_samples: int = 20) -> dict:
    """
    Time extraction on n_samples segments and extrapolate for all 1,899 segments.
    """
    manifest = pd.read_csv(DATA_DIR / "manifest.csv").set_index("video_id")
    segments = pd.read_csv(DATA_DIR / "segments.csv")
    total_segments = len(segments)

    # Pick 20 diverse segments spread evenly across the dataset
    step = max(1, len(segments) // n_samples)
    bench_segs = segments.iloc[::step].head(n_samples)

    log.info("Benchmarking Farneback optical flow on %d segments...", len(bench_segs))

    t0 = time.perf_counter()
    for _, seg in bench_segs.iterrows():
        vid_meta = manifest.loc[seg["video_id"]]
        compute_segment_flow(
            str(vid_meta["path"]),
            int(seg["start_frame"]),
            int(seg["end_frame"]),
            float(vid_meta["fps"]),
        )
    elapsed = time.perf_counter() - t0

    time_per_seg = elapsed / len(bench_segs)
    est_total_seconds = time_per_seg * total_segments

    res = {
        "extractor": "Farneback Optical Flow",
        "device": "CPU (OpenCV)",
        "gpu_used": False,
        "n_samples": len(bench_segs),
        "sample_time_s": elapsed,
        "time_per_segment_s": time_per_seg,
        "total_segments": total_segments,
        "est_total_time_s": est_total_seconds,
        "est_total_time_min": est_total_seconds / 60.0,
    }

    print("\n" + "=" * 65)
    print("  OPTICAL FLOW EXTRACTOR BENCHMARK (20 segments)")
    print("=" * 65)
    print(f"  Device           : {res['device']}")
    print(f"  GPU Used         : {res['gpu_used']}")
    print(f"  Time for 20 segs : {res['sample_time_s']:.2f} s")
    print(f"  Avg per segment  : {res['time_per_segment_s']:.3f} s/segment")
    print(f"  Total segments   : {res['total_segments']}")
    print(f"  Est. Total Time  : {res['est_total_time_min']:.2f} min ({res['est_total_time_s']:.1f} s)")
    print("=" * 65 + "\n")
    return res


# ─────────────────────────────────────────────────────────────────────────────
# Resumable Full Extraction
# ─────────────────────────────────────────────────────────────────────────────

def compute_all(force: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute optical flow features for all segments.
    Writes parts to PARTS_DIR and merges to CACHE_PATH.
    """
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)

    if force:
        if CACHE_PATH.exists():
            CACHE_PATH.unlink()
        for p in PARTS_DIR.glob("*.npz"):
            p.unlink()
        log.info("Cleared optical flow caches for fresh run.")

    done = load_npz_done(CACHE_PATH, PARTS_DIR)
    manifest = pd.read_csv(DATA_DIR / "manifest.csv").set_index("video_id")
    segments = pd.read_csv(DATA_DIR / "segments.csv")

    todo = segments[~segments["segment_id"].isin(done)]
    log.info("Optical flow: %d segments to compute (%d already done, %d total).",
             len(todo), len(done), len(segments))

    batch_ids: list[str] = []
    batch_vecs: list[np.ndarray] = []
    part_idx = len(list(PARTS_DIR.glob("part_*.npz")))

    for _, seg in tqdm(todo.iterrows(), total=len(todo), desc="Optical flow"):
        sid = str(seg["segment_id"])
        vid_meta = manifest.loc[seg["video_id"]]

        vec = compute_segment_flow(
            str(vid_meta["path"]),
            int(seg["start_frame"]),
            int(seg["end_frame"]),
            float(vid_meta["fps"]),
        )

        batch_ids.append(sid)
        batch_vecs.append(vec)

        if len(batch_ids) >= FLUSH_EVERY:
            part_path = PARTS_DIR / f"part_{part_idx:05d}.npz"
            save_npz_part(part_path, batch_ids, np.stack(batch_vecs))
            batch_ids.clear()
            batch_vecs.clear()
            part_idx += 1

    if batch_ids:
        part_path = PARTS_DIR / f"part_{part_idx:05d}.npz"
        save_npz_part(part_path, batch_ids, np.stack(batch_vecs))

    # Merge all parts into final cache
    final_ids, final_vecs = merge_npz_parts(PARTS_DIR, CACHE_PATH)
    log.info("Optical flow extraction complete: %d segments merged in %s.",
             len(final_ids), CACHE_PATH)
    return final_ids, final_vecs


CACHE_LOG1P_PATH = FEATURES_DIR / "optical_flow_log1p.npz"


def apply_log1p_transform(vectors: np.ndarray) -> np.ndarray:
    """
    Apply log1p transformation to:
      - 8 magnitude histogram bins (columns 0..7)
      - mean magnitude (column 16)
      - std magnitude (column 17)
    Direction histogram bins (columns 8..15) remain unchanged.
    """
    transformed = vectors.copy()
    mag_cols = list(range(8)) + [16, 17]
    transformed[:, mag_cols] = np.log1p(transformed[:, mag_cols])
    return transformed


def generate_log1p_cache(in_path: pathlib.Path = CACHE_PATH,
                         out_path: pathlib.Path = CACHE_LOG1P_PATH) -> tuple[np.ndarray, np.ndarray]:
    """
    Load raw 18-d optical flow features, apply log1p to magnitude columns,
    and save to out_path.
    """
    cache = load_npz_cache(in_path)
    if cache is None:
        raise FileNotFoundError(f"Source optical flow cache not found at {in_path}")
    seg_ids, vecs = cache
    log_vecs = apply_log1p_transform(vecs)

    tmp_out = out_path.with_name(f"{out_path.stem}.tmp.npz")
    with tmp_out.open("wb") as fh:
        np.savez_compressed(fh, segment_ids=seg_ids, vectors=log_vecs)
        fh.flush()
        import os
        os.fsync(fh.fileno())
    tmp_out.replace(out_path)

    log.info("Saved log1p optical flow cache to %s (%d segments, shape %s).",
             out_path, len(seg_ids), log_vecs.shape)
    return seg_ids, log_vecs


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Farneback optical flow feature extractor")
    parser.add_argument("--benchmark", action="store_true",
                        help="Benchmark on 20 segments and print time estimation")
    parser.add_argument("--force", action="store_true",
                        help="Delete existing cache and recompute from scratch")
    parser.add_argument("--log1p", action="store_true",
                        help="Generate optical_flow_log1p.npz from optical_flow.npz")
    args = parser.parse_args()

    if args.benchmark:
        benchmark(n_samples=20)
    elif args.log1p:
        generate_log1p_cache()
    else:
        ids, vecs = compute_all(force=args.force)
        generate_log1p_cache()
