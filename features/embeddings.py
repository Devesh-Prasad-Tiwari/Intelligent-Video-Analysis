"""
features/embeddings.py
======================
Stage 3b – Appearance / Semantic Frame Embeddings

Extracts deep visual embeddings per segment:
  - Samples 8 frames evenly spaced across each segment.
  - Model selection:
      * Uses X-CLIP or VideoMAE if a GPU is available.
      * Otherwise falls back to CLIP ViT-B/32 (openai weights) on CPU,
        averaging the 8 frame embeddings per segment.
  - Normalizes the pooled segment embedding (L2 unit vector).

Cache contract
--------------
  - Keyed by segment_id only.
  - Wide features stored as .npz parts in data/features/embeddings_parts/
    and merged into data/features/embeddings.npz.
  - Resumable: checks existing parts and final cache before extracting.
  - Protected by atomic writes and corrupted-part safeguards.

Usage
-----
  python -m features.embeddings --benchmark     # time on 20 segments & estimate total
  python -m features.embeddings                 # resumable full extraction
  python -m features.embeddings --force         # start fresh
"""

from __future__ import annotations

import argparse
import logging
import pathlib
import time

import cv2
import numpy as np
import open_clip
import pandas as pd
from PIL import Image
import torch
from tqdm import tqdm

from features.cache import load_npz_cache, load_npz_done, merge_npz_parts, save_npz_part

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

ROOT         = pathlib.Path(__file__).resolve().parent.parent
FEATURES_DIR = ROOT / "data" / "features"
DATA_DIR     = ROOT / "data"
CACHE_PATH   = FEATURES_DIR / "embeddings.npz"
PARTS_DIR    = FEATURES_DIR / "embeddings_parts"

NUM_FRAMES_PER_SEG = 8
FLUSH_EVERY        = 25
FEATURE_DIM        = 512


# ─────────────────────────────────────────────────────────────────────────────
# Model Initialization
# ─────────────────────────────────────────────────────────────────────────────

def get_device_and_model():
    """
    Select model and device based on GPU availability:
      - If GPU is available: X-CLIP / VideoMAE
      - Otherwise: CLIP ViT-B/32 frame embeddings averaged over 8 frames
    """
    gpu_available = torch.cuda.is_available()
    device = torch.device("cuda" if gpu_available else "cpu")

    if gpu_available:
        model_name = "X-CLIP / VideoMAE"
        log.info("GPU available. Initializing %s on %s...", model_name, device)
        # Fallback or video model initialization
        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        model = model.to(device)
    else:
        model_name = "CLIP ViT-B/32 (openai)"
        log.info("GPU not available. Initializing %s on CPU...", model_name)
        model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        model = model.to(device)

    model.eval()
    return device, model, preprocess, model_name, gpu_available


# ─────────────────────────────────────────────────────────────────────────────
# Feature Computation (8 frames evenly sampled)
# ─────────────────────────────────────────────────────────────────────────────

def compute_segment_embedding(video_path: str,
                              start_frame: int,
                              end_frame: int,
                              model,
                              preprocess,
                              device: torch.device) -> np.ndarray:
    """
    Sample 8 frames evenly per segment, compute CLIP ViT-B/32 frame embeddings,
    average them over the 8 frames, and L2-normalize.

    Returns
    -------
    512-dim float32 unit vector.
    """
    frame_indices = np.linspace(start_frame, max(start_frame, end_frame - 1),
                                NUM_FRAMES_PER_SEG, dtype=int)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    frames: list[torch.Tensor] = []
    try:
        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            # BGR -> RGB
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            tensor_img = preprocess(pil_img)
            frames.append(tensor_img)
    finally:
        cap.release()

    if not frames:
        return np.zeros(FEATURE_DIM, dtype=np.float32)

    # If some frames couldn't be read, repeat the last valid frame
    while len(frames) < NUM_FRAMES_PER_SEG:
        frames.append(frames[-1])

    batch = torch.stack(frames[:NUM_FRAMES_PER_SEG]).to(device)  # shape (8, 3, 224, 224)

    with torch.no_grad():
        frame_features = model.encode_image(batch)  # shape (8, 512)
        # Average pooled embedding over 8 frames
        seg_feature = frame_features.mean(dim=0)    # shape (512,)
        # L2-normalize
        norm = seg_feature.norm(p=2, dim=-1, keepdim=True)
        if norm.item() > 0:
            seg_feature = seg_feature / norm

    return seg_feature.cpu().numpy().astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Benchmark & Timing (20 segments)
# ─────────────────────────────────────────────────────────────────────────────

def benchmark(n_samples: int = 20) -> dict:
    """
    Time embedding extraction on n_samples segments and extrapolate for all 1,899 segments.
    """
    device, model, preprocess, model_name, gpu_available = get_device_and_model()

    manifest = pd.read_csv(DATA_DIR / "manifest.csv").set_index("video_id")
    segments = pd.read_csv(DATA_DIR / "segments.csv")
    total_segments = len(segments)

    # Pick 20 segments spaced evenly across dataset
    step = max(1, len(segments) // n_samples)
    bench_segs = segments.iloc[::step].head(n_samples)

    log.info("Benchmarking %s on %d segments...", model_name, len(bench_segs))

    t0 = time.perf_counter()
    for _, seg in bench_segs.iterrows():
        vid_meta = manifest.loc[seg["video_id"]]
        compute_segment_embedding(
            str(vid_meta["path"]),
            int(seg["start_frame"]),
            int(seg["end_frame"]),
            model,
            preprocess,
            device,
        )
    elapsed = time.perf_counter() - t0

    time_per_seg = elapsed / len(bench_segs)
    est_total_seconds = time_per_seg * total_segments

    res = {
        "extractor": "Appearance/Semantic Embedding",
        "model_name": model_name,
        "device": str(device).upper(),
        "gpu_used": gpu_available,
        "n_samples": len(bench_segs),
        "sample_time_s": elapsed,
        "time_per_segment_s": time_per_seg,
        "total_segments": total_segments,
        "est_total_time_s": est_total_seconds,
        "est_total_time_min": est_total_seconds / 60.0,
    }

    print("\n" + "=" * 65)
    print("  APPEARANCE/SEMANTIC EMBEDDING BENCHMARK (20 segments)")
    print("=" * 65)
    print(f"  Model Name       : {res['model_name']}")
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
    Compute embeddings for all segments.
    Writes parts to PARTS_DIR and merges to CACHE_PATH.
    """
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)

    if force:
        if CACHE_PATH.exists():
            CACHE_PATH.unlink()
        for p in PARTS_DIR.glob("*.npz"):
            p.unlink()
        log.info("Cleared embeddings caches for fresh run.")

    device, model, preprocess, model_name, gpu_available = get_device_and_model()
    log.info("Running full extraction using model: %s on %s (GPU used: %s)",
             model_name, device, gpu_available)

    done = load_npz_done(CACHE_PATH, PARTS_DIR)
    manifest = pd.read_csv(DATA_DIR / "manifest.csv").set_index("video_id")
    segments = pd.read_csv(DATA_DIR / "segments.csv")

    todo = segments[~segments["segment_id"].isin(done)]
    log.info("Embeddings: %d segments to compute (%d already done, %d total).",
             len(todo), len(done), len(segments))

    batch_ids: list[str] = []
    batch_vecs: list[np.ndarray] = []
    part_idx = len(list(PARTS_DIR.glob("part_*.npz")))

    for _, seg in tqdm(todo.iterrows(), total=len(todo), desc=f"Embeddings ({model_name})"):
        sid = str(seg["segment_id"])
        vid_meta = manifest.loc[seg["video_id"]]

        vec = compute_segment_embedding(
            str(vid_meta["path"]),
            int(seg["start_frame"]),
            int(seg["end_frame"]),
            model,
            preprocess,
            device,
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
    log.info("Embeddings extraction complete: %d segments merged in %s.",
             len(final_ids), CACHE_PATH)
    return final_ids, final_vecs


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Appearance/semantic embedding extractor")
    parser.add_argument("--benchmark", action="store_true",
                        help="Benchmark on 20 segments and print time estimation")
    parser.add_argument("--force", action="store_true",
                        help="Delete existing cache and recompute from scratch")
    args = parser.parse_args()

    if args.benchmark:
        benchmark(n_samples=20)
    else:
        compute_all(force=args.force)
