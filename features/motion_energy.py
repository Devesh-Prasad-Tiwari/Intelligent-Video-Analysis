"""
features/motion_energy.py
=========================
Stage 2 – Motion Energy Baseline

Computes mean absolute frame-difference (motion energy) for each segment,
sampled at 5 fps, resized to 160x90.

Cache contract
--------------
  File    : data/features/motion_energy.csv
  Columns : segment_id, energy
  No split / label / video_id columns are stored here.
  Split is joined at evaluation time from segments.csv.

Resumable
---------
  On each run the set of already-done segment_ids is read from the cache.
  Only missing segments are processed; results are appended in batches.
  An interrupted run can be resumed by re-running the same command.

Baseline binning
----------------
  Thresholds (terciles) are computed on the TRAIN split only, by joining
  the cache with segments.csv at evaluation time.  The thresholds are NOT
  stored inside the cache file.

Usage
-----
  python -m features.motion_energy          # resumable
  python -m features.motion_energy --force  # delete cache and start fresh
"""

from __future__ import annotations

import logging
import pathlib

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from features.cache import append_rows, load_cache, load_done

log = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

ROOT         = pathlib.Path(__file__).resolve().parent.parent
FEATURES_DIR = ROOT / "data" / "features"
DATA_DIR     = ROOT / "data"
CACHE_PATH   = FEATURES_DIR / "motion_energy.csv"

SAMPLE_FPS = 5
RESIZE_W   = 160
RESIZE_H   = 90
FLUSH_EVERY = 50        # append to disk every N segments
BIN_LABELS  = ["idle", "low", "high"]


# ─────────────────────────────────────────────────────────────────────────────
# Core computation
# ─────────────────────────────────────────────────────────────────────────────

def _compute_one(video_path: str,
                 start_frame: int,
                 end_frame:   int,
                 native_fps:  float) -> float | None:
    """
    Mean absolute frame difference sampled at SAMPLE_FPS, resized to 160x90.
    Returns None when the video is unreadable or yields < 2 valid frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    step = max(1, round(native_fps / SAMPLE_FPS))
    frame_indices = range(start_frame, end_frame, step)

    frames: list[np.ndarray] = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (RESIZE_W, RESIZE_H),
                          interpolation=cv2.INTER_AREA)
        frames.append(gray.astype(np.float32))

    cap.release()
    if len(frames) < 2:
        return None

    diffs = [np.mean(np.abs(frames[i + 1] - frames[i]))
             for i in range(len(frames) - 1)]
    return float(np.mean(diffs))


# ─────────────────────────────────────────────────────────────────────────────
# Batch extraction – resumable
# ─────────────────────────────────────────────────────────────────────────────

def compute_all(force: bool = False) -> pd.DataFrame:
    """
    Compute (or resume) motion energy for every segment in segments.csv.

    Parameters
    ----------
    force : bool
        Delete the existing cache and start from scratch.

    Returns
    -------
    DataFrame with columns: segment_id, energy
    """
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    if force and CACHE_PATH.exists():
        CACHE_PATH.unlink()
        log.info("Cache deleted; starting fresh.")

    # Which segments are already done?
    done = load_done(CACHE_PATH)
    if done:
        log.info("Resuming: %d segments already cached.", len(done))

    manifest = pd.read_csv(DATA_DIR / "manifest.csv")
    segments = pd.read_csv(DATA_DIR / "segments.csv")

    # Fast lookup: video_id -> {path, fps}
    vid_meta = (
        manifest.set_index("video_id")[["path", "fps"]]
        .to_dict("index")
    )

    # Filter to only segments not yet computed
    todo = segments[~segments["segment_id"].isin(done)]
    log.info("%d segments to process (%d total).",
             len(todo), len(segments))

    batch: list[dict] = []
    for _, seg in tqdm(todo.iterrows(), total=len(todo),
                       desc="Motion energy"):
        vid = vid_meta.get(seg["video_id"])
        if vid is None:
            continue

        energy = _compute_one(
            vid["path"],
            int(seg["start_frame"]),
            int(seg["end_frame"]),
            float(vid["fps"]),
        )

        # Cache only segment_id + energy (no split/label/video_id)
        batch.append({"segment_id": str(seg["segment_id"]), "energy": energy})

        if len(batch) >= FLUSH_EVERY:
            append_rows(CACHE_PATH, batch)
            batch.clear()

    # Flush remaining
    if batch:
        append_rows(CACHE_PATH, batch)

    cache = load_cache(CACHE_PATH)
    log.info("Cache complete: %d rows in %s.",
             len(cache) if cache is not None else 0, CACHE_PATH)
    return cache if cache is not None else pd.DataFrame(columns=["segment_id", "energy"])


# ─────────────────────────────────────────────────────────────────────────────
# Binning (train-split thresholds, joined from segments.csv)
from eval.metrics import adjusted_rand_index, cluster_purity, results_table, review_reduction

BASELINE_RESULTS_PATH = ROOT / "data" / "baseline_results.csv"


# ─────────────────────────────────────────────────────────────────────────────
# Binning (train-split thresholds, joined from segments.csv)
# ─────────────────────────────────────────────────────────────────────────────

def compute_bins(cache: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    Join motion_energy cache with segments.csv, compute tercile thresholds
    on the TRAIN split only, and return a DataFrame:

        segment_id, energy, bin

    The thresholds are logged but NOT written into the cache file.

    Parameters
    ----------
    cache : optional pre-loaded cache DataFrame.
            If None, loads from CACHE_PATH automatically.
    """
    if cache is None:
        cache = load_cache(CACHE_PATH)
    if cache is None or cache.empty:
        raise FileNotFoundError(
            f"Cache not found or empty: {CACHE_PATH}. "
            "Run compute_all() first."
        )

    segments = pd.read_csv(DATA_DIR / "segments.csv",
                           usecols=["segment_id", "split", "label"])

    df = cache.merge(segments, on="segment_id", how="left")

    train_energies = df.loc[
        (df["split"] == "train") & df["energy"].notna(), "energy"
    ]
    if len(train_energies) < 3:
        raise ValueError("Not enough train segments to compute thresholds.")

    q33, q66 = np.percentile(train_energies, [100 / 3, 200 / 3])
    log.info(
        "Train-split tercile thresholds: idle < %.4f <= low < %.4f <= high",
        q33, q66,
    )

    def _bin(e: float | None) -> str | None:
        if e is None or (isinstance(e, float) and np.isnan(e)):
            return None
        if e < q33:
            return "idle"
        if e < q66:
            return "low"
        return "high"

    df["bin"] = df["energy"].map(_bin)
    return df   # columns: segment_id, energy, split, label, bin


def compute_k_matched_baseline(cache: pd.DataFrame | None = None,
                               k_values: tuple[int, ...] = (3, 5, 10, 20, 30),
                               output_csv: pathlib.Path | None = BASELINE_RESULTS_PATH) -> pd.DataFrame:
    """
    Evaluate k-matched motion-energy baselines for quantile bins at k in k_values.
    All quantile thresholds are derived strictly from the TRAIN split only.

    Parameters
    ----------
    cache : optional DataFrame of cached motion energy (segment_id, energy).
    k_values : tuple of cluster counts k (e.g. 3, 5, 10, 20).
    output_csv : optional path to save the baseline results table.

    Returns
    -------
    pd.DataFrame containing the evaluation records for train and test splits.
    """
    if cache is None:
        cache = load_cache(CACHE_PATH)
    if cache is None or cache.empty:
        raise FileNotFoundError(
            f"Cache not found or empty: {CACHE_PATH}. "
            "Run compute_all() first."
        )

    segments = pd.read_csv(DATA_DIR / "segments.csv",
                           usecols=["segment_id", "split", "label"])
    df = cache.merge(segments, on="segment_id", how="left")

    train_energies = df.loc[
        (df["split"] == "train") & df["energy"].notna(), "energy"
    ]
    if len(train_energies) < max(k_values):
        raise ValueError("Not enough train segments to compute quantile thresholds.")

    records: list[dict] = []

    for k in k_values:
        percentiles = np.linspace(0, 100, k + 1)[1:-1]
        thresholds = np.percentile(train_energies, percentiles)
        log.info("k=%d quantile thresholds (train split): %s", k, np.round(thresholds, 4))

        # Assign quantile bins 0 .. k-1
        # np.digitize returns 0..k-1 when thresholds are used as interior boundaries
        bin_col = f"bin_k{k}"
        df[bin_col] = np.digitize(df["energy"].fillna(0), thresholds)

        for split in ["test", "train"]:
            sub = df[df["split"] == split]
            if sub.empty:
                continue

            labels_true = sub["label"].values
            labels_pred = sub[bin_col].values

            purity = cluster_purity(labels_true, labels_pred)
            ari = adjusted_rand_index(labels_true, labels_pred)
            red = review_reduction(k, len(sub))

            records.append({
                "method": f"motion_energy_k{k}",
                "split": split,
                "n_groups": k,
                "purity": purity,
                "ari": ari,
                "review_reduction": red,
            })

    table = results_table(records)

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(output_csv, index=False)
        log.info("Saved baseline results table to %s", output_csv)

    return table


# ─────────────────────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────────────────────

def print_baseline_summary(df: pd.DataFrame, results_tbl: pd.DataFrame | None = None) -> None:
    """Print bin distribution per split and baseline results comparison."""
    print("\n" + "=" * 60)
    print("  STAGE 2 - Motion Energy Baseline Summary")
    print("=" * 60)
    for split in ["train", "test"]:
        sub = df[df["split"] == split]
        counts = sub["bin"].value_counts().reindex(BIN_LABELS, fill_value=0)
        print(f"\n  {split.upper()} split  ({len(sub)} segments):")
        for b, c in counts.items():
            pct = 100 * c / max(len(sub), 1)
            print(f"    {b:6s}: {c:5d}  ({pct:.1f}%)")
    print("\n  Thresholds derived from TRAIN split terciles (not stored in cache).")

    if results_tbl is not None and not results_tbl.empty:
        print("\n" + "=" * 60)
        print("  BASELINE RESULTS TABLE (k-matched quantile bins)")
        print("=" * 60)
        print(results_tbl.to_string(index=False))

    print("=" * 60 + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Stage 2: compute motion energy and k-matched baselines"
    )
    parser.add_argument("--force", action="store_true",
                        help="Delete cache and recompute from scratch")
    args = parser.parse_args()

    cache = compute_all(force=args.force)
    df    = compute_bins(cache)
    tbl   = compute_k_matched_baseline(cache)
    print_baseline_summary(df, results_tbl=tbl)
