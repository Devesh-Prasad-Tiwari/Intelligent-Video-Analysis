"""
eval/cache_motions.py
=====================
Extracts and caches 8s window motion energies (5 fps, 160x90, 4s stride)
for all Train Normal (35), Test Normal (15), and Annotated Anomaly (19) videos.
"""

import pathlib
import sys
import time
import cv2
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "stage4f_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

from eval.stage4e_threshold_scan import extract_window_motions_fast

def cache_all():
    manifest = pd.read_csv(DATA_DIR / "manifest.csv")
    manifest["fn"] = manifest["path"].apply(lambda p: pathlib.Path(p).name)

    ann_path = DATA_DIR / "raw" / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt"
    annotations = set()
    with open(ann_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 6:
                annotations.add(parts[0])

    train_norm = manifest[(manifest["label"] == "Normal") & (manifest["split"] == "train")]
    test_norm = manifest[(manifest["label"] == "Normal") & (manifest["split"] == "test")]
    anom_19 = manifest[manifest["fn"].isin(annotations) & (manifest["label"] != "Normal")]

    targets = [
        ("Train Normal", train_norm),
        ("Test Normal", test_norm),
        ("Annotated Anomaly", anom_19),
    ]

    for group_name, df_group in targets:
        print(f"\n--- Caching {group_name} ({len(df_group)} videos) ---", flush=True)
        t0 = time.time()
        for idx, (_, row) in enumerate(df_group.iterrows()):
            vid = row["video_id"]
            cache_file = CACHE_DIR / f"{vid}.npz"
            if cache_file.exists():
                continue
            path = row["path"]
            times, motions = extract_window_motions_fast(path, win_sec=8.0, stride_sec=4.0, sample_fps=5)
            np.savez_compressed(
                cache_file,
                times=np.array(times, dtype=np.float32),
                motions=np.array(motions, dtype=np.float32),
                total_frames=row["total_frames"],
                fps=row["fps"],
                video_id=vid,
                label=row["label"],
            )
            print(f"  [{idx+1}/{len(df_group)}] Cached {vid} ({len(motions)} windows)", flush=True)
        print(f"Group {group_name} done in {time.time()-t0:.2f}s", flush=True)

if __name__ == "__main__":
    cache_all()
