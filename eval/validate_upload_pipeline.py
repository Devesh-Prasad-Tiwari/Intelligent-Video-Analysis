"""
eval/validate_upload_pipeline.py
================================
Validation script for Stage 8 Upload Analysis on held-out test videos.
Reports processing latency and time per minute of video.
"""

from __future__ import annotations

import pathlib
import sys
import time

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from api.analyzer import AnalysisEngine, OUTPUTS_DIR


def validate_test_videos():
    manifest = pd.read_csv(ROOT / "data" / "manifest.csv")
    test_manifest = manifest[manifest["split"] == "test"].copy()

    # Pick 3 diverse test videos (Normal and Anomaly)
    target_ids = ["v00169", "v00203", "v00177"]
    test_subset = test_manifest[test_manifest["video_id"].isin(target_ids)].copy()

    print("=" * 80)
    print("STAGE 8 - UPLOAD ANALYSIS VALIDATION ON HELD-OUT TEST VIDEOS")
    print("=" * 80)

    analyzer = AnalysisEngine()
    print(f"Active Rule: {analyzer.rule_description}")
    print(f"CV 95th Threshold: {analyzer.cv_threshold:.4f} | Rare Cluster Pct: <3.0%\n")

    results = []
    for _, row in test_subset.iterrows():
        vid = row["video_id"]
        vpath = pathlib.Path(row["path"])
        label = row["label"]
        upload_id = f"val_{vid}_{int(time.time())}"

        print(f"Analyzing {vid} ({vpath.name}, duration: {row['total_frames']/row['fps']:.1f}s)...")
        res = analyzer.analyze_video(
            video_path=vpath,
            upload_id=upload_id,
        )

        clips_cnt = len(res.get("group_clips", {}))
        keys_cnt = len(res.get("group_key_images", {}))
        out_dir = OUTPUTS_DIR / upload_id

        # Verify artifacts
        has_tl = (out_dir / "timeline.json").exists()
        has_sum = (out_dir / "analysis_summary.json").exists()
        has_unusual = (out_dir / "most_unusual.json").exists()

        results.append({
            "video_id": vid,
            "filename": vpath.name,
            "label_for_eval": label,
            "duration_sec": res["duration_sec"],
            "total_windows": res["total_windows"],
            "unusual_windows": res["total_unusual_windows"],
            "analysis_time_sec": res["analysis_time_sec"],
            "time_per_min_video_sec": res["time_per_minute_video_sec"],
            "group_clips_count": clips_cnt,
            "key_frames_count": keys_cnt,
            "artifacts_verified": has_tl and has_sum and has_unusual,
        })
        print(f"  -> Done in {res['analysis_time_sec']:.2f}s ({res['time_per_minute_video_sec']:.2f}s/min). Artifacts OK: {has_tl and has_sum and has_unusual}")

    df_res = pd.DataFrame(results)
    out_csv = ROOT / "data" / "stage8_upload_validation.csv"
    df_res.to_csv(out_csv, index=False)

    print("\n" + "=" * 80)
    print("VALIDATION SUMMARY (HELD-OUT TEST SPLIT):")
    print("=" * 80)
    print(df_res[["video_id", "filename", "duration_sec", "total_windows", "unusual_windows", "analysis_time_sec", "time_per_min_video_sec", "group_clips_count"]].to_string(index=False))

    mean_speed = df_res["time_per_min_video_sec"].mean()
    median_speed = df_res["time_per_min_video_sec"].median()
    print(f"\nAverage processing speed: {mean_speed:.2f}s per minute of video (Median: {median_speed:.2f}s/min)")


if __name__ == "__main__":
    validate_test_videos()
