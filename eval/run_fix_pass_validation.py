"""
eval/run_fix_pass_validation.py
===============================
Validation script for FIX PASS requirements:
1. 5 minutes of Normal surveillance footage (count alerts).
2. 3 annotated anomaly surveillance videos (count alerts that overlap the annotated ground truth event).
"""

import json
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
OUTPUTS_DIR = ROOT / "outputs"

from eval.stage4e_threshold_scan import extract_window_motions_fast, evaluate_threshold

def run_validation():
    manifest = pd.read_csv(DATA_DIR / "manifest.csv")
    manifest["fn"] = manifest["path"].apply(lambda p: pathlib.Path(p).name)

    print("=" * 75)
    print("FIX PASS VALIDATION REPORT: LIVE MOTION-ENERGY BASELINE ALERTS")
    print("=" * 75)
    print("Alert Rule: 8s window motion energy vs. rolling 10-minute baseline")
    print("Parameters: 2-minute warm-up (no alerts), z >= 2.5 for 2 consecutive windows, 60s cooldown.")
    print("=" * 75)

    # ---------------------------------------------------------
    # PART 1: 5 MINUTES OF NORMAL VIDEO
    # ---------------------------------------------------------
    norm_row = manifest[manifest["video_id"] == "v00223"].iloc[0]
    norm_path = norm_row["path"]
    norm_fn = norm_row["fn"]
    print(f"\n[PART 1] Running 5 minutes of Normal Video: {norm_row['video_id']} ({norm_fn})")
    
    times, motions = extract_window_motions_fast(norm_path, win_sec=8.0, stride_sec=4.0, sample_fps=5)
    # Truncate strictly to first 5 minutes (300 seconds)
    times_5m = [t for t, m in zip(times, motions) if t <= 300.0]
    motions_5m = [m for t, m in zip(times, motions) if t <= 300.0]
    
    normal_alerts = evaluate_threshold(
        times=times_5m,
        motions=motions_5m,
        threshold=2.5,
        warmup_sec=120.0,
        baseline_sec=600.0,
        cooldown_sec=60.0,
    )
    
    print(f"  Total Duration Analyzed : 300.0s (5.00 minutes)")
    print(f"  Windows Evaluated       : {len(motions_5m)}")
    print(f"  Warm-up Period          : 120.0s (windows 1-{int(120/4)} baseline calibrating)")
    print(f"  Active Monitoring Period: 180.0s (3.00 minutes)")
    print(f"  Alerts Triggered        : {len(normal_alerts)}")
    if normal_alerts:
        for a in normal_alerts:
            print(f"    - Alert at {a['time']:.1f}s: z={a['z']:.2f}, motion={a['m']:.3f}, μ={a['mu']:.3f}, σ={a['sigma']:.3f}")
    else:
        print("  -> Clean result: 0 false alerts on 5 minutes of Normal surveillance footage.")

    # ---------------------------------------------------------
    # PART 2: 3 ANNOTATED ANOMALY VIDEOS
    # ---------------------------------------------------------
    print("\n" + "=" * 75)
    print("[PART 2] Running 3 Annotated Anomaly Videos")
    print("=" * 75)

    anomaly_targets = [
        {
            "video_id": "v00088",
            "category": "Arrest",
            "filename": "Arrest039_x264.mp4",
            "event_intervals": [(9150 / 30.0, 11760 / 30.0)], # 305.0s to 392.0s
            "frames_desc": "Frames 9150 - 11760 (305.0s - 392.0s)",
        },
        {
            "video_id": "v00105",
            "category": "Arson",
            "filename": "Arson007_x264.mp4",
            "event_intervals": [(2250 / 30.0, 5700 / 30.0)], # 75.0s to 190.0s
            "frames_desc": "Frames 2250 - 5700 (75.0s - 190.0s)",
        },
        {
            "video_id": "v00159",
            "category": "Assault",
            "filename": "Assault010_x264.mp4",
            "event_intervals": [(11330 / 30.0, 11680 / 30.0), (12260 / 30.0, 12930 / 30.0)], # 377.7-389.3s & 408.7-431.0s
            "frames_desc": "Frames 11330-11680 (377.7-389.3s) & 12260-12930 (408.7-431.0s)",
        },
    ]

    anomaly_summary = []

    for item in anomaly_targets:
        vid = item["video_id"]
        row = manifest[manifest["video_id"] == vid].iloc[0]
        v_path = row["path"]
        intervals = item["event_intervals"]

        times_v, motions_v = extract_window_motions_fast(v_path, win_sec=8.0, stride_sec=4.0, sample_fps=5)
        total_dur = times_v[-1] if times_v else 0.0

        alerts = evaluate_threshold(
            times=times_v,
            motions=motions_v,
            threshold=2.5,
            warmup_sec=120.0,
            baseline_sec=600.0,
            cooldown_sec=60.0,
        )

        overlapping_alerts = 0
        alert_details = []

        for a in alerts:
            # Alert window covers [time - 8.0s, time]; clip capture covers [time - 10.0s, time + 10.0s]
            w_start = a["time"] - 8.0
            w_end = a["time"]
            clip_start = max(0.0, a["time"] - 10.0)
            clip_end = a["time"] + 10.0

            # Overlap check against annotated event
            overlaps = any(max(clip_start, iv_s) < min(clip_end, iv_e) for iv_s, iv_e in intervals)
            if overlaps:
                overlapping_alerts += 1

            alert_details.append({
                "time_sec": a["time"],
                "window": f"{w_start:.1f}s - {w_end:.1f}s",
                "clip_range": f"{clip_start:.1f}s - {clip_end:.1f}s",
                "z_score": round(a["z"], 2),
                "motion_energy": round(a["m"], 3),
                "overlaps_annotated_event": overlaps,
            })

        print(f"\n--- [{item['category']}] {vid} ({item['filename']}) ---")
        print(f"  Duration           : {total_dur:.1f}s ({total_dur/60.0:.2f} min)")
        print(f"  Annotated Interval : {item['frames_desc']}")
        print(f"  Total Alerts       : {len(alerts)}")
        print(f"  Overlapping Alerts : {overlapping_alerts}")
        for ad in alert_details:
            tag = "[OVERLAPS EVENT]" if ad["overlaps_annotated_event"] else "[Outside Event]"
            print(f"    * Alert at t={ad['time_sec']:.1f}s (window: {ad['window']}, z={ad['z_score']:.2f}) -> {tag}")

        anomaly_summary.append({
            "video_id": vid,
            "filename": item["filename"],
            "category": item["category"],
            "duration_sec": total_dur,
            "annotated_intervals": item["frames_desc"],
            "total_alerts": len(alerts),
            "overlapping_alerts": overlapping_alerts,
            "alert_details": alert_details,
        })

    # Save validation results
    validation_output = {
        "normal_validation": {
            "video_id": "v00223",
            "filename": norm_fn,
            "duration_analyzed_sec": 300.0,
            "alerts_count": len(normal_alerts),
        },
        "anomaly_validation": anomaly_summary,
    }

    out_file = DATA_DIR / "fix_pass_validation_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(validation_output, f, indent=2)
    print(f"\nSaved validation report to: {out_file}")

if __name__ == "__main__":
    run_validation()
