"""
eval/stage4e_threshold_scan.py
==============================
Stage 4e: Motion Energy Rolling Baseline Evaluation on Normal Footage.
Finds the motion energy z-score threshold giving an acceptable false-alert rate on Normal surveillance videos.
"""

import pathlib
import sys
import time
import cv2
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

def extract_window_motions_fast(video_path: str, win_sec: float = 8.0, stride_sec: float = 4.0, sample_fps: int = 5):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], []
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur_sec = total_frames / native_fps
    
    step = max(1, int(round(native_fps / sample_fps)))
    
    # Read frames at sample_fps
    sampled_frames = [] # list of (time_sec, 90x160 float32 gray)
    frame_idx = 0
    while True:
        if frame_idx % step == 0:
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sm = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
            sampled_frames.append((frame_idx / native_fps, sm.astype(np.float32)))
        else:
            ret = cap.grab()
            if not ret:
                break
        frame_idx += 1
    cap.release()
    
    n_win = max(0, int((dur_sec - win_sec) // stride_sec + 1))
    times = []
    motions = []
    
    for w in range(n_win):
        t_start = w * stride_sec
        t_end = t_start + win_sec
        w_frames = [f for t, f in sampled_frames if t_start <= t <= t_end]
        if len(w_frames) >= 2:
            diffs = [np.mean(np.abs(w_frames[i + 1] - w_frames[i])) for i in range(len(w_frames) - 1)]
            m = float(np.mean(diffs))
        else:
            m = 0.0
        times.append(t_end)
        motions.append(m)
        
    return times, motions

def evaluate_threshold(times, motions, threshold, warmup_sec=120.0, baseline_sec=600.0, cooldown_sec=60.0):
    history = [] # list of (t, m)
    consecutive = 0
    cooldown_until = 0.0
    alerts = []
    
    for t, m in zip(times, motions):
        history.append((t, m))
        # Keep last baseline_sec
        history = [(ht, hm) for ht, hm in history if ht >= t - baseline_sec]
        
        # In warmup?
        if t < warmup_sec:
            continue
            
        vals = [hm for ht, hm in history]
        mu = float(np.mean(vals))
        sigma = float(np.std(vals))
        z = (m - mu) / (sigma + 1e-6) if sigma > 1e-4 else 0.0
        
        if z >= threshold:
            consecutive += 1
        else:
            consecutive = 0
            
        if consecutive >= 2:
            if t >= cooldown_until:
                alerts.append({"time": t, "z": z, "m": m, "mu": mu, "sigma": sigma})
                cooldown_until = t + cooldown_sec
                consecutive = 0
                
    return alerts

def main():
    manifest = pd.read_csv(DATA_DIR / "manifest.csv")
    test_normal = manifest[(manifest["label"] == "Normal") & (manifest["split"] == "test")].copy()
    test_normal["dur"] = test_normal["total_frames"] / test_normal["fps"]
    long_test = test_normal[test_normal["dur"] >= 120].sort_values("dur", ascending=False).reset_index(drop=True)
    
    print(f"Loaded {len(long_test)} long test Normal videos (>= 120s). Total duration: {long_test['dur'].sum():.1f}s ({long_test['dur'].sum()/60.0:.2f} mins)", flush=True)
    
    video_motion_cache = {}
    for idx, row in long_test.iterrows():
        vid = row["video_id"]
        path = row["path"]
        t0 = time.time()
        print(f"[{idx+1}/{len(long_test)}] Extracting motions for {vid} ({row['dur']:.1f}s)...", end=" ", flush=True)
        times, motions = extract_window_motions_fast(path)
        video_motion_cache[vid] = (times, motions, row["dur"])
        print(f"done ({len(motions)} windows in {time.time()-t0:.2f}s)", flush=True)
        
    thresholds = [1.5, 2.0, 2.5, 3.0, 3.5]
    print("\n--- RESULTS ACROSS THRESHOLDS ---", flush=True)
    print(f"{'Threshold (z)':<15} {'Total Alerts':<15} {'Total Mins':<15} {'Alerts/Hour':<15} {'Alerts/Min':<15}", flush=True)
    
    total_minutes = sum(dur / 60.0 for _, _, dur in video_motion_cache.values())
    # Subtract 2 min warmup from active monitoring duration per video
    active_minutes = sum(max(0.0, (dur - 120.0) / 60.0) for _, _, dur in video_motion_cache.values())
    
    results = []
    for th in thresholds:
        th_alerts = 0
        for vid, (times, motions, dur) in video_motion_cache.items():
            alerts = evaluate_threshold(times, motions, th)
            th_alerts += len(alerts)
        alerts_per_hr = (th_alerts / active_minutes) * 60.0 if active_minutes > 0 else 0.0
        alerts_per_min = th_alerts / active_minutes if active_minutes > 0 else 0.0
        print(f"z >= {th:<10.1f} {th_alerts:<15} {active_minutes:<15.2f} {alerts_per_hr:<15.2f} {alerts_per_min:<15.4f}", flush=True)
        results.append({
            "threshold": th,
            "total_alerts": th_alerts,
            "active_minutes": active_minutes,
            "alerts_per_hour": alerts_per_hr,
            "alerts_per_min": alerts_per_min,
        })
        
    df_res = pd.DataFrame(results)
    df_res.to_csv(DATA_DIR / "stage4e_normal_thresholds.csv", index=False)
    print(f"\nSaved results to {DATA_DIR / 'stage4e_normal_thresholds.csv'}", flush=True)

if __name__ == "__main__":
    main()

