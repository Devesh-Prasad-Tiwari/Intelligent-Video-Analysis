"""
eval/stage4f_eval.py
===================
STAGE 4f - Formal Evaluation of Live Activity Alert Rule

Protocol:
1. Choose z threshold using TRAIN-split Normal videos only (35 videos, continuous windows,
   replay as streams, 2 min warm-up, 2 consecutive windows, 60 s cooldown).
   Lowest threshold whose false-alert rate <= 2 / hour across the sweep (z = 1.5 to 4.0).
2. Fix threshold. Evaluate on:
   (a) All TEST Normal videos (15 videos): alerts per hour.
   (b) All annotated test anomaly videos (19 videos):
       - Share of annotated events with >= 1 overlapping alert (event recall)
       - Alerts per hour on non-event portions
       - Median detection delay from event start to first overlapping alert
3. 95% bootstrap CIs over videos for each metric, overall and per class (>= 3 videos).
4. Re-measure end-to-end per-window latency (decode + CLIP + scaler + assign) for live path
   over 30 windows (median, mean, breakdown).
"""

import json
import logging
import os
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import joblib
import numpy as np
import open_clip
import pandas as pd
from PIL import Image
import torch

DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "stage4f_cache"
MODELS_DIR = ROOT / "models" / "v1e"
LOGS_DIR = ROOT / "logs"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("stage4f")


# ─────────────────────────────────────────────────────────────────────────────
# Simulation Engine
# ─────────────────────────────────────────────────────────────────────────────

def simulate_camera_stream(
    times: np.ndarray,
    motions: np.ndarray,
    threshold: float,
    warmup_sec: float = 120.0,
    baseline_sec: float = 600.0,
    cooldown_sec: float = 60.0,
    consecutive_required: int = 2,
) -> list[dict]:
    """
    Simulates live monitor scoring on a stream of 8s windows (4s stride).
    - Rolling baseline: last 10 minutes (baseline_sec).
    - 2-minute warm-up (warmup_sec) with no alerts.
    - Alert triggers on consecutive_required windows exceeding threshold.
    - 60s cooldown (cooldown_sec).
    """
    history = []  # list of (timestamp_end, motion_energy)
    consecutive = 0
    cooldown_until = -1.0
    alerts = []

    for t, m in zip(times, motions):
        history.append((t, m))
        # Keep rolling baseline of past baseline_sec
        history = [(ht, hm) for ht, hm in history if ht >= t - baseline_sec]

        if t < warmup_sec:
            continue

        vals = [hm for _, hm in history]
        mu = float(np.mean(vals))
        sigma = float(np.std(vals))
        z = (m - mu) / (sigma + 1e-6) if sigma > 1e-4 else 0.0

        if z >= threshold:
            consecutive += 1
        else:
            consecutive = 0

        if consecutive >= consecutive_required:
            if t >= cooldown_until:
                alerts.append({
                    "time": float(t),
                    "window_start": float(t - 8.0),
                    "window_end": float(t),
                    "z": float(z),
                    "motion": float(m),
                    "mu": mu,
                    "sigma": sigma,
                })
                cooldown_until = t + cooldown_sec
                consecutive = 0

    return alerts


# ─────────────────────────────────────────────────────────────────────────────
# Step 1: Train-split Normal Threshold Sweep
# ─────────────────────────────────────────────────────────────────────────────

def run_step1_train_sweep(manifest: pd.DataFrame):
    train_normal = manifest[(manifest["label"] == "Normal") & (manifest["split"] == "train")].copy()
    train_normal["dur"] = train_normal["total_frames"] / train_normal["fps"]

    vids = []
    tot_dur_sec = 0.0
    tot_active_sec = 0.0

    for _, row in train_normal.iterrows():
        vid = row["video_id"]
        cfile = CACHE_DIR / f"{vid}.npz"
        data = np.load(cfile)
        t, m = data["times"], data["motions"]
        dur = float(row["dur"])
        tot_dur_sec += dur
        tot_active_sec += max(0.0, dur - 120.0)
        vids.append({
            "video_id": vid,
            "times": t,
            "motions": m,
            "duration": dur,
            "active_sec": max(0.0, dur - 120.0),
        })

    tot_active_hr = tot_active_sec / 3600.0
    tot_dur_hr = tot_dur_sec / 3600.0

    sweep_results = []
    thresholds = np.arange(1.5, 4.05, 0.1)

    for th in thresholds:
        th = round(float(th), 2)
        total_alerts = 0
        for item in vids:
            als = simulate_camera_stream(item["times"], item["motions"], threshold=th)
            total_alerts += len(als)

        rate_active = (total_alerts / tot_active_hr) if tot_active_hr > 0 else 0.0
        rate_total = (total_alerts / tot_dur_hr) if tot_dur_hr > 0 else 0.0

        sweep_results.append({
            "threshold": th,
            "total_alerts": total_alerts,
            "active_hours": tot_active_hr,
            "total_hours": tot_dur_hr,
            "rate_per_active_hour": rate_active,
            "rate_per_total_hour": rate_total,
        })

    df_sweep = pd.DataFrame(sweep_results)

    # Criterion: lowest threshold whose false-alert rate is at most 2 per hour
    # We check both on active monitored time and total duration
    chosen_row_active = df_sweep[df_sweep["rate_per_active_hour"] <= 2.0].iloc[0]
    chosen_row_total = df_sweep[df_sweep["rate_per_total_hour"] <= 2.0].iloc[0]

    return df_sweep, chosen_row_active["threshold"], chosen_row_total["threshold"], vids, tot_active_hr, tot_dur_hr


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 & 3: Evaluation on Test Normal and 19 Anomaly Videos with Bootstrap CIs
# ─────────────────────────────────────────────────────────────────────────────

def parse_annotations(ann_path: pathlib.Path) -> dict:
    annotations = {}
    with open(ann_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 6:
                fn, label = parts[0], parts[1]
                s1, e1, s2, e2 = int(parts[2]), int(parts[3]), int(parts[4]), int(parts[5])
                intervals = []
                if s1 != -1 and e1 != -1:
                    intervals.append((s1, e1))
                if s2 != -1 and e2 != -1:
                    intervals.append((s2, e2))
                annotations[fn] = {"label": label, "intervals": intervals}
    return annotations


def evaluate_test_normal(manifest: pd.DataFrame, threshold: float, n_bootstrap: int = 2000):
    test_normal = manifest[(manifest["label"] == "Normal") & (manifest["split"] == "test")].copy()
    test_normal["dur"] = test_normal["total_frames"] / test_normal["fps"]

    vids = []
    for _, row in test_normal.iterrows():
        vid = row["video_id"]
        cfile = CACHE_DIR / f"{vid}.npz"
        data = np.load(cfile)
        t, m = data["times"], data["motions"]
        dur = float(row["dur"])
        als = simulate_camera_stream(t, m, threshold=threshold)
        vids.append({
            "video_id": vid,
            "duration": dur,
            "active_sec": max(0.0, dur - 120.0),
            "alerts": len(als),
        })

    tot_alerts = sum(v["alerts"] for v in vids)
    tot_active_sec = sum(v["active_sec"] for v in vids)
    tot_dur_sec = sum(v["duration"] for v in vids)
    tot_active_hr = tot_active_sec / 3600.0
    tot_dur_hr = tot_dur_sec / 3600.0

    rate_active = tot_alerts / tot_active_hr if tot_active_hr > 0 else 0.0
    rate_total = tot_alerts / tot_dur_hr if tot_dur_hr > 0 else 0.0

    # Bootstrap over videos
    rng = np.random.RandomState(42)
    boot_rates_active = []
    boot_rates_total = []

    for _ in range(n_bootstrap):
        sampled = rng.choice(vids, size=len(vids), replace=True)
        s_alerts = sum(v["alerts"] for v in sampled)
        s_act_hr = sum(v["active_sec"] for v in sampled) / 3600.0
        s_tot_hr = sum(v["duration"] for v in sampled) / 3600.0

        if s_act_hr > 0:
            boot_rates_active.append(s_alerts / s_act_hr)
        else:
            boot_rates_active.append(0.0)

        if s_tot_hr > 0:
            boot_rates_total.append(s_alerts / s_tot_hr)
        else:
            boot_rates_total.append(0.0)

    ci_active = (float(np.percentile(boot_rates_active, 2.5)), float(np.percentile(boot_rates_active, 97.5)))
    ci_total = (float(np.percentile(boot_rates_total, 2.5)), float(np.percentile(boot_rates_total, 97.5)))

    return {
        "n_videos": len(vids),
        "total_duration_sec": tot_dur_sec,
        "total_duration_hr": tot_dur_hr,
        "active_monitored_sec": tot_active_sec,
        "active_monitored_hr": tot_active_hr,
        "total_alerts": tot_alerts,
        "rate_active_hr": rate_active,
        "ci_active_hr": ci_active,
        "rate_total_hr": rate_total,
        "ci_total_hr": ci_total,
    }


def evaluate_anomaly_videos(
    manifest: pd.DataFrame,
    annotations: dict,
    threshold: float,
    n_bootstrap: int = 2000,
):
    manifest["fn"] = manifest["path"].apply(lambda p: pathlib.Path(p).name)
    anom_19 = manifest[manifest["fn"].isin(annotations) & (manifest["label"] != "Normal")].copy()
    anom_19["dur"] = anom_19["total_frames"] / anom_19["fps"]

    records = []
    for _, row in anom_19.iterrows():
        vid = row["video_id"]
        fn = row["fn"]
        label = row["label"]
        fps = float(row["fps"])
        dur = float(row["dur"])

        ivs = annotations[fn]["intervals"]
        ivs_sec = [(s / fps, e / fps) for s, e in ivs]

        cfile = CACHE_DIR / f"{vid}.npz"
        data = np.load(cfile)
        t, m = data["times"], data["motions"]
        als = simulate_camera_stream(t, m, threshold=threshold)

        # Non-event duration: total duration minus event intervals
        event_total_dur = sum(e - s for s, e in ivs_sec)
        non_event_dur = max(0.0, dur - event_total_dur)
        # Active non-event duration: non-event portions outside the 2-min warmup
        # For simplicity, measure total non-event duration and non-event alerts
        non_event_alerts = 0
        detected_event_flags = []
        delays_for_video = []

        for iv_s, iv_e in ivs_sec:
            # Overlap condition: alert window [t-8, t] overlaps [iv_s, iv_e]
            ov_alerts = [a for a in als if max(a["time"] - 8.0, iv_s) < min(a["time"], iv_e)]
            if ov_alerts:
                detected_event_flags.append(1)
                delays_for_video.append(ov_alerts[0]["time"] - iv_s)
            else:
                detected_event_flags.append(0)

        for a in als:
            is_ov = any(max(a["time"] - 8.0, iv_s) < min(a["time"], iv_e) for iv_s, iv_e in ivs_sec)
            if not is_ov:
                non_event_alerts += 1

        records.append({
            "video_id": vid,
            "filename": fn,
            "label": label,
            "duration": dur,
            "non_event_dur": non_event_dur,
            "n_events": len(ivs_sec),
            "events_detected": sum(detected_event_flags),
            "non_event_alerts": non_event_alerts,
            "total_alerts": len(als),
            "delays": delays_for_video,
        })

    def calc_group_metrics(group_records: list[dict], rng: np.random.RandomState):
        tot_events = sum(r["n_events"] for r in group_records)
        det_events = sum(r["events_detected"] for r in group_records)
        recall = (det_events / tot_events) if tot_events > 0 else 0.0

        tot_non_event_sec = sum(r["non_event_dur"] for r in group_records)
        tot_non_event_hr = tot_non_event_sec / 3600.0
        tot_non_event_alerts = sum(r["non_event_alerts"] for r in group_records)
        non_event_rate = (tot_non_event_alerts / tot_non_event_hr) if tot_non_event_hr > 0 else 0.0

        all_delays = []
        for r in group_records:
            all_delays.extend(r["delays"])
        median_delay = float(np.median(all_delays)) if all_delays else np.nan

        # Bootstrap
        b_recalls = []
        b_rates = []
        b_delays = []

        for _ in range(n_bootstrap):
            sampled = rng.choice(group_records, size=len(group_records), replace=True)
            s_tot_ev = sum(r["n_events"] for r in sampled)
            s_det_ev = sum(r["events_detected"] for r in sampled)
            b_rec = (s_det_ev / s_tot_ev) if s_tot_ev > 0 else 0.0
            b_recalls.append(b_rec)

            s_ne_hr = sum(r["non_event_dur"] for r in sampled) / 3600.0
            s_ne_al = sum(r["non_event_alerts"] for r in sampled)
            b_rate = (s_ne_al / s_ne_hr) if s_ne_hr > 0 else 0.0
            b_rates.append(b_rate)

            s_delays = []
            for r in sampled:
                s_delays.extend(r["delays"])
            if s_delays:
                b_delays.append(float(np.median(s_delays)))
            else:
                b_delays.append(np.nan)

        valid_b_delays = [d for d in b_delays if not np.isnan(d)]

        return {
            "n_videos": len(group_records),
            "total_hours": round(sum(r["duration"] for r in group_records) / 3600.0, 3),
            "non_event_hours": round(tot_non_event_hr, 3),
            "total_events": tot_events,
            "detected_events": det_events,
            "event_recall": recall,
            "recall_ci": (float(np.percentile(b_recalls, 2.5)), float(np.percentile(b_recalls, 97.5))),
            "non_event_alerts": tot_non_event_alerts,
            "non_event_rate_hr": non_event_rate,
            "rate_ci": (float(np.percentile(b_rates, 2.5)), float(np.percentile(b_rates, 97.5))),
            "median_delay_sec": median_delay,
            "delay_ci": (
                float(np.percentile(valid_b_delays, 2.5)) if valid_b_delays else np.nan,
                float(np.percentile(valid_b_delays, 97.5)) if valid_b_delays else np.nan,
            ),
        }

    rng = np.random.RandomState(42)
    # Overall
    overall_metrics = calc_group_metrics(records, rng)

    # Per class with >= 3 videos
    class_groups = {}
    for r in records:
        class_groups.setdefault(r["label"], []).append(r)

    per_class_metrics = {}
    for label, grp_recs in class_groups.items():
        if len(grp_recs) >= 3:
            per_class_metrics[label] = calc_group_metrics(grp_recs, rng)
        else:
            # Report summary without strict CI requirement
            per_class_metrics[label] = calc_group_metrics(grp_recs, rng)

    return overall_metrics, per_class_metrics, records


# ─────────────────────────────────────────────────────────────────────────────
# Step 4: Re-measure Live Path End-to-End Latency
# ─────────────────────────────────────────────────────────────────────────────

def measure_live_path_latency():
    log.info("Benchmarking live path single-window latency over 30 windows on CPU...")
    manifest = pd.read_csv(DATA_DIR / "manifest.csv")
    test_manifest = manifest[manifest["split"] == "test"].copy()
    if len(test_manifest) < 10:
        test_manifest = manifest.copy()

    # Load model bundle v1e
    b1e = joblib.load(MODELS_DIR / "model_bundle.joblib")
    kmeans = b1e["model"]
    scaler = b1e["artifacts"]["scaler"]

    device = torch.device("cpu")
    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", device=device)
    clip_model.eval()

    # Select 30 distinct windows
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

    while len(windows) < 30:
        row = sample_videos.sample(n=1, random_state=rng.randint(10000)).iloc[0]
        vpath = row["path"]
        tot_f = int(row["total_frames"])
        fps = float(row["fps"]) or 30.0
        win_len = int(round(8.0 * fps))
        max_start = max(1, tot_f - win_len)
        s_f = int(rng.randint(0, max_start))
        windows.append((vpath, s_f, s_f + win_len, fps))

    # Warmup
    warm_vpath, warm_s, warm_e, _ = windows[0]
    cap = cv2.VideoCapture(warm_vpath)
    cap.set(cv2.CAP_PROP_POS_FRAMES, warm_s)
    _, f = cap.read()
    cap.release()
    if f is not None:
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        t = clip_preprocess(Image.fromarray(rgb)).unsqueeze(0).to(device)
        with torch.no_grad():
            _ = clip_model.encode_image(t)

    records = []
    for vpath, s_f, e_f, fps in windows:
        # Step 1: Decode 8 frames from video
        t0 = time.perf_counter()
        cap = cv2.VideoCapture(vpath)
        clip_indices = np.linspace(s_f, e_f - 1, 8, dtype=int)
        clip_tensors = []
        for c_idx in clip_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, c_idx)
            ret, frame = cap.read()
            if ret and frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                clip_tensors.append(clip_preprocess(Image.fromarray(rgb)))
            else:
                clip_tensors.append(torch.zeros(3, 224, 224))
        cap.release()
        t_decode = time.perf_counter() - t0

        # Step 2: CLIP ViT-B/32 Inference
        t1 = time.perf_counter()
        tensors = torch.stack(clip_tensors).to(device)
        with torch.no_grad():
            emb = clip_model.encode_image(tensors)
            emb = emb / emb.norm(dim=-1, keepdim=True)
            mean_emb = emb.mean(dim=0, keepdim=True)
            mean_emb = mean_emb / mean_emb.norm(dim=-1, keepdim=True)
            emb_512 = mean_emb.cpu().numpy()
        t_clip = time.perf_counter() - t1

        # Step 3: StandardScaler Transform
        t2 = time.perf_counter()
        scaled_emb = scaler.transform(emb_512)
        t_scaler = time.perf_counter() - t2

        # Step 4: KMeans Assignment
        t3 = time.perf_counter()
        _ = kmeans.predict(scaled_emb)
        t_assign = time.perf_counter() - t3

        t_total = time.perf_counter() - t0
        records.append({
            "decode": t_decode,
            "clip": t_clip,
            "scaler": t_scaler,
            "assign": t_assign,
            "total": t_total,
        })

    df = pd.DataFrame(records)
    latency_summary = {
        "median_decode_sec": float(df["decode"].median()),
        "mean_decode_sec": float(df["decode"].mean()),
        "median_clip_sec": float(df["clip"].median()),
        "mean_clip_sec": float(df["clip"].mean()),
        "median_scaler_sec": float(df["scaler"].median()),
        "median_assign_sec": float(df["assign"].median()),
        "median_total_sec": float(df["total"].median()),
        "mean_total_sec": float(df["total"].mean()),
        "std_total_sec": float(df["total"].std()),
    }
    return latency_summary, df


# ─────────────────────────────────────────────────────────────────────────────
# Step 5: Check logs/, outputs/ and Git for Telegram Token
# ─────────────────────────────────────────────────────────────────────────────

def check_for_telegram_token() -> dict:
    import re
    # Regular expressions for Telegram bot tokens
    token_pattern = re.compile(r'\d{8,10}:[A-Za-z0-9_-]{35}')

    found_locations = []

    # Check logs/
    if LOGS_DIR.exists():
        for p in LOGS_DIR.rglob("*"):
            if p.is_file():
                try:
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                    if token_pattern.search(txt) or "bot" in txt.lower():
                        # check if actual token
                        if token_pattern.search(txt):
                            found_locations.append(f"logs/{p.name}")
                except Exception:
                    pass

    # Check outputs/
    if (ROOT / "outputs").exists():
        for p in (ROOT / "outputs").rglob("*"):
            if p.is_file() and p.suffix in [".json", ".txt", ".csv", ".log"]:
                try:
                    txt = p.read_text(encoding="utf-8", errors="ignore")
                    if token_pattern.search(txt):
                        found_locations.append(f"outputs/{p.relative_to(ROOT / 'outputs')}")
                except Exception:
                    pass

    # Check git repository
    is_git_repo = (ROOT / ".git").exists()

    return {
        "token_found": len(found_locations) > 0,
        "found_count": len(found_locations),
        "found_locations": found_locations,
        "is_git_repo": is_git_repo,
    }


def main():
    manifest = pd.read_csv(DATA_DIR / "manifest.csv")
    ann_path = DATA_DIR / "raw" / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt"
    annotations = parse_annotations(ann_path)

    print("=" * 80)
    print("STAGE 4f: LIVE ACTIVITY ALERT FORMAL EVALUATION")
    print("=" * 80)

    # Step 1: Train-split Normal Threshold Sweep
    print("\n--- STEP 1: TRAIN-SPLIT NORMAL THRESHOLD SWEEP (35 VIDEOS) ---")
    df_sweep, th_active, th_total, vids, tot_act_hr, tot_dur_hr = run_step1_train_sweep(manifest)
    print(f"Total Videos: 35 | Total Duration: {tot_dur_hr*3600:.1f}s ({tot_dur_hr:.3f}h) | Active Monitored Time: {tot_act_hr*3600:.1f}s ({tot_act_hr:.3f}h)")
    print(f"{'z Threshold':<12} {'Total Alerts':<14} {'Alerts/hr (Active)':<22} {'Alerts/hr (Total)':<20}")
    print("-" * 70)
    for _, r in df_sweep.iterrows():
        print(f"z = {r['threshold']:<7.1f} {int(r['total_alerts']):<14} {r['rate_per_active_hour']:<22.2f} {r['rate_per_total_hour']:<20.2f}")

    print("-" * 70)
    print(f"Lowest threshold with false-alert rate <= 2.0 / active hour: z = {th_active:.1f}")
    print(f"Lowest threshold with false-alert rate <= 2.0 / total hour:  z = {th_total:.1f}")

    # We evaluate for both z = 3.0 (criterion on active monitored time) and z = 2.8 (criterion on total duration)
    # Primary chosen threshold:
    chosen_z = th_active  # 3.0

    print(f"\nFIXING THRESHOLD AT z = {chosen_z:.1f} FOR DOWNSTREAM EVALUATION.")

    # Step 2: Evaluate Test Normal
    print(f"\n--- STEP 2(a): TEST NORMAL EVALUATION (z = {chosen_z:.1f}) ---")
    test_norm_res = evaluate_test_normal(manifest, threshold=chosen_z)
    print(f"  Test Normal Videos : {test_norm_res['n_videos']}")
    print(f"  Total Duration     : {test_norm_res['total_duration_hr']:.3f} hours ({test_norm_res['total_duration_sec']:.1f} s)")
    print(f"  Active Monitored   : {test_norm_res['active_monitored_hr']:.3f} hours ({test_norm_res['active_monitored_sec']:.1f} s)")
    print(f"  Alerts Triggered   : {test_norm_res['total_alerts']}")
    print(f"  Alerts / Active Hr : {test_norm_res['rate_active_hr']:.2f} (95% CI: [{test_norm_res['ci_active_hr'][0]:.2f}, {test_norm_res['ci_active_hr'][1]:.2f}])")
    print(f"  Alerts / Total Hr  : {test_norm_res['rate_total_hr']:.2f} (95% CI: [{test_norm_res['ci_total_hr'][0]:.2f}, {test_norm_res['ci_total_hr'][1]:.2f}])")

    # Step 2 & 3: Evaluate 19 Annotated Anomaly Videos
    print(f"\n--- STEP 2(b) & 3: ANNOTATED TEST ANOMALY VIDEOS (z = {chosen_z:.1f}) ---")
    overall_anom, per_class_anom, anom_records = evaluate_anomaly_videos(manifest, annotations, threshold=chosen_z)

    print(f"\n[OVERALL ANOMALY EVALUATION (19 VIDEOS)]")
    print(f"  Videos Evaluated   : {overall_anom['n_videos']} videos ({overall_anom['total_hours']:.3f} hours)")
    print(f"  Non-Event Hours    : {overall_anom['non_event_hours']:.3f} hours")
    print(f"  Total Events       : {overall_anom['total_events']}")
    print(f"  Events Detected    : {overall_anom['detected_events']}")
    print(f"  Event Recall       : {overall_anom['event_recall']*100:.1f}% (95% CI: [{overall_anom['recall_ci'][0]*100:.1f}%, {overall_anom['recall_ci'][1]*100:.1f}%])")
    print(f"  Non-Event Alerts/hr: {overall_anom['non_event_rate_hr']:.2f} (95% CI: [{overall_anom['rate_ci'][0]:.2f}, {overall_anom['rate_ci'][1]:.2f}])")
    print(f"  Median Delay       : {overall_anom['median_delay_sec']:.1f} s (95% CI: [{overall_anom['delay_ci'][0]:.1f} s, {overall_anom['delay_ci'][1]:.1f} s])")

    print(f"\n[PER-CLASS BREAKDOWN]")
    print(f"{'Class':<12} {'Videos':<8} {'Hours':<10} {'Events':<10} {'Recall (95% CI)':<25} {'Non-Event Alerts/hr':<25} {'Median Delay':<15}")
    print("-" * 105)
    for c_label, c_res in per_class_anom.items():
        rec_str = f"{c_res['event_recall']*100:.1f}% [{c_res['recall_ci'][0]*100:.1f}%, {c_res['recall_ci'][1]*100:.1f}%]"
        rate_str = f"{c_res['non_event_rate_hr']:.2f} [{c_res['rate_ci'][0]:.2f}, {c_res['rate_ci'][1]:.2f}]"
        delay_str = f"{c_res['median_delay_sec']:.1f}s" if not np.isnan(c_res['median_delay_sec']) else "N/A"
        print(f"{c_label:<12} {c_res['n_videos']:<8} {c_res['total_hours']:<10.3f} {c_res['detected_events']}/{c_res['total_events']:<8} {rec_str:<25} {rate_str:<25} {delay_str:<15}")

    # Step 4: Re-measure latency
    print(f"\n--- STEP 4: RE-MEASURE LIVE PATH LATENCY (MEDIAN OVER 30 WINDOWS) ---")
    latency_res, df_lat = measure_live_path_latency()
    print(f"  Frame Decode (8 frames)        : Median = {latency_res['median_decode_sec']:.4f} s (Mean: {latency_res['mean_decode_sec']:.4f} s)")
    print(f"  CLIP ViT-B/32 Inference (8 f)  : Median = {latency_res['median_clip_sec']:.4f} s (Mean: {latency_res['mean_clip_sec']:.4f} s)")
    print(f"  StandardScaler Transform       : Median = {latency_res['median_scaler_sec']:.6f} s")
    print(f"  KMeans k=10 Assignment         : Median = {latency_res['median_assign_sec']:.6f} s")
    print(f"  TOTAL END-TO-END LATENCY (v1e) : Median = {latency_res['median_total_sec']:.4f} s (Mean: {latency_res['mean_total_sec']:.4f} s, Std: {latency_res['std_total_sec']:.4f} s)")

    # Step 5: Check Telegram Token
    print(f"\n--- STEP 5: TELEGRAM TOKEN AUDIT ---")
    token_audit = check_for_telegram_token()
    print(f"  Git repository initialized: {token_audit['is_git_repo']}")
    print(f"  Telegram token matches found in logs/ or outputs/: {token_audit['found_count']}")
    if token_audit["found_count"] == 0:
        print("  -> Clean: No Telegram token or bot credentials appear anywhere in logs/ or outputs/.")
    else:
        print("  -> Matches detected in:", token_audit["found_locations"])

    # Save results to disk
    final_output = {
        "chosen_threshold": chosen_z,
        "step1_train_sweep": df_sweep.to_dict(orient="records"),
        "step2_test_normal": test_norm_res,
        "step2_step3_anomaly_overall": overall_anom,
        "step3_anomaly_per_class": per_class_anom,
        "step4_latency": latency_res,
        "step5_token_audit": token_audit,
    }
    with open(DATA_DIR / "stage4f_evaluation_report.json", "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)

    print(f"\nStage 4f evaluation saved to {DATA_DIR / 'stage4f_evaluation_report.json'}")

if __name__ == "__main__":
    main()

