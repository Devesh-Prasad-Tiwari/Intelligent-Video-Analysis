"""
eval/stage4g_eval.py
===================
STAGE 4g - Live Activity Alert Control & Ratio Evaluation

Protocol:
1. Random-alert control: on 19 annotated anomaly videos, simulate alert times at the
   observed non-event alert rate (Poisson, 60s cooldown, 1000 runs) and report expected
   event recall with 95% interval vs observed 14.3%.
2. Report alert rate inside annotated events vs outside them (alerts/hour, bootstrap CI
   over videos) and their ratio.
3. Report one pooled false-alert rate per active hour: Normal videos plus non-event parts
   of anomaly videos, with bootstrap CI over videos.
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

import numpy as np
import pandas as pd
from eval.stage4f_eval import parse_annotations, simulate_camera_stream, CACHE_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("stage4g")


def run_stage4g():
    manifest = pd.read_csv(ROOT / "data" / "manifest.csv")
    ann_path = ROOT / "data" / "raw" / "Temporal_Anomaly_Annotation_for_Testing_Videos.txt"
    annotations = parse_annotations(ann_path)
    manifest["fn"] = manifest["path"].apply(lambda p: pathlib.Path(p).name)

    # 1. 19 Anomaly Videos Data
    anom_19 = manifest[manifest["fn"].isin(annotations) & (manifest["label"] != "Normal")].copy()
    anom_19["dur"] = anom_19["total_frames"] / anom_19["fps"]

    anom_records = []
    for _, row in anom_19.iterrows():
        vid = row["video_id"]
        fn = row["fn"]
        fps = row["fps"]
        dur = row["dur"]
        ivs = annotations[fn]["intervals"]
        ivs_sec = [(s / fps, e / fps) for s, e in ivs]

        cfile = CACHE_DIR / f"{vid}.npz"
        data = np.load(cfile)
        t, m = data["times"], data["motions"]
        als = simulate_camera_stream(t, m, threshold=3.0)

        ev_dur = sum(e - s for s, e in ivs_sec)
        ne_dur = max(0.0, dur - ev_dur)

        act_ev_dur = 0.0
        for s, e in ivs_sec:
            act_s = max(120.0, s)
            act_e = max(120.0, e)
            act_ev_dur += max(0.0, act_e - act_s)
        act_total_dur = max(0.0, dur - 120.0)
        act_ne_dur = max(0.0, act_total_dur - act_ev_dur)

        inside_alerts = 0
        outside_alerts = 0
        event_detected = [0] * len(ivs_sec)

        for a in als:
            a_t = a["time"]
            is_in = False
            for idx, (s, e) in enumerate(ivs_sec):
                if max(a_t - 8.0, s) < min(a_t, e):
                    is_in = True
                    event_detected[idx] = 1
            if is_in:
                inside_alerts += 1
            else:
                outside_alerts += 1

        anom_records.append({
            "video_id": vid,
            "fn": fn,
            "label": row["label"],
            "split": row["split"],
            "dur": dur,
            "event_dur": ev_dur,
            "non_event_dur": ne_dur,
            "active_total_dur": act_total_dur,
            "active_event_dur": act_ev_dur,
            "active_non_event_dur": act_ne_dur,
            "n_events": len(ivs_sec),
            "events_detected": sum(event_detected),
            "intervals": ivs_sec,
            "alerts_inside": inside_alerts,
            "alerts_outside": outside_alerts,
            "total_alerts": len(als),
        })

    # 2. Test Normal Videos (15)
    test_normal = manifest[(manifest["label"] == "Normal") & (manifest["split"] == "test")].copy()
    test_normal["dur"] = test_normal["total_frames"] / test_normal["fps"]
    test_norm_records = []
    for _, row in test_normal.iterrows():
        vid = row["video_id"]
        dur = float(row["dur"])
        cfile = CACHE_DIR / f"{vid}.npz"
        data = np.load(cfile)
        t, m = data["times"], data["motions"]
        als = simulate_camera_stream(t, m, threshold=3.0)
        test_norm_records.append({
            "video_id": vid,
            "fn": row["fn"],
            "label": "Normal",
            "split": "test",
            "dur": dur,
            "event_dur": 0.0,
            "non_event_dur": dur,
            "active_total_dur": max(0.0, dur - 120.0),
            "active_event_dur": 0.0,
            "active_non_event_dur": max(0.0, dur - 120.0),
            "alerts_inside": 0,
            "alerts_outside": len(als),
            "total_alerts": len(als),
        })

    # 3. Train Normal Videos (35)
    train_normal = manifest[(manifest["label"] == "Normal") & (manifest["split"] == "train")].copy()
    train_normal["dur"] = train_normal["total_frames"] / train_normal["fps"]
    train_norm_records = []
    for _, row in train_normal.iterrows():
        vid = row["video_id"]
        dur = float(row["dur"])
        cfile = CACHE_DIR / f"{vid}.npz"
        data = np.load(cfile)
        t, m = data["times"], data["motions"]
        als = simulate_camera_stream(t, m, threshold=3.0)
        train_norm_records.append({
            "video_id": vid,
            "fn": row["fn"],
            "label": "Normal",
            "split": "train",
            "dur": dur,
            "event_dur": 0.0,
            "non_event_dur": dur,
            "active_total_dur": max(0.0, dur - 120.0),
            "active_event_dur": 0.0,
            "active_non_event_dur": max(0.0, dur - 120.0),
            "alerts_inside": 0,
            "alerts_outside": len(als),
            "total_alerts": len(als),
        })

    # ─────────────────────────────────────────────────────────────────────────
    # Requirement 1: Random-Alert Control (Poisson Simulation, 1000 Runs)
    # ─────────────────────────────────────────────────────────────────────────
    total_events = sum(r["n_events"] for r in anom_records)
    obs_detected = sum(r["events_detected"] for r in anom_records)
    obs_recall = obs_detected / total_events  # 3/21 = 14.3%

    tot_ne_sec = sum(r["non_event_dur"] for r in anom_records)
    ne_rate_hr = (sum(r["alerts_outside"] for r in anom_records) / (tot_ne_sec / 3600.0))
    ne_lam_sec = ne_rate_hr / 3600.0

    def sim_poisson_alerts(t_start, t_end, lam, cooldown, rng):
        als = []
        t = t_start
        while t < t_end:
            wait = rng.exponential(1.0 / lam)
            t_cand = t + wait
            if t_cand >= t_end:
                break
            als.append(t_cand)
            t = t_cand + cooldown
        return als

    rng = np.random.RandomState(42)
    N_RUNS = 1000
    recalls_full = []
    recalls_warmup = []

    for _ in range(N_RUNS):
        # Full video mode [0, T]
        det_full = 0
        for r in anom_records:
            sim_als = sim_poisson_alerts(0.0, r["dur"], ne_lam_sec, 60.0, rng)
            for s, e in r["intervals"]:
                if any(max(a - 8.0, s) < min(a, e) for a in sim_als):
                    det_full += 1
        recalls_full.append(det_full / total_events)

    for _ in range(N_RUNS):
        # Post-warmup stream mode [120, T]
        det_wm = 0
        for r in anom_records:
            if r["dur"] > 120.0:
                sim_als = sim_poisson_alerts(120.0, r["dur"], ne_lam_sec, 60.0, rng)
            else:
                sim_als = []
            for s, e in r["intervals"]:
                if any(max(a - 8.0, s) < min(a, e) for a in sim_als):
                    det_wm += 1
        recalls_warmup.append(det_wm / total_events)

    q1_summary = {
        "observed_recall": obs_recall,
        "observed_detected_events": obs_detected,
        "total_events": total_events,
        "full_video_mode": {
            "expected_recall": float(np.mean(recalls_full)),
            "ci_95": [float(np.percentile(recalls_full, 2.5)), float(np.percentile(recalls_full, 97.5))],
        },
        "post_warmup_mode": {
            "expected_recall": float(np.mean(recalls_warmup)),
            "ci_95": [float(np.percentile(recalls_warmup, 2.5)), float(np.percentile(recalls_warmup, 97.5))],
        },
    }

    # ─────────────────────────────────────────────────────────────────────────
    # Requirement 2: Alert Rate Inside vs. Outside Events & Ratio
    # ─────────────────────────────────────────────────────────────────────────
    tot_ev_hr = sum(r["event_dur"] for r in anom_records) / 3600.0
    tot_ne_hr = tot_ne_sec / 3600.0
    in_alerts = sum(r["alerts_inside"] for r in anom_records)
    out_alerts = sum(r["alerts_outside"] for r in anom_records)

    rate_in = in_alerts / tot_ev_hr
    rate_out = out_alerts / tot_ne_hr
    ratio = rate_in / rate_out

    B = 2000
    b_rin, b_rout, b_rat = [], [], []
    for _ in range(B):
        s = rng.choice(anom_records, size=len(anom_records), replace=True)
        s_ev_hr = sum(r["event_dur"] for r in s) / 3600.0
        s_ne_hr = sum(r["non_event_dur"] for r in s) / 3600.0
        s_in_al = sum(r["alerts_inside"] for r in s)
        s_out_al = sum(r["alerts_outside"] for r in s)
        rin = s_in_al / s_ev_hr if s_ev_hr > 0 else 0.0
        rout = s_out_al / s_ne_hr if s_ne_hr > 0 else 0.0
        b_rin.append(rin)
        b_rout.append(rout)
        if rout > 0:
            b_rat.append(rin / rout)

    ci_rin = [float(np.percentile(b_rin, 2.5)), float(np.percentile(b_rin, 97.5))]
    ci_rout = [float(np.percentile(b_rout, 2.5)), float(np.percentile(b_rout, 97.5))]
    ci_rat = [float(np.percentile(b_rat, 2.5)), float(np.percentile(b_rat, 97.5))]

    q2_summary = {
        "event_hours": round(tot_ev_hr, 4),
        "non_event_hours": round(tot_ne_hr, 4),
        "alerts_inside": in_alerts,
        "alerts_outside": out_alerts,
        "rate_inside_hr": round(rate_in, 2),
        "rate_inside_ci": [round(ci_rin[0], 2), round(ci_rin[1], 2)],
        "rate_outside_hr": round(rate_out, 2),
        "rate_outside_ci": [round(ci_rout[0], 2), round(ci_rout[1], 2)],
        "ratio": round(ratio, 2),
        "ratio_ci": [round(ci_rat[0], 2), round(ci_rat[1], 2)],
    }

    # ─────────────────────────────────────────────────────────────────────────
    # Requirement 3: Pooled False-Alert Rate Per Active Hour
    # ─────────────────────────────────────────────────────────────────────────
    # Pool 1: Held-out Test (15 Test Normal + 19 Anomaly non-event parts = 34 vids)
    pool_test = test_norm_records + anom_records
    pt_als = sum(r["alerts_outside"] for r in pool_test)
    pt_act_hr = sum(r["active_non_event_dur"] for r in pool_test) / 3600.0
    pt_rate = pt_als / pt_act_hr

    b_pt_rates = []
    for _ in range(B):
        s_pt = rng.choice(pool_test, size=len(pool_test), replace=True)
        s_al = sum(r["alerts_outside"] for r in s_pt)
        s_act = sum(r["active_non_event_dur"] for r in s_pt) / 3600.0
        b_pt_rates.append(s_al / s_act if s_act > 0 else 0.0)

    ci_pt = [float(np.percentile(b_pt_rates, 2.5)), float(np.percentile(b_pt_rates, 97.5))]

    # Pool 2: All 69 videos (35 Train Normal + 15 Test Normal + 19 Anomaly)
    pool_all = train_norm_records + test_norm_records + anom_records
    pa_als = sum(r["alerts_outside"] for r in pool_all)
    pa_act_hr = sum(r["active_non_event_dur"] for r in pool_all) / 3600.0
    pa_rate = pa_als / pa_act_hr

    b_pa_rates = []
    for _ in range(B):
        s_pa = rng.choice(pool_all, size=len(pool_all), replace=True)
        s_al = sum(r["alerts_outside"] for r in s_pa)
        s_act = sum(r["active_non_event_dur"] for r in s_pa) / 3600.0
        b_pa_rates.append(s_al / s_act if s_act > 0 else 0.0)

    ci_pa = [float(np.percentile(b_pa_rates, 2.5)), float(np.percentile(b_pa_rates, 97.5))]

    q3_summary = {
        "test_pool_34_videos": {
            "n_videos": 34,
            "total_false_alerts": pt_als,
            "active_non_event_hours": round(pt_act_hr, 4),
            "rate_per_active_hour": round(pt_rate, 2),
            "rate_ci": [round(ci_pt[0], 2), round(ci_pt[1], 2)],
        },
        "all_videos_pool_69": {
            "n_videos": 69,
            "total_false_alerts": pa_als,
            "active_non_event_hours": round(pa_act_hr, 4),
            "rate_per_active_hour": round(pa_rate, 2),
            "rate_ci": [round(ci_pa[0], 2), round(ci_pa[1], 2)],
        },
    }

    report = {
        "question1_random_control": q1_summary,
        "question2_inside_vs_outside": q2_summary,
        "question3_pooled_false_alert_rate": q3_summary,
    }

    print("\n==================== STAGE 4g EVALUATION SUMMARY ====================")
    print("1. RANDOM-ALERT CONTROL (1000 Poisson runs, 60s cooldown):")
    print(f"   Observed Event Recall       : {obs_recall*100:.1f}% (3/21 events)")
    print(f"   Expected Recall (Full Video): {q1_summary['full_video_mode']['expected_recall']*100:.1f}% "
          f"(95% interval: [{q1_summary['full_video_mode']['ci_95'][0]*100:.1f}%, {q1_summary['full_video_mode']['ci_95'][1]*100:.1f}%])")
    print(f"   Expected Recall (Stream WM) : {q1_summary['post_warmup_mode']['expected_recall']*100:.1f}% "
          f"(95% interval: [{q1_summary['post_warmup_mode']['ci_95'][0]*100:.1f}%, {q1_summary['post_warmup_mode']['ci_95'][1]*100:.1f}%])")

    print("\n2. ALERT RATE INSIDE VS. OUTSIDE ANNOTATED EVENTS:")
    print(f"   Inside Events  : {q2_summary['rate_inside_hr']} alerts/hr (95% CI: [{q2_summary['rate_inside_ci'][0]}, {q2_summary['rate_inside_ci'][1]}]) [Hours: {q2_summary['event_hours']}h, Alerts: {in_alerts}]")
    print(f"   Outside Events : {q2_summary['rate_outside_hr']} alerts/hr (95% CI: [{q2_summary['rate_outside_ci'][0]}, {q2_summary['rate_outside_ci'][1]}]) [Hours: {q2_summary['non_event_hours']}h, Alerts: {out_alerts}]")
    print(f"   Rate Ratio     : {q2_summary['ratio']}x (95% CI: [{q2_summary['ratio_ci'][0]}, {q2_summary['ratio_ci'][1]}])")

    print("\n3. POOLED FALSE-ALERT RATE PER ACTIVE HOUR:")
    print(f"   Test Pool (34 vids): {q3_summary['test_pool_34_videos']['rate_per_active_hour']} alerts/active hr "
          f"(95% CI: [{q3_summary['test_pool_34_videos']['rate_ci'][0]}, {q3_summary['test_pool_34_videos']['rate_ci'][1]}]) [5 alerts across {q3_summary['test_pool_34_videos']['active_non_event_hours']}h]")
    print(f"   All Pool (69 vids) : {q3_summary['all_videos_pool_69']['rate_per_active_hour']} alerts/active hr "
          f"(95% CI: [{q3_summary['all_videos_pool_69']['rate_ci'][0]}, {q3_summary['all_videos_pool_69']['rate_ci'][1]}]) [5 alerts across {q3_summary['all_videos_pool_69']['active_non_event_hours']}h]")

    out_file = ROOT / "data" / "stage4g_evaluation_report.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved report to {out_file}")


if __name__ == "__main__":
    run_stage4g()

