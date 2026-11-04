import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "stage4f_cache"

manifest = pd.read_csv(DATA_DIR / "manifest.csv")
train_norm = manifest[(manifest["label"] == "Normal") & (manifest["split"] == "train")]

def simulate_stream(times, motions, threshold, warmup_sec=120.0, baseline_sec=600.0, cooldown_sec=60.0):
    history = []
    consecutive = 0
    cooldown_until = -1.0
    alerts = []
    
    for t, m in zip(times, motions):
        history.append((t, m))
        history = [(ht, hm) for ht, hm in history if ht >= t - baseline_sec]
        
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

print("=== OPTION A: Per-video single pass ===")
sweep_z = [round(x, 2) for x in np.arange(1.5, 4.05, 0.25)]

tot_active_sec = 0.0
tot_dur_sec = 0.0
vids_data = []
for _, r in train_norm.iterrows():
    vid = r["video_id"]
    data = np.load(CACHE_DIR / f"{vid}.npz")
    t, m = data["times"], data["motions"]
    dur = float(r["total_frames"] / r["fps"])
    tot_dur_sec += dur
    tot_active_sec += max(0.0, dur - 120.0)
    vids_data.append((vid, t, m, dur))

tot_active_hr = tot_active_sec / 3600.0
tot_dur_hr = tot_dur_sec / 3600.0

print(f"35 Train Normal videos: Total dur = {tot_dur_sec:.1f}s ({tot_dur_hr:.3f}h), Active monitored time = {tot_active_sec:.1f}s ({tot_active_hr:.3f}h)")
print(f"{'z':<8} {'Alerts':<10} {'Alerts/hr (Active)':<20} {'Alerts/hr (Total dur)':<20}")
for z in sweep_z:
    n_alerts = 0
    for vid, t, m, dur in vids_data:
        al = simulate_stream(t, m, z)
        n_alerts += len(al)
    rate_act = n_alerts / tot_active_hr if tot_active_hr > 0 else 0
    rate_tot = n_alerts / tot_dur_hr
    print(f"{z:<8.2f} {n_alerts:<10} {rate_act:<20.2f} {rate_tot:<20.2f}")

print("\n=== OPTION B: Looped per-video stream (simulate 10 min stream per camera) ===")
# Each camera looped to 600s
sim_len = 600.0
total_sim_hr = (len(train_norm) * (sim_len - 120.0)) / 3600.0
print(f"35 cameras looped to 10 min each: Total active monitored = {total_sim_hr:.2f}h")
print(f"{'z':<8} {'Alerts':<10} {'Alerts/hr':<20}")
for z in sweep_z:
    n_alerts = 0
    for vid, t, m, dur in vids_data:
        if len(m) == 0: continue
        # loop t and m up to 600s
        t_loop = []
        m_loop = []
        curr_t = 0.0
        idx = 0
        while curr_t < sim_len:
            curr_t += 4.0
            t_loop.append(curr_t)
            m_loop.append(m[idx % len(m)])
            idx += 1
        al = simulate_stream(t_loop, m_loop, z)
        n_alerts += len(al)
    rate = n_alerts / total_sim_hr
    print(f"{z:<8.2f} {n_alerts:<10} {rate:<20.2f}")

print("\n=== OPTION C: Continuous stream (sequential replay of all 35 train normal videos) ===")
t_cat = []
m_cat = []
curr_t = 0.0
for vid, t, m, dur in vids_data:
    for m_val in m:
        curr_t += 4.0
        t_cat.append(curr_t)
        m_cat.append(m_val)
cat_dur_hr = max(0.0, curr_t - 120.0) / 3600.0
print(f"Total stream time = {curr_t:.1f}s ({curr_t/60.0:.1f} min), Active = {cat_dur_hr:.3f}h")
print(f"{'z':<8} {'Alerts':<10} {'Alerts/hr':<20}")
for z in sweep_z:
    al = simulate_stream(t_cat, m_cat, z)
    rate = len(al) / cat_dur_hr
    print(f"{z:<8.2f} {len(al):<10} {rate:<20.2f}")

