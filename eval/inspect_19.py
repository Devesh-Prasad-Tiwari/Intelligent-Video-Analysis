import pathlib
import pandas as pd

ann_path = pathlib.Path("data/raw/Temporal_Anomaly_Annotation_for_Testing_Videos.txt")
mf = pd.read_csv("data/manifest.csv")
mf["fn"] = mf["path"].apply(lambda p: pathlib.Path(p).name)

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

matched = mf[mf["fn"].isin(annotations) & (mf["label"] != "Normal")].copy()
matched["dur"] = matched["total_frames"] / matched["fps"]
print(f"Total matched: {len(matched)}")
print(matched["label"].value_counts())
print("-" * 60)
for _, r in matched.sort_values("video_id").iterrows():
    ivs = annotations[r["fn"]]["intervals"]
    ivs_sec = [(round(s / r["fps"], 1), round(e / r["fps"], 1)) for s, e in ivs]
    print(f"{r['video_id']}: {r['fn']} ({r['label']}), dur={r['dur']:.1f}s, events={ivs_sec}")

