import pathlib
import sys
ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from eval.test_options import vids_data, simulate_stream, tot_active_hr, tot_dur_hr

print("Fine sweep over Train Normal (35 videos):")
print(f"Active monitored hours: {tot_active_hr:.3f}h ({tot_active_hr*3600:.1f}s)")
print(f"Total video hours:      {tot_dur_hr:.3f}h ({tot_dur_hr*3600:.1f}s)")
print(f"{'z':<6} {'Alerts':<8} {'Rate (Active hr)':<18} {'Rate (Total hr)':<18}")

for z in np.arange(1.5, 4.05, 0.1):
    z = round(z, 2)
    n = sum(len(simulate_stream(t, m, z)) for _, t, m, dur in vids_data)
    ra = n / tot_active_hr if tot_active_hr > 0 else 0
    rt = n / tot_dur_hr
    print(f"{z:<6.1f} {n:<8} {ra:<18.2f} {rt:<18.2f}")
