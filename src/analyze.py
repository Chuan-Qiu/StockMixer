"""Aggregate results/*.json (seed mean and std) + extra metrics from the saved test predictions."""
import glob
import json
import os
from collections import defaultdict

import numpy as np

from metrics_extra import all_extra

here = os.path.dirname(os.path.abspath(__file__))
res = os.path.join(here, "..", "results")
groups = defaultdict(list)
for fn in sorted(glob.glob(os.path.join(res, "*_s[0-9].json"))):
    r = json.load(open(fn))
    a = r["args"]
    z = np.load(fn.replace(".json", "_testpred.npz"))
    row = dict(r["best"]["test"])
    row.update(all_extra(z["pred"], z["gt"], z["mask"]))
    row["best_epoch"] = r["best"]["epoch"]
    row["val_IC"] = r["best"]["val"]["IC"]
    row["device"] = a["device"]
    groups[(a["variant"], a["cutoff"], a["norm"])].append(row)

keys = ["IC", "RIC", "prec_10", "sharpe5", "rank_ic", "sharpe_net_10bps", "turnover_daily",
        "sharpe_gross_lag1", "best_epoch", "val_IC"]
summary = {}
for g, rows in groups.items():
    name = "/".join(g)
    summary[name] = {"n": len(rows), "devices": [r["device"] for r in rows]}
    for k in keys:
        v = np.array([r[k] for r in rows], dtype=float)
        summary[name][k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                            "runs": v.round(4).tolist()}
json.dump(summary, open(os.path.join(res, "summary.json"), "w"), indent=1)

print("condition".ljust(42), " ".join(k[:10].rjust(16) for k in keys[:8]))
for name, s in summary.items():
    print(f"{name} (n={s['n']})".ljust(42),
          " ".join(f"{s[k]['mean']:.3f}±{s[k]['std']:.3f}".rjust(16) for k in keys[:8]))
