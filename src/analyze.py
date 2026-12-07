"""Aggregate a results folder: seed mean and std of each condition, extra metrics from the saved test
predictions, and the seed-matched Full - No-Stock-Mixing differences for each protocol.

  python analyze.py               -> results/summary.json, results/paired.json
  python analyze.py results_mps   -> results_mps/summary.json, results_mps/paired.json
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

from metrics_extra import all_extra

here = os.path.dirname(os.path.abspath(__file__))
res = os.path.join(here, "..", sys.argv[1] if len(sys.argv) > 1 else "results")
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
    row["seed"] = a["seed"]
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

# Stock-mixing ablation: Full minus No-Stock-Mixing, same protocol and same seed.
protocols = {"released": ("original", "original"), "corrected": ("fixed", "train_only"),
             "window": ("fixed", "window")}
paired = {}
for pname, (cutoff, norm) in protocols.items():
    full = {r["seed"]: r for r in groups.get(("full", cutoff, norm), [])}
    nsm = {r["seed"]: r for r in groups.get(("no_stock_mix", cutoff, norm), [])}
    seeds = sorted(set(full) & set(nsm))
    if not seeds:
        continue
    paired[pname] = {"seeds": seeds,
                     "devices": [f"{full[s]['device']}/{nsm[s]['device']}" for s in seeds]}
    for k in ("IC", "rank_ic", "RIC", "prec_10", "sharpe5"):
        d = np.array([full[s][k] - nsm[s][k] for s in seeds], dtype=float)
        paired[pname][k] = {"mean": float(d.mean()), "std": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
                            "runs": d.round(5).tolist()}
json.dump(paired, open(os.path.join(res, "paired.json"), "w"), indent=1)

print("\nFull - no_stock_mix, matched seeds: mean±std over seeds [per seed]")
for pname, p in paired.items():
    same = sum(d.split("/")[0] == d.split("/")[1] for d in p["devices"])
    print(f"{pname:10s} same-device pairs {same}/{len(p['seeds'])}  "
          + "  ".join(f"d{k} {p[k]['mean']:+.5f}±{p[k]['std']:.5f} {p[k]['runs']}" for k in ("IC", "rank_ic")))
