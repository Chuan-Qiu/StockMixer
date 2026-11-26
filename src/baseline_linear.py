"""Simple baselines on the same NASDAQ split, scored with the same evaluator.

1) Ridge regression: features = the 16-day x 5-feature window divided by the window's last
   close, minus 1 (scale-free, so the full-sample normalization cannot leak through it);
   target = next-day return; trained on samples whose target day < 756; lambda picked by
   validation IC.
2) Momentum / reversal rules (no training): score = +/- (close_t / close_{t-k} - 1),
   k and sign picked by validation IC.
"""
import json
import os
import pickle

import numpy as np

from evaluator import evaluate
from metrics_extra import all_extra

here = os.path.dirname(os.path.abspath(__file__))
d = os.path.join(here, "..", "dataset", "NASDAQ")
L = lambda n: pickle.load(open(os.path.join(d, n), "rb"))
eod, mask, gt = L("eod_data.pkl"), L("mask_data.pkl"), L("gt_data.pkl")
N, T, F = eod.shape
LB, V, TE = 16, 756, 1008


def window(t):  # last input day t -> features [N, 80], target [N], mask [N]
    w = eod[:, t - LB + 1:t + 1, :]
    x = (w / w[:, -1:, -1:] - 1.0).reshape(N, -1)
    m = mask[:, t - LB + 1:t + 2].min(1)
    return x, gt[:, t + 1], m


def split(lo, hi):  # target days in [lo, hi)
    ts = range(max(lo - 1, LB - 1), hi - 1)
    xs, ys, ms = zip(*(window(t) for t in ts))
    return np.stack(xs, 1), np.stack(ys, 1), np.stack(ms, 1)  # [N, days, 80], [N, days], [N, days]


Xtr, Ytr, Mtr = split(0, V)
Xva, Yva, Mva = split(V, TE)
Xte, Yte, Mte = split(TE, T)
sel = Mtr.reshape(-1) > 0.5
A = Xtr.reshape(-1, Xtr.shape[-1])[sel]
y = Ytr.reshape(-1)[sel]
mu, sd = A.mean(0), A.std(0) + 1e-8
A = (A - mu) / sd
z = lambda X: (X - mu) / sd
AtA, Aty = A.T @ A, A.T @ (y - y.mean())

results = {}
best = None
for lam in [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9]:
    w = np.linalg.solve(AtA + lam * np.eye(A.shape[1]), Aty)
    pva = z(Xva) @ w + y.mean()
    perf = evaluate(pva, Yva, Mva)
    if best is None or perf["IC"] > best[1]:
        best = (lam, perf["IC"], w)
lam, _, w = best
pte = z(Xte) @ w + y.mean()
results["ridge"] = {"lambda": lam, "val": {k: float(v) for k, v in evaluate(z(Xva) @ w + y.mean(), Yva, Mva).items()},
                    "test": {k: float(v) for k, v in evaluate(pte, Yte, Mte).items()}, "extra": all_extra(pte, Yte, Mte)}

close = eod[..., -1]


def mom(lo, hi, k):
    ts = range(max(lo - 1, LB - 1), hi - 1)
    return np.stack([close[:, t] / close[:, t - k] - 1.0 for t in ts], 1)


best = None
for k in (1, 5, 15):
    for sgn in (1, -1):
        perf = evaluate(sgn * mom(V, TE, k), Yva, Mva)
        if best is None or perf["IC"] > best[2]:
            best = (k, sgn, perf["IC"])
k, sgn, _ = best
pte = sgn * mom(TE, T, k)
results["momentum_rule"] = {"k": k, "sign": sgn,
                            "test": {kk: float(v) for kk, v in evaluate(pte, Yte, Mte).items()},
                            "extra": all_extra(pte, Yte, Mte)}

out = os.path.join(here, "..", "results", "baselines.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(results, open(out, "w"), indent=1)
print(json.dumps(results, indent=1))
