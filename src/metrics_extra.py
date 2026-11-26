"""Metrics beyond src/evaluator.py, computed on [stocks x days] test arrays.

- rank_ic: mean daily Spearman correlation over valid stocks (the paper's definition of RIC;
  evaluator.py's 'RIC' is mean(IC)/std(IC), an IC information ratio).
- backtest: the evaluator's top-5 portfolio (equal weight, long only, rebalanced every day,
  bought at the same close that ends the input window, risk-free rate 0), plus two-sided
  turnover, net returns after a one-way cost per unit traded, and a 1-day execution lag variant.
"""
import numpy as np

ANN = 15.87  # sqrt(252), as hard-coded in evaluator.py


def rank_ic(pred, gt, mask):
    out = []
    for i in range(pred.shape[1]):
        v = mask[:, i] > 0.5
        if v.sum() < 3:
            continue
        a = pred[v, i].argsort().argsort()
        b = gt[v, i].argsort().argsort()
        out.append(np.corrcoef(a, b)[0, 1])
    out = np.array(out)
    return float(out.mean()), float(out.mean() / out.std())


def _sharpe(r):
    return float(r.mean() / r.std() * ANN)


def backtest(pred, gt, mask, k=5, cost_bps=(10,), lag=0):
    days = pred.shape[1] - lag
    prev, rets, turns = set(), [], []
    for i in range(days):
        v = np.where(mask[:, i] > 0.5)[0]
        picks = v[np.argsort(-pred[v, i], kind="stable")[:k]]
        j = i + lag
        if lag:
            ok = picks[mask[picks, j] > 0.5]
            r = gt[ok, j].mean() if len(ok) else 0.0
        else:
            r = gt[picks, j].mean()
        s = set(picks.tolist())
        turns.append(len(s ^ prev) / k)
        prev = s
        rets.append(r)
    rets, turns = np.array(rets), np.array(turns)
    res = {"sharpe_gross": _sharpe(rets), "mean_daily_ret": float(rets.mean()),
           "ann_ret_simple": float(rets.mean() * 252), "turnover_daily": float(turns[1:].mean())}
    for c in cost_bps:
        res[f"sharpe_net_{c}bps"] = _sharpe(rets - c / 1e4 * turns)
    return res


def all_extra(pred, gt, mask):
    ric, ric_ir = rank_ic(pred, gt, mask)
    out = {"rank_ic": ric, "rank_ic_ir": ric_ir}
    out.update(backtest(pred, gt, mask, cost_bps=(5, 10, 20)))
    lagged = backtest(pred, gt, mask, cost_bps=(), lag=1)
    out["sharpe_gross_lag1"] = lagged["sharpe_gross"]
    return out
