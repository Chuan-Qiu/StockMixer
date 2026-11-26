"""Controlled re-run of src/train.py (NASDAQ) with protocol switches.

Same model, loss, optimizer, hyper-parameters and training loop as train.py.
Switches:
  --cutoff original : train offsets drawn from arange(0, 756) as in train.py, so
                      offsets 740..755 put targets on days 756..771 (validation).
  --cutoff fixed    : train offsets 0..739, every target day < 756.
  --norm original   : released features, each stock divided by its max close over
                      the FULL sample (incl. 2017 test period).
  --norm train_only : same features rescaled by each stock's max close over the
                      training period only (returns / ground truth unchanged).
  --norm window     : each 16-day window divided by its own last close (causal and
                      scale-free; base price = 1).
  --variant no_stock_mix : drop the stock-mixing branch (output = time_fc(y)).
Writes a JSON summary and the test predictions of the epoch chosen by validation loss.
"""
import argparse
import json
import os
import pickle
import random
import time

import numpy as np
import torch

from evaluator import evaluate
from model import get_loss, StockMixer

p = argparse.ArgumentParser()
p.add_argument("--variant", default="full", choices=["full", "no_stock_mix"])
p.add_argument("--cutoff", default="original", choices=["original", "fixed"])
p.add_argument("--norm", default="original", choices=["original", "train_only", "window"])
p.add_argument("--seed", type=int, default=0, help="0 = the seeds hard-coded in train.py")
p.add_argument("--epochs", type=int, default=100)
p.add_argument("--device", default="mps")
p.add_argument("--threads", type=int, default=0)
p.add_argument("--out", required=True)
args = p.parse_args()

if args.threads:
    torch.set_num_threads(args.threads)
np.random.seed(123456789 + args.seed)
torch.random.manual_seed(12345678 + args.seed)
random.seed(args.seed)
device = torch.device(args.device)

here = os.path.dirname(os.path.abspath(__file__))
dataset_path = os.path.join(here, "..", "dataset", "NASDAQ")
stock_num, lookback_length, fea_num, market_num, steps = 1026, 16, 5, 20, 1
valid_index, test_index = 756, 1008
learning_rate, alpha, scale_factor = 0.001, 0.1, 3


def load(name):
    with open(os.path.join(dataset_path, name), "rb") as f:
        return pickle.load(f)


eod_data, mask_data = load("eod_data.pkl"), load("mask_data.pkl")
gt_data, price_data = load("gt_data.pkl"), load("price_data.pkl")
trade_dates = mask_data.shape[1]

if args.norm == "train_only":
    valid = mask_data > 0
    train_max = np.where(valid[:, :valid_index], eod_data[:, :valid_index, -1], -np.inf).max(1)
    scale = (1.0 / train_max).astype(np.float32)
    eod_data = np.where(valid[..., None], eod_data * scale[:, None, None], eod_data).astype(np.float32)
    price_data = np.where(valid, price_data * scale[:, None], price_data).astype(np.float32)


class StockMixerNoStockMix(StockMixer):
    def forward(self, inputs):
        x = inputs.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        y = self.mixer(inputs, x)
        y = self.channel_fc(y).squeeze(-1)
        return self.time_fc(y)


Model = StockMixer if args.variant == "full" else StockMixerNoStockMix
model = Model(stocks=stock_num, time_steps=lookback_length, channels=fea_num,
              market=market_num, scale=scale_factor).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

n_train = valid_index - lookback_length - steps + 1  # 740 samples whose target day < 756
if args.cutoff == "original":
    batch_offsets = np.arange(start=0, stop=valid_index, dtype=int)
else:
    batch_offsets = np.arange(start=0, stop=n_train, dtype=int)


def get_batch(offset):
    seq_len = lookback_length
    mask_batch = np.min(mask_data[:, offset: offset + seq_len + steps], axis=1)
    if args.norm == "window":  # causal: divide each window by its own last close, base price = 1
        w = eod_data[:, offset:offset + seq_len, :]
        return (
            w / w[:, -1:, -1:],
            np.expand_dims(mask_batch, axis=1),
            np.ones((stock_num, 1), dtype=np.float32),
            np.expand_dims(gt_data[:, offset + seq_len + steps - 1], axis=1),
        )
    return (
        eod_data[:, offset:offset + seq_len, :],
        np.expand_dims(mask_batch, axis=1),
        np.expand_dims(price_data[:, offset + seq_len - 1], axis=1),
        np.expand_dims(gt_data[:, offset + seq_len + steps - 1], axis=1),
    )


def validate(start_index, end_index):
    with torch.no_grad():
        n = end_index - start_index
        pred = np.zeros([stock_num, n]); gt = np.zeros([stock_num, n]); msk = np.zeros([stock_num, n])
        loss = 0.0
        base = start_index - lookback_length - steps + 1
        for cur_offset in range(base, end_index - lookback_length - steps + 1):
            d, m, pr, g = map(lambda x: torch.Tensor(x).to(device), get_batch(cur_offset))
            prediction = model(d)
            cur_loss, _, _, cur_rr = get_loss(prediction, g, pr, m, stock_num, alpha)
            loss += cur_loss.item()
            pred[:, cur_offset - base] = cur_rr[:, 0].cpu()
            gt[:, cur_offset - base] = g[:, 0].cpu()
            msk[:, cur_offset - base] = m[:, 0].cpu()
        return loss / n, evaluate(pred, gt, msk), pred, gt, msk


def f(x):
    return {k: float(v) for k, v in x.items()}


history, best = [], {"val_loss": np.inf}
t0 = time.time()
for epoch in range(args.epochs):
    te = time.time()
    np.random.shuffle(batch_offsets)
    tra_loss = 0.0
    for j in range(n_train):
        d, m, pr, g = map(lambda x: torch.Tensor(x).to(device), get_batch(batch_offsets[j]))
        optimizer.zero_grad()
        cur_loss, _, _, _ = get_loss(model(d), g, pr, m, stock_num, alpha)
        cur_loss.backward()
        optimizer.step()
        tra_loss += cur_loss.item()
    val_loss, val_perf, _, _, _ = validate(valid_index, test_index)
    test_loss, test_perf, tp, tg, tm = validate(test_index, trade_dates)
    history.append({"epoch": epoch + 1, "train_loss": tra_loss / n_train, "val_loss": val_loss,
                    "test_loss": test_loss, "val": f(val_perf), "test": f(test_perf),
                    "sec": time.time() - te})
    if val_loss < best["val_loss"]:
        best = {"val_loss": val_loss, "epoch": epoch + 1, "val": f(val_perf), "test": f(test_perf)}
        best_pred = (tp, tg, tm)
    print(f"ep{epoch + 1:3d} {time.time() - te:5.1f}s train {tra_loss / n_train:.3e} val {val_loss:.3e} "
          f"valIC {val_perf['IC']:.4f} testIC {test_perf['IC']:.4f} testSR {test_perf['sharpe5']:.3f}", flush=True)

os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
np.savez_compressed(args.out.replace(".json", "_testpred.npz"),
                    pred=best_pred[0], gt=best_pred[1], mask=best_pred[2])
with open(args.out, "w") as fh:
    json.dump({"args": vars(args), "best": best, "history": history,
               "total_sec": time.time() - t0}, fh, indent=1)
print("BEST (by val loss) epoch", best["epoch"], "test", best["test"], flush=True)
