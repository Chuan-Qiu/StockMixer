"""Run the experiment grid with a few parallel workers.

  python run_grid.py          checkpoint grid -> results/      (2 MPS + 3 CPU workers)
  python run_grid.py window   window-norm control -> results/  (1 MPS + 1 CPU worker)
  python run_grid.py mps      all 8 configurations x 3 seeds, every run on MPS -> results_mps/
                              (4 MPS workers; runs already in results_mps/ are skipped, so MPS runs
                              copied there from results/ are reused rather than re-trained)
"""
import os
import queue
import subprocess
import sys
import threading

mode = sys.argv[1] if len(sys.argv) > 1 else "grid"
here = os.path.dirname(os.path.abspath(__file__))
res = os.path.join(here, "..", "results_mps" if mode == "mps" else "results")
os.makedirs(os.path.join(res, "logs"), exist_ok=True)

jobs = []
if mode == "window":  # causal per-window normalization control
    for seed in (0, 1, 2):
        for variant in ("full", "no_stock_mix"):
            jobs.append((variant, "fixed", "window", seed))
    devices = ("mps", "cpu")
elif mode == "mps":  # one device for every run; configurations in re-run priority order
    configs = [("full", "fixed", "train_only"), ("no_stock_mix", "fixed", "train_only"),     # corrected
               ("full", "original", "original"), ("no_stock_mix", "original", "original"),  # released
               ("full", "fixed", "window"), ("no_stock_mix", "fixed", "window"),            # window control
               ("full", "fixed", "original"), ("full", "original", "train_only")]           # isolated fixes
    jobs = [(variant, cutoff, norm, seed) for variant, cutoff, norm in configs for seed in (0, 1, 2)]
    devices = ("mps",) * 4
else:
    for seed in (0, 1, 2):
        for variant in ("full", "no_stock_mix"):
            for cutoff, norm in (("original", "original"), ("fixed", "train_only")):
                jobs.append((variant, cutoff, norm, seed))
    jobs += [("full", "fixed", "original", 0), ("full", "original", "train_only", 0)]
    devices = ("mps", "mps", "cpu", "cpu", "cpu")

slots = queue.Queue()
for dev in devices:
    slots.put(dev)


def run(job):
    variant, cutoff, norm, seed = job
    name = f"{variant}_cut-{cutoff}_norm-{norm}_s{seed}"
    out = os.path.join(res, name + ".json")
    if os.path.exists(out):
        return
    dev = slots.get()
    try:
        cmd = [sys.executable, os.path.join(here, "run_exp.py"), "--variant", variant, "--cutoff", cutoff,
               "--norm", norm, "--seed", str(seed), "--device", dev, "--out", out]
        if dev == "cpu":
            cmd += ["--threads", "2"]
        with open(os.path.join(res, "logs", name + ".log"), "w") as log:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=here).returncode
        print("done", name, dev, "" if rc == 0 else f"FAILED rc={rc}", flush=True)
    finally:
        slots.put(dev)


threads = [threading.Thread(target=run, args=(j,)) for j in jobs]
for t in threads:
    t.start()
for t in threads:
    t.join()
print("ALL DONE", flush=True)
