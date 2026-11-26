"""Run the checkpoint experiment grid with a few parallel workers (2 MPS + 3 CPU)."""
import os
import queue
import subprocess
import sys
import threading

here = os.path.dirname(os.path.abspath(__file__))
res = os.path.join(here, "..", "results")
os.makedirs(os.path.join(res, "logs"), exist_ok=True)

jobs = []
if len(sys.argv) > 1 and sys.argv[1] == "window":  # causal per-window normalization control
    for seed in (0, 1, 2):
        for variant in ("full", "no_stock_mix"):
            jobs.append((variant, "fixed", "window", seed))
    devices = ("mps", "cpu")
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
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=here)
        print("done", name, dev, flush=True)
    finally:
        slots.put(dev)


threads = [threading.Thread(target=run, args=(j,)) for j in jobs]
for t in threads:
    t.start()
for t in threads:
    t.join()
print("ALL DONE", flush=True)
