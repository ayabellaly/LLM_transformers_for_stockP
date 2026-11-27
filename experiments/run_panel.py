"""
Run the full model grid for the multi-stock, rolling-origin experiment.

For every ticker: build the dataset (02), then for every fold run the
baselines (03), XGBoost (04), LSTM (05) and the TFT (06, one job per seed).
Jobs run in parallel as separate processes; a job is skipped when its
prediction files already exist, so the script can be stopped and resumed.

Usage: python experiments/run_panel.py [--workers 4] [--threads 2] TICKER ...
Logs : experiments/results/panel/<TICKER>/fold<k>/logs/
"""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import SUFFIX  # noqa: E402

PANEL = HERE / f"results{SUFFIX}" / "panel"
FOLDS = [1, 2, 3, 4]
SEEDS = [0, 1, 2, 3, 4]

ap = argparse.ArgumentParser()
ap.add_argument("tickers", nargs="+")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--threads", type=int, default=2)
args = ap.parse_args()


def run(script, ticker, fold, extra=(), tag=None):
    env = dict(os.environ, EXP_TICKER=ticker, EXP_FOLD=str(fold),
               EXP_THREADS=str(args.threads), OMP_NUM_THREADS=str(args.threads),
               PYTHONIOENCODING="utf-8")
    logs = PANEL / ticker / f"fold{fold}" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / f"{tag or Path(script).stem}.log"
    t0 = time.time()
    # Windows Application Control intermittently blocks compiled extension
    # DLLs at import time; a retry normally succeeds.
    for attempt in range(1, 4):
        with open(log, "w", encoding="utf-8") as fh:
            rc = subprocess.call([sys.executable, "-u", str(HERE / script), *extra],
                                 cwd=HERE, env=env, stdout=fh, stderr=subprocess.STDOUT)
        if rc == 0:
            break
    return (f"{ticker} f{fold} {tag or script}: rc={rc} attempts={attempt} "
            f"{time.time() - t0:.0f}s")


def done(ticker, fold, names):
    preds = PANEL / ticker / f"fold{fold}" / "preds"
    return all((preds / n).exists() for n in names)


def files(model, seeds):
    return [f"{model}__{v}__s{s}.csv" for v in ("nosent", "sent") for s in seeds]


# 1. datasets (fast, sequential)
for t in args.tickers:
    if not (HERE.parent / "data" / "processed" / f"panel{SUFFIX}" / f"{t}.csv").exists():
        print(run("02_build_dataset.py", t, 0), flush=True)

# 2. model jobs; slowest first so the pool stays busy
jobs = []
for t in args.tickers:
    for k in FOLDS:
        for s in SEEDS:
            if not done(t, k, files("tft", [s])):
                jobs.append(("06_tft.py", t, k, (str(s),), f"06_tft_s{s}"))
        if not done(t, k, files("lstm", SEEDS)):
            jobs.append(("05_lstm.py", t, k, (), None))
        if not done(t, k, files("xgboost", SEEDS)):
            jobs.append(("04_xgboost.py", t, k, (), None))
        if not done(t, k, [f"{m}__none__s0.csv" for m in ("naive", "drift", "arima")]):
            jobs.append(("03_baselines.py", t, k, (), None))

print(f"{len(jobs)} jobs, {args.workers} workers x {args.threads} threads", flush=True)
t0 = time.time()
with ThreadPoolExecutor(args.workers) as pool:
    futs = [pool.submit(run, *j) for j in jobs]
    for i, f in enumerate(as_completed(futs), 1):
        print(f"[{i}/{len(jobs)} {time.time() - t0:.0f}s] {f.result()}", flush=True)
