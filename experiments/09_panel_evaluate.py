"""
Step 9 (panel): evaluate the multi-stock, rolling-origin experiment.

For every ticker the four quarterly test folds are concatenated, giving
one out-of-sample forecast per trading day of 2023 per model.

Outputs (experiments/results/panel/):
  coverage.csv        news coverage per ticker (share of days with news)
  metrics_by_ticker.csv  return metrics per ticker x model x sentiment
                         (mean +/- sd over seeds)
  metrics_by_fold.csv    R2_OS per ticker x fold for the seed-averaged forecasts
  dm_by_ticker.csv    DM-HLN tests per ticker (vs naive; sent vs nosent),
                      Holm-adjusted within each family
  dm_pooled.csv       pooled DM tests: the loss differential is averaged
                      across tickers day by day (which absorbs cross-sectional
                      correlation) and the HLN-DM test is applied to that
                      series; Holm-adjusted within each family
  pooled_metrics.csv  pooled R2_OS and RMSE over all ticker-days
  sent_corr.csv       correlation of daily sentiment with next-day return
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from common import FOLDS, ROOT, SUFFIX  # noqa: E402

PANEL = ROOT / "experiments" / f"results{SUFFIX}" / "panel"
DATA = ROOT / "data" / "processed" / f"panel{SUFFIX}"
LEARNERS = ["xgboost", "lstm", "tft"]
ORDER = ["naive", "drift", "arima"] + LEARNERS

tickers = sorted(p.stem for p in DATA.glob("*.csv")
                 if (PANEL / p.stem).exists())
if len(sys.argv) > 1:
    tickers = [t for t in tickers if t in sys.argv[1:]]


def split_of(dates, fold):
    tr, va, te = FOLDS[fold]
    return np.where(dates <= tr, "train", np.where(dates <= va, "val",
                    np.where(dates <= te, "test", "after")))


def dm(d):
    """HLN-corrected DM on a loss differential series. Negative = first better."""
    n = len(d)
    s = d.mean() / np.sqrt(d.var(ddof=0) / n) * np.sqrt((n - 1) / n)
    return s, 2 * stats.t.sf(abs(s), df=n - 1)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj


# ---- collect out-of-sample forecasts --------------------------------
y_all, runs, cov_rows, corr_rows, fold_of = {}, {}, [], [], {}
for t in tickers:
    df = pd.read_csv(DATA / f"{t}.csv", parse_dates=["Date"])
    test_parts = []
    for k in FOLDS:
        sp = split_of(df["Date"], k)
        te = df[sp == "test"]
        test_parts.append(te.assign(fold=k))
        tr = df[sp == "train"]
        cov_rows.append({"ticker": t, "fold": k,
                         "train_days": len(tr), "train_news_%": tr["has_news"].mean() * 100,
                         "test_days": len(te), "test_news_%": te["has_news"].mean() * 100})
    test = pd.concat(test_parts).set_index("Date")
    y_all[t] = test["target"]
    fold_of[t] = test["fold"]

    news = df[(df["has_news"] == 1) & (df["Date"] <= "2023-12-31")]
    for name, part in (("2018-2022", news[news["Date"] <= "2022-12-31"]),
                       ("2023", news[news["Date"] > "2022-12-31"])):
        if len(part) > 3:
            r, p = stats.pearsonr(part["sent_mean"], part["target"])
            corr_rows.append({"ticker": t, "period": name, "n": len(part),
                              "r": r, "p": p})

    for k in FOLDS:
        for path in sorted((PANEL / t / f"fold{k}" / "preds").glob("*.csv")):
            model, variant, seed = path.stem.split("__")
            p = pd.read_csv(path, parse_dates=["Date"]).set_index("Date")["y_pred"]
            runs.setdefault((t, model, variant, seed), []).append(p)

coverage = pd.DataFrame(cov_rows)
coverage.to_csv(PANEL / "coverage.csv", index=False)
pd.DataFrame(corr_rows).to_csv(PANEL / "sent_corr.csv", index=False)

pred = {}   # (ticker, model, variant) -> array of seeds x days
for (t, model, variant, seed), parts in runs.items():
    s = pd.concat(parts).reindex(y_all[t].index)
    if s.isna().any():
        print(f"skip {t} {model} {variant} {seed}: {s.isna().sum()} missing days")
        continue
    pred.setdefault((t, model, variant), []).append(s.values)
pred = {k: np.array(v) for k, v in pred.items()}
ens = {k: v.mean(0) for k, v in pred.items()}


def ret_metrics(p, y):
    e = (p - y) * 100
    nz = p != 0
    return {"RMSE_%": np.sqrt((e ** 2).mean()), "MAE_%": np.abs(e).mean(),
            "R2_OS_%": (1 - ((p - y) ** 2).sum() / (y ** 2).sum()) * 100,
            "DA_%": (np.sign(p[nz]) == np.sign(y[nz])).mean() * 100 if nz.any() else np.nan}


# ---- per-ticker metrics ----------------------------------------------
rows = []
for (t, model, variant), arr in sorted(pred.items(),
                                       key=lambda kv: (kv[0][0], ORDER.index(kv[0][1]), kv[0][2])):
    y = y_all[t].values
    per = pd.DataFrame([ret_metrics(p, y) for p in arr])
    row = {"ticker": t, "model": model, "sentiment": variant, "runs": len(arr),
           "test_days": len(y), "up_days_%": (y > 0).mean() * 100}
    for c in per:
        row[c] = per[c].mean()
        row[c + "_sd"] = per[c].std(ddof=1) if len(arr) > 1 else 0.0
    rows.append(row)
pd.DataFrame(rows).to_csv(PANEL / "metrics_by_ticker.csv", index=False)

rows = []
for (t, model, variant), p in ens.items():
    y, f = y_all[t].values, fold_of[t].values
    for k in FOLDS:
        m = f == k
        rows.append({"ticker": t, "fold": k, "model": model, "sentiment": variant,
                     "R2_OS_%": (1 - ((p[m] - y[m]) ** 2).sum() / (y[m] ** 2).sum()) * 100})
pd.DataFrame(rows).to_csv(PANEL / "metrics_by_fold.csv", index=False)

# ---- DM tests ----------------------------------------------------------
def loss_diff(t, a, b):
    y = y_all[t].values * 100
    return (ens[(t, *a)] * 100 - y) ** 2 - (ens[(t, *b)] * 100 - y) ** 2


comparisons = {"vs_naive": [((m, v), ("naive", "none")) for m in ORDER[1:]
                            for v in (["none"] if m in ("drift", "arima") else ["nosent", "sent"])],
               "sent_vs_nosent": [((m, "sent"), (m, "nosent")) for m in LEARNERS]}

rows = []
for family, pairs in comparisons.items():
    fam = []
    for t in tickers:
        for a, b in pairs:
            if (t, *a) in ens and (t, *b) in ens:
                s, p = dm(loss_diff(t, a, b))
                fam.append({"family": family, "ticker": t, "A": f"{a[0]}[{a[1]}]",
                            "B": f"{b[0]}[{b[1]}]", "DM": s, "p": p})
    if fam:
        adj = holm([r["p"] for r in fam])
        for r, q in zip(fam, adj):
            r["p_holm"] = q
        rows += fam
pd.DataFrame(rows).to_csv(PANEL / "dm_by_ticker.csv", index=False)

# pooled: average the loss differential across tickers on each date
rows = []
for family, pairs in comparisons.items():
    fam = []
    for a, b in pairs:
        ds = [pd.Series(loss_diff(t, a, b), index=y_all[t].index)
              for t in tickers if (t, *a) in ens and (t, *b) in ens]
        if not ds:
            continue
        d = pd.concat(ds, axis=1).mean(axis=1).dropna().values
        s, p = dm(d)
        wins = sum((x.mean() < 0) for x in ds)
        fam.append({"family": family, "A": f"{a[0]}[{a[1]}]", "B": f"{b[0]}[{b[1]}]",
                    "tickers": len(ds), "A_better_in": wins, "days": len(d),
                    "mean_diff_%2": d.mean(), "DM": s, "p": p})
    adj = holm([r["p"] for r in fam])
    for r, q in zip(fam, adj):
        r["p_holm"] = q
    rows += fam
dm_pooled = pd.DataFrame(rows)
dm_pooled.to_csv(PANEL / "dm_pooled.csv", index=False)

# pooled accuracy over all ticker-days
rows = []
for model in ORDER:
    for variant in (["none"] if model in ORDER[:3] else ["nosent", "sent"]):
        ts = [t for t in tickers if (t, model, variant) in ens]
        if not ts:
            continue
        p = np.concatenate([ens[(t, model, variant)] for t in ts])
        y = np.concatenate([y_all[t].values for t in ts])
        rows.append({"model": model, "sentiment": variant, "tickers": len(ts),
                     **ret_metrics(p, y)})
pooled = pd.DataFrame(rows)
pooled.to_csv(PANEL / "pooled_metrics.csv", index=False)

pd.set_option("display.width", 200)
print(coverage.groupby("ticker")[["train_news_%", "test_news_%"]].mean().round(1))
print("\nPooled accuracy (seed-averaged forecasts):")
print(pooled.round(3).to_string(index=False))
print("\nPooled DM tests:")
print(dm_pooled.round(4).to_string(index=False))
