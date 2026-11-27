"""
Step 10 (panel): numbers and figures for the multi-stock section of the
article, computed from the saved predictions.

Convention (as in the single-stock study): accuracy metrics are computed
per seed and averaged over the five seeds; statistical tests use the
seed-averaged forecast.

Outputs (experiments/results/panel/):
  article_numbers.json           every number quoted in the text/tables
  fig_panel_r2.png               R2_OS per stock and forecast
  fig_panel_sent_coverage.png    sentiment effect vs share of training days with news
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from common import FOLDS, ROOT, SUFFIX  # noqa: E402

PANEL = ROOT / "experiments" / f"results{SUFFIX}" / "panel"
DATA = ROOT / "data" / "processed" / f"panel{SUFFIX}"
SENT = ROOT / "data" / "processed" / "panel_sentiment"
TICKERS = ["AAPL", "MSFT", "AMZN", "NVDA", "TSLA"]
LEARN = ["xgboost", "lstm", "tft"]
FORECASTS = [("naive", "none"), ("drift", "none"), ("arima", "none")] + \
            [(m, v) for m in LEARN for v in ("nosent", "sent")]


def split_of(dates, fold):
    tr, va, te = FOLDS[fold]
    return np.where(dates <= tr, "train", np.where(dates <= va, "val",
                    np.where(dates <= te, "test", "after")))


def dm(d):
    n = len(d)
    s = d.mean() / np.sqrt(d.var(ddof=0) / n) * np.sqrt((n - 1) / n)
    return float(s), float(2 * stats.t.sf(abs(s), df=n - 1))


def holm(p):
    p = np.asarray(p, float)
    adj, run = np.empty_like(p), 0.0
    for rank, i in enumerate(np.argsort(p)):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def r2(p, y):
    return (1 - ((p - y) ** 2).sum() / (y ** 2).sum()) * 100


# ---- load ------------------------------------------------------------
Y, FOLD_OF, P = {}, {}, {}   # P[(t, m, v)] = seeds x days
info = {}
for t in TICKERS:
    df = pd.read_csv(DATA / f"{t}.csv", parse_dates=["Date"])
    parts, cov = [], []
    for k in FOLDS:
        sp = split_of(df["Date"], k)
        parts.append(df[sp == "test"].assign(fold=k))
        cov.append(df.loc[sp == "train", "has_news"].mean() * 100)
    test = pd.concat(parts).set_index("Date")
    Y[t], FOLD_OF[t] = test["target"].values, test["fold"].values
    arts = pd.read_csv(SENT / f"{t}_articles.csv")
    labels = arts[["p_positive", "p_negative", "p_neutral"]].idxmax(axis=1).value_counts(normalize=True)
    info[t] = {"headlines": int(len(arts)),
               "first_news": str(pd.to_datetime(arts["datetime"].min(), unit="s").date()),
               "trading_days_with_news": int(df["has_news"].sum()),
               "train_news_pct_fold1": cov[0], "train_news_pct_fold4": cov[-1],
               "test_news_pct": float(test["has_news"].mean() * 100),
               "test_days": int(len(test)), "up_days_pct": float((Y[t] > 0).mean() * 100),
               "test_ret_sd_pct": float(Y[t].std() * 100),
               "neutral_pct": float(labels.get("p_neutral", 0) * 100),
               "positive_pct": float(labels.get("p_positive", 0) * 100),
               "negative_pct": float(labels.get("p_negative", 0) * 100)}
    for m, v in FORECASTS:
        seeds = []
        for s in range(5):
            parts = []
            for k in FOLDS:
                f = PANEL / t / f"fold{k}" / "preds" / f"{m}__{v}__s{s}.csv"
                if f.exists():
                    parts.append(pd.read_csv(f, parse_dates=["Date"]).set_index("Date")["y_pred"])
            if len(parts) == len(FOLDS):
                seeds.append(pd.concat(parts).reindex(test.index).values)
        P[(t, m, v)] = np.array(seeds)
        assert not np.isnan(P[(t, m, v)]).any(), (t, m, v)

ENS = {k: v.mean(0) for k, v in P.items()}
out = {"tickers": info}

# ---- accuracy (mean over seeds) ----------------------------------------
acc = {}
for m, v in FORECASTS:
    key = f"{m}|{v}"
    acc[key] = {}
    for t in TICKERS:
        acc[key][t] = float(np.mean([r2(p, Y[t]) for p in P[(t, m, v)]]))
    yy = np.concatenate([Y[t] for t in TICKERS])
    per_seed = []
    for s in range(len(P[(TICKERS[0], m, v)])):
        pp = np.concatenate([P[(t, m, v)][s] for t in TICKERS])
        e = (pp - yy) * 100
        nz = pp != 0
        per_seed.append({"R2": r2(pp, yy), "RMSE": np.sqrt((e ** 2).mean()),
                         "MAE": np.abs(e).mean(),
                         "DA": (np.sign(pp[nz]) == np.sign(yy[nz])).mean() * 100 if nz.any() else np.nan})
    ps = pd.DataFrame(per_seed)
    acc[key]["pooled"] = {c: float(ps[c].mean()) for c in ps}
    acc[key]["pooled_sd"] = {c: float(ps[c].std(ddof=1)) if len(ps) > 1 else 0.0 for c in ps}
out["accuracy"] = acc
out["pooled_up_days_pct"] = float((np.concatenate([Y[t] for t in TICKERS]) > 0).mean() * 100)

# ---- DM tests -----------------------------------------------------------
def ld(t, a, b):
    y = Y[t] * 100
    return (ENS[(t, *a)] * 100 - y) ** 2 - (ENS[(t, *b)] * 100 - y) ** 2


pooled = []
for fam, pairs in (("vs_naive", [(f, ("naive", "none")) for f in FORECASTS[1:]]),
                   ("sent", [((m, "sent"), (m, "nosent")) for m in LEARN])):
    rows = []
    for a, b in pairs:
        ds = np.array([ld(t, a, b) for t in TICKERS])
        s, p = dm(ds.mean(0))
        rows.append({"family": fam, "A": "|".join(a), "B": "|".join(b), "DM": s, "p": p,
                     "A_better_in": int((ds.mean(1) < 0).sum())})
    for r, q in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = float(q)
    pooled += rows
out["dm_pooled"] = pooled

per = []
for t in TICKERS:
    for m in LEARN:
        s, p = dm(ld(t, (m, "sent"), (m, "nosent")))
        per.append({"ticker": t, "model": m, "DM": s, "p": p})
for r, q in zip(per, holm([r["p"] for r in per])):
    r["p_holm"] = float(q)
out["dm_sent_by_ticker"] = per

# ---- sentiment effect vs training news coverage (per stock x fold) -------
pts = []
for t in TICKERS:
    df = pd.read_csv(DATA / f"{t}.csv", parse_dates=["Date"])
    for k in FOLDS:
        cover = df.loc[split_of(df["Date"], k) == "train", "has_news"].mean() * 100
        msk = FOLD_OF[t] == k
        for m in LEARN:
            d = r2(ENS[(t, m, "sent")][msk], Y[t][msk]) - r2(ENS[(t, m, "nosent")][msk], Y[t][msk])
            pts.append({"ticker": t, "fold": k, "model": m, "cover": cover, "delta_r2": d})
pts = pd.DataFrame(pts)
rho, prho = stats.spearmanr(pts["cover"], pts["delta_r2"])
out["coverage_effect"] = {"spearman": float(rho), "p": float(prho), "n": int(len(pts)),
                          "share_positive": float((pts["delta_r2"] > 0).mean() * 100)}

with open(PANEL / "article_numbers.json", "w") as f:
    json.dump(out, f, indent=1)

# ---- figures ---------------------------------------------------------------
INK, MUTED, GRID = "#111111", "#555555", "#e6e6e6"
BLUE, GREY, ORANGE = "#2a77d4", "#a9a89f", "#d9822b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
names = {"naive": "Naive", "drift": "Drift", "arima": "ARIMA", "xgboost": "XGBoost",
         "lstm": "LSTM", "tft": "TFT"}

# Figure 6: R2_OS heatmap, stocks x forecasts
cols = FORECASTS[1:]
labels = [names[m] + ("" if v == "none" else ("\n+S" if v == "sent" else "\n−S")) for m, v in cols]
mat = np.array([[acc[f"{m}|{v}"][t] for m, v in cols] for t in TICKERS] +
               [[acc[f"{m}|{v}"]["pooled"]["R2"] for m, v in cols]])
fig, ax = plt.subplots(figsize=(6.72, 3.42), dpi=200)
lim = np.nanmax(np.abs(mat))
im = ax.imshow(mat, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        ax.text(j, i, f"{mat[i, j]:+.1f}", ha="center", va="center", fontsize=8.5,
                color="white" if abs(mat[i, j]) > 0.6 * lim else INK,
                fontweight="bold" if i == mat.shape[0] - 1 else "normal")
ax.set_xticks(range(len(labels)), labels, fontsize=8.5, rotation=0)
ax.set_yticks(range(len(TICKERS) + 1), TICKERS + ["Pooled"], fontsize=9)
ax.axhline(len(TICKERS) - 0.5, color="white", lw=3)
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
fig.text(0.01, 0.95, "Out-of-sample R² against the random walk, 2023 (%)", fontsize=11.5,
         fontweight="bold", color=INK)
fig.text(0.01, 0.885, "Blue = better than the naive forecast, red = worse. +S / −S: with / without "
         "sentiment. Mean over 5 seeds.", fontsize=8, color=MUTED)
fig.subplots_adjust(left=0.1, right=0.99, top=0.83, bottom=0.15)
fig.savefig(PANEL / "fig_panel_r2.png", dpi=200)

# Figure 7: sentiment effect vs training coverage
fig, ax = plt.subplots(figsize=(6.72, 3.42), dpi=200)
mk = {"xgboost": ("o", GREY), "lstm": ("s", ORANGE), "tft": ("D", BLUE)}
for m in LEARN:
    q = pts[pts["model"] == m]
    ax.scatter(q["cover"], q["delta_r2"], marker=mk[m][0], s=28, color=mk[m][1],
               alpha=0.85, lw=0, label=names[m])
ax.axhline(0, color="#777777", ls="--", lw=1)
top = pts["delta_r2"].max()
for i, t in enumerate(sorted(TICKERS, key=lambda t: pts.loc[pts["ticker"] == t, "cover"].mean())):
    c = pts.loc[pts["ticker"] == t, "cover"]
    ax.text(c.mean(), top + 0.8 + 1.1 * (i % 2), t, ha="center", fontsize=8, color=MUTED)
ax.set_ylim(top=top + 2.6)
ax.set_xlabel("Training days with news (%)", fontsize=9, color="#444444")
ax.set_ylabel("ΔR²_OS, with − without\nsentiment (pp)", fontsize=9, color="#444444")
ax.grid(color=GRID, lw=0.8)
ax.set_axisbelow(True)
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0, labelsize=8.5, colors="#444444")
ax.legend(frameon=False, fontsize=8.5, loc="lower right", ncol=3)
fig.text(0.01, 0.95, "More news in training does not make sentiment more useful", fontsize=11.5,
         fontweight="bold", color=INK)
fig.text(0.01, 0.885, f"One point per stock × test quarter × model (n = {len(pts)}). "
         f"Spearman ρ = {rho:.2f}, p = {prho:.2f}.", fontsize=8, color=MUTED)
fig.subplots_adjust(left=0.13, right=0.99, top=0.8, bottom=0.15)
fig.savefig(PANEL / "fig_panel_sent_coverage.png", dpi=200)

print(json.dumps({k: out[k] for k in ("coverage_effect", "pooled_up_days_pct")}, indent=1))
print(pd.DataFrame(pooled).round(4).to_string(index=False))
print(pd.DataFrame(per).round(3).to_string(index=False))
print(pd.DataFrame({t: info[t] for t in TICKERS}).round(1).to_string())
