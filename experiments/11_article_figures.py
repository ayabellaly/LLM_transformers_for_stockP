"""
Figures 3-5 of the article (single-window AAPL study):
  fig_cumloss.png  cumulative squared-error difference with the naive forecast
  fig_rmse.png     return RMSE with / without sentiment, per seed and mean
  fig_price.png    actual close vs TFT (with sentiment) price forecast

Reads the predictions written by 03-06 and the DM tests of 07 for the
alignment selected with EXP_NEWS_RULE (see common.py).
Output: <RESULTS>/figures/
"""

import glob

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import PREDS, RESULTS, load

OUT = RESULTS / "figures"
OUT.mkdir(parents=True, exist_ok=True)

GREY, BLUE, INK, MUTED = "#bdbcb3", "#2a78d6", "#111111", "#555555"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False,
                     "axes.edgecolor": "#999999"})

pred = pd.read_csv(RESULTS / "test_predictions.csv", parse_dates=["Date"])
dm = pd.read_csv(RESULTS / "dm_tests.csv")
y = pred["actual_return"].values * 100          # percent
LABEL = {"drift_none": "Drift", "arima_none": "ARIMA(2,0,2)",
         "xgboost_sent": "XGBoost, sentiment", "lstm_nosent": "LSTM, no sentiment",
         "lstm_sent": "LSTM, sentiment", "tft_sent": "TFT, sentiment"}


def title(ax, head, sub):
    ax.text(0, 1.16, head, transform=ax.transAxes, fontsize=15, weight="bold", color=INK)
    ax.text(0, 1.08, sub, transform=ax.transAxes, fontsize=10.5, color=MUTED)


# ---- Figure 3: cumulative loss difference -------------------------------
naive_sq = (y - pred["naive_none_return"].values * 100) ** 2
cum = {k: np.cumsum((y - pred[f"{k}_return"].values * 100) ** 2 - naive_sq)
       for k in LABEL}
dates = pred["Date"]
fig, ax = plt.subplots(figsize=(11, 5.2))
for k, c in cum.items():
    hi = k == "tft_sent"
    ax.plot(dates, c, color=BLUE if hi else GREY, lw=2.4 if hi else 1.5, zorder=3 if hi else 2)
ax.axhline(0, color="#777777", ls="--", lw=1.2)
ends = sorted(((c[-1], k) for k, c in cum.items()), reverse=True)
span = max(abs(e) for e, _ in ends) or 1
ypos, last = [], None
for e, _ in ends:                      # keep end labels apart
    p = e if last is None else min(e, last - 0.07 * span)
    ypos.append(p)
    last = p
for (e, k), p in zip(ends, ypos):
    hi = k == "tft_sent"
    ax.scatter(dates.iloc[-1], e, color=BLUE if hi else GREY, s=40, zorder=4)
    ax.annotate(f"{LABEL[k]} {e:+.2f}", (dates.iloc[-1], e),
                xytext=(dates.iloc[-1] + pd.Timedelta(days=6), p), textcoords="data",
                va="center", fontsize=10.5,
                weight="bold" if hi else "normal", color=INK if hi else "#444444",
                annotation_clip=False)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.grid(axis="y", color="#e6e6e6")
ax.tick_params(left=False)
worse = sum(c[-1] > 0 for c in cum.values())
title(ax, ("Every forecast ends the test period with more squared error than the random walk"
           if worse == len(cum) else
           f"{worse} of {len(cum)} forecasts end with more squared error than the random walk"),
      "Running total of (model squared error minus naive squared error) on daily returns, in %². "
      "Above zero = worse than naive.")
fig.subplots_adjust(left=0.06, right=0.76, top=0.82)
fig.savefig(OUT / "fig_cumloss.png", dpi=200)
plt.close(fig)

# ---- Figure 4: RMSE with and without sentiment ---------------------------
df = load()
test_dates = set(df.loc[df["split"] == "test", "Date"])


def rmse_runs(model, variant):
    out = []
    for f in sorted(glob.glob(str(PREDS / f"{model}__{variant}__s*.csv"))):
        p = pd.read_csv(f, parse_dates=["Date"]).merge(df[["Date", "target"]], on="Date")
        p = p[p["Date"].isin(test_dates)]
        out.append(np.sqrt(np.mean((p["target"] - p["y_pred"]) ** 2)) * 100)
    return np.array(out)


naive_rmse = np.sqrt(np.mean(y ** 2))
p_raw = {m: dm.loc[dm["comparison"] == f"{m}: sentiment vs no sentiment", "p"].item()
         for m in ("xgboost", "lstm", "tft")}
order = sorted(p_raw, key=p_raw.get)       # Holm step-down over the three tests
p_holm, run = {}, 0.0
for i, m in enumerate(order):
    run = max(run, min(1.0, (len(order) - i) * p_raw[m]))
    p_holm[m] = run

fig, ax = plt.subplots(figsize=(11, 5.4))
rows, ylab, yv = [], [], 0
for m, name in (("xgboost", "XGBoost"), ("lstm", "LSTM"), ("tft", "TFT")):
    ax.text(-0.33, yv + 0.55, name, transform=ax.get_yaxis_transform(), fontsize=13,
            weight="bold", color=INK)
    for v, lab, col, dot in (("nosent", "Without sentiment", GREY, "#dcdcd6"),
                             ("sent", "With sentiment", BLUE, "#9cc0ea")):
        r = rmse_runs(m, v)
        ax.scatter(r, [yv] * len(r), color=dot, s=45, zorder=2)
        ax.scatter(r.mean(), yv, color=col, s=260, zorder=3)
        ax.annotate(f"{r.mean():.3f}", (r.max(), yv), xytext=(9, 0),
                    textcoords="offset points", va="center", fontsize=11)
        ylab.append((yv, lab))
        yv -= 0.75
    ax.text(1.06, yv + 1.1, f"p = {p_raw[m]:.3f}\nHolm p = {p_holm[m]:.2f}",
            transform=ax.get_yaxis_transform(), va="center", fontsize=10.5, color=MUTED)
    yv -= 0.8
ax.axvline(naive_rmse, color="#777777", ls="--", lw=1.4)
ax.text(naive_rmse, 0.75, f" Naive forecast {naive_rmse:.3f}%", color=MUTED, fontsize=11)
ax.text(1.06, 0.75, "DM p-value", transform=ax.get_yaxis_transform(), color=MUTED, fontsize=11)
ax.set_yticks([p for p, _ in ylab], [l for _, l in ylab])
ax.tick_params(left=False)
ax.set_ylim(yv + 0.6, 1.1)
ax.set_xlabel("Return RMSE (%)")
ax.grid(axis="x", color="#e6e6e6")
title(ax, "No model beats the random walk, with or without sentiment",
      "Return RMSE on the test set (%), lower is better. Small dots: the 5 seeds; large dot: their mean.")
fig.subplots_adjust(left=0.25, right=0.80, top=0.83, bottom=0.12)
fig.savefig(OUT / "fig_rmse.png", dpi=200)
plt.close(fig)

# ---- Figure 5: price forecast --------------------------------------------
d1 = pred["Date"].shift(-1)                      # close being forecast
d1.iloc[-1] = pred["Date"].iloc[-1] + pd.tseries.offsets.BDay(1)
mae_t = np.mean(np.abs(pred["actual_close"] - pred["tft_sent_close"]))
mae_n = np.mean(np.abs(pred["actual_close"] - pred["naive_none_close"]))
fig, ax = plt.subplots(figsize=(11, 5.0))
ax.plot(d1, pred["actual_close"], color=GREY, lw=3)
ax.plot(d1, pred["tft_sent_close"], color=BLUE, lw=1.6)
for col, lab, c, w in (("tft_sent_close", "TFT forecast", BLUE, "bold"),
                       ("actual_close", "Actual close", GREY, "normal")):
    ax.scatter(d1.iloc[-1], pred[col].iloc[-1], color=c, s=40, zorder=4)
    ax.annotate(lab, (d1.iloc[-1], pred[col].iloc[-1]), xytext=(14, 0),
                textcoords="offset points", va="center", fontsize=11, weight=w,
                color=INK if w == "bold" else MUTED, annotation_clip=False)
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:.0f}"))
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.grid(axis="y", color="#e6e6e6")
ax.tick_params(left=False)
title(ax, "The TFT price forecast tracks the actual close, but one day late",
      f"AAPL close and TFT forecast (with sentiment, mean of 5 seeds), USD. "
      f"Mean absolute error: TFT \\${mae_t:.2f}, naive \\${mae_n:.2f}")
fig.subplots_adjust(right=0.84, top=0.83)
fig.savefig(OUT / "fig_price.png", dpi=200)
plt.close(fig)

print({k: round(c[-1], 2) for k, c in cum.items()})
print("holm", {k: round(v, 3) for k, v in p_holm.items()}, "MAE tft/naive", round(mae_t, 3), round(mae_n, 3))
print(f"Saved figures to {OUT}")
