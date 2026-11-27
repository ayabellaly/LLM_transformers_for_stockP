"""
Step 7: score every model on the test period.

Return metrics : MAE, RMSE (in %), out-of-sample R2 vs the zero forecast,
                 directional accuracy (sign of predicted vs actual return)
Price metrics  : C_hat_{t+1} = C_t * exp(y_hat); MAE, RMSE, MSE, R2, MAPE
Tests          : Diebold-Mariano (squared error, Harvey small-sample
                 correction), Pesaran-Timmermann for direction.

Seeded models are scored per seed (mean +/- std); tests use the
seed-averaged forecast.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from common import PREDS, RESULTS, load

df = load()
test = df[df["split"] == "test"].set_index("Date")
y = test["target"].values
c_t = test["Close"].values
c_next = test["next_close"].values


def metrics(pred):
    p_hat = c_t * np.exp(pred)
    err_r, err_p = (pred - y) * 100, p_hat - c_next
    nz = pred != 0
    da = (np.sign(pred[nz]) == np.sign(y[nz])).mean() * 100 if nz.any() else np.nan
    return {
        "ret_MAE_%": np.abs(err_r).mean(),
        "ret_RMSE_%": np.sqrt((err_r ** 2).mean()),
        "ret_R2_oos_%": (1 - ((pred - y) ** 2).sum() / (y ** 2).sum()) * 100,
        "dir_acc_%": da,
        "price_MAE": np.abs(err_p).mean(),
        "price_RMSE": np.sqrt((err_p ** 2).mean()),
        "price_MSE": (err_p ** 2).mean(),
        "price_R2": 1 - (err_p ** 2).sum() / ((c_next - c_next.mean()) ** 2).sum(),
        "price_MAPE_%": (np.abs(err_p) / c_next).mean() * 100,
    }


def dm_test(e1, e2):
    """H0: equal accuracy. Negative stat = model 1 more accurate."""
    d = e1 ** 2 - e2 ** 2
    n = len(d)
    stat = d.mean() / np.sqrt(d.var(ddof=0) / n)
    stat *= np.sqrt((n - 1) / n)  # HLN correction, h = 1
    return stat, 2 * stats.t.sf(abs(stat), df=n - 1)


def pt_test(pred):
    """Pesaran-Timmermann: is the direction forecast better than chance?"""
    a, f = (y > 0).astype(float), (pred > 0).astype(float)
    n = len(a)
    p_hat, pa, pf = (a == f).mean(), a.mean(), f.mean()
    p_star = pa * pf + (1 - pa) * (1 - pf)
    v_hat = p_star * (1 - p_star) / n
    v_star = ((2 * pa - 1) ** 2 * pf * (1 - pf) / n
              + (2 * pf - 1) ** 2 * pa * (1 - pa) / n
              + 4 * pa * pf * (1 - pa) * (1 - pf) / n ** 2)
    if v_hat - v_star <= 0:
        return np.nan, np.nan
    s = (p_hat - p_star) / np.sqrt(v_hat - v_star)
    return s, stats.norm.sf(s)


# ---- load predictions --------------------------------------------
runs = {}
for path in sorted(PREDS.glob("*.csv")):
    name, variant, seed = path.stem.split("__")
    p = pd.read_csv(path, parse_dates=["Date"]).set_index("Date")["y_pred"]
    runs.setdefault((name, variant), []).append(p.reindex(test.index).values)

order = ["naive", "drift", "arima", "xgboost", "lstm", "tft"]
rows, ens = [], {}
for (name, variant), preds in sorted(runs.items(),
                                     key=lambda k: (order.index(k[0][0]), k[0][1])):
    preds = np.array(preds)
    assert not np.isnan(preds).any(), (name, variant)
    ens[(name, variant)] = preds.mean(0)
    per_seed = pd.DataFrame([metrics(p) for p in preds])
    row = {"model": name, "sentiment": variant, "runs": len(preds)}
    for k in per_seed:
        row[k] = per_seed[k].mean()
        row[k + "_sd"] = per_seed[k].std(ddof=1) if len(preds) > 1 else 0.0
    row["PT_stat"], row["PT_p"] = pt_test(ens[(name, variant)])
    rows.append(row)

table = pd.DataFrame(rows)
table.to_csv(RESULTS / "metrics.csv", index=False)

# ---- Diebold-Mariano tests ---------------------------------------
naive = ens[("naive", "none")]
dm_rows = []
for key, pred in ens.items():
    if key == ("naive", "none"):
        continue
    s, p = dm_test(pred - y, naive - y)
    dm_rows.append({"comparison": f"{key[0]}[{key[1]}] vs naive",
                    "DM": s, "p": p})
for name in ("xgboost", "lstm", "tft"):
    if (name, "sent") in ens and (name, "nosent") in ens:
        s, p = dm_test(ens[(name, "sent")] - y, ens[(name, "nosent")] - y)
        dm_rows.append({"comparison": f"{name}: sentiment vs no sentiment",
                        "DM": s, "p": p})
dm = pd.DataFrame(dm_rows)
dm.to_csv(RESULTS / "dm_tests.csv", index=False)

# ---- per-seed price predictions for plotting ---------------------
plot = pd.DataFrame({"Date": test.index, "actual_close": c_next,
                     "actual_return": y})
for (name, variant), pred in ens.items():
    plot[f"{name}_{variant}_close"] = c_t * np.exp(pred)
    plot[f"{name}_{variant}_return"] = pred
plot.to_csv(RESULTS / "test_predictions.csv", index=False)

pd.set_option("display.width", 250, "display.max_columns", 40)
show = ["model", "sentiment", "runs", "ret_RMSE_%", "ret_RMSE_%_sd",
        "ret_R2_oos_%", "dir_acc_%", "dir_acc_%_sd", "PT_p",
        "price_MAE", "price_RMSE", "price_MSE", "price_R2", "price_MAPE_%"]
print(f"Test period {test.index.min().date()} -> {test.index.max().date()}, "
      f"{len(test)} days, up days {np.mean(y > 0) * 100:.1f}%\n")
print(table[show].round(4).to_string(index=False))
print("\nDiebold-Mariano (negative = first model more accurate):")
print(dm.round(4).to_string(index=False))
