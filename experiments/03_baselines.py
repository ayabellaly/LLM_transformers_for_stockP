"""
Step 3: deterministic baselines (one run each).

- naive : y_hat = 0  -> tomorrow's price = today's price (random walk)
- drift : y_hat = mean training return (always predicts "up")
- arima : ARIMA(p,0,q) on daily log returns, order chosen by AIC on the
          training set, parameters frozen, then rolled forward one step
          at a time (each forecast uses only past returns).
"""

import itertools
import warnings

import numpy as np
from statsmodels.tsa.arima.model import ARIMA

from common import RESULTS, load, save_preds

warnings.filterwarnings("ignore")
df = load()
test = df[df["split"] == "test"]

save_preds("naive", "none", 0, test["Date"], np.zeros(len(test)))
drift = df.loc[df["split"] == "train", "target"].mean()
save_preds("drift", "none", 0, test["Date"], np.full(len(test), drift))

# series of returns: r[0] = ret_1 of first row, r[i+1] = target of row i
r = np.concatenate([[df["ret_1"].iloc[0]], df["target"].values]) * 100
n_train = int((df["split"] == "train").sum())

best = None
for p, q in itertools.product(range(4), range(4)):
    try:
        res = ARIMA(r[:n_train + 1], order=(p, 0, q), trend="c").fit()
    except Exception:
        continue
    if best is None or res.aic < best[0]:
        best = (res.aic, (p, q), res)
aic, (p, q), res = best
print(f"ARIMA order ({p},0,{q}), AIC {aic:.1f}")

full = res.apply(r)                    # same parameters, all data
one_step = full.predict()               # one_step[i] = E[r_i | r_<i]
pred = one_step[1:] / 100               # forecast of target of row i
save_preds("arima", "none", 0, test["Date"], pred[test.index])
with open(RESULTS / "arima_order.txt", "w") as f:
    f.write(f"ARIMA({p},0,{q}) AIC={aic:.2f}\n")
print("Saved naive, drift, arima predictions")
