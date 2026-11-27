"""
Step 4: XGBoost on the features of day t plus 5 lagged returns,
with and without sentiment, 5 seeds each.
"""

import numpy as np
import xgboost as xgb

from common import SEEDS, features, load, save_preds

df = load()
for k in range(1, 6):
    df[f"ret_lag{k}"] = df["ret_1"].shift(k)
df = df.dropna().reset_index(drop=True)
lags = [f"ret_lag{k}" for k in range(1, 6)]

for with_sent in (False, True):
    variant = "sent" if with_sent else "nosent"
    cols = features(with_sent) + lags
    tr, va, te = (df[df["split"] == s] for s in ("train", "val", "test"))
    for seed in SEEDS:
        model = xgb.XGBRegressor(
            n_estimators=1000, max_depth=3, learning_rate=0.02,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            reg_lambda=1.0, random_state=seed, early_stopping_rounds=50,
        )
        model.fit(tr[cols], tr["target"] * 100,
                  eval_set=[(va[cols], va["target"] * 100)], verbose=False)
        pred = model.predict(te[cols]) / 100
        save_preds("xgboost", variant, seed, te["Date"], pred)
        print(variant, seed, "best iter", model.best_iteration)
