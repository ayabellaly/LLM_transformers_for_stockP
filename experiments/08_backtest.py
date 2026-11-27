"""Out-of-sample backtest for the forecast experiments.

The forecast made at the close of day t is translated into a position for the
close-to-close return over the next day. Transaction costs are applied when
positions change.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from common import PREDS, RESULTS, load

COST_BPS = 10.0
COST = COST_BPS / 10_000
TRADING_DAYS = 252
THRESHOLDS = [0.0, 0.001, 0.0025, 0.005]


def performance(returns):
    returns = np.asarray(returns, dtype=float)
    equity = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(np.r_[1.0, equity])
    drawdown = np.r_[1.0, equity] / peak - 1
    mean = returns.mean()
    std = returns.std(ddof=1)
    return {
        "total_return_%": (equity[-1] - 1) * 100,
        "annualized_return_%": ((1 + returns).prod() ** (TRADING_DAYS / len(returns)) - 1) * 100,
        "annualized_volatility_%": std * np.sqrt(TRADING_DAYS) * 100,
        "sharpe_ratio": mean / std * np.sqrt(TRADING_DAYS) if std else np.nan,
        "max_drawdown_%": drawdown.min() * 100,
        "win_rate_%": np.mean(returns > 0) * 100,
    }


def run_strategy(prediction, realized, threshold, cost=COST):
    predicted = np.asarray(prediction, dtype=float)
    position = np.zeros(len(predicted))
    position[predicted > threshold] = 1.0
    position[predicted < -threshold] = -1.0

    turnover = np.abs(np.diff(np.r_[0.0, position])).sum()
    transaction_cost = np.abs(np.diff(np.r_[0.0, position])) * cost
    strategy_return = position * realized - transaction_cost

    return position, strategy_return, turnover


df = load()
test = df[df["split"] == "test"].set_index("Date")
realized = test["target"].values

runs = {}
for path in sorted(PREDS.glob("*.csv")):
    name, variant, seed = path.stem.split("__")
    pred = pd.read_csv(path, parse_dates=["Date"])
    pred = pred.set_index("Date")["y_pred"]
    runs.setdefault((name, variant), []).append(pred.reindex(test.index).values)

benchmarks = {
    "buy_and_hold": np.ones(len(test)),
}
ensemble = {}
for key, seeds in runs.items():
    values = np.asarray(seeds, dtype=float)
    assert np.isfinite(values).all(), key
    ensemble[key] = values.mean(axis=0)

metrics_rows = []
equity_frames = []
for threshold in THRESHOLDS:
    label = f"threshold_{threshold * 100:.2f}pct"
    equity = pd.DataFrame({"Date": test.index})
    equity["buy_and_hold"] = np.cumprod(1 + realized)

    for key in sorted(ensemble):
        name, variant = key
        position, strategy_return, turnover = run_strategy(
            ensemble[key], realized, threshold)
        metrics = performance(strategy_return)
        metrics_rows.append({
            "model": name,
            "sentiment": variant,
            "threshold_%": threshold * 100,
            "cost_bps": COST_BPS,
            "turnover_%": turnover * 100,
            **metrics,
        })
        equity[f"{name}_{variant}"] = np.cumprod(1 + strategy_return)

    buy_hold_metrics = performance(realized)
    metrics_rows.append({
        "model": "buy_and_hold",
        "sentiment": "none",
        "threshold_%": threshold * 100,
        "cost_bps": COST_BPS,
        "turnover_%": 100.0,
        **buy_hold_metrics,
    })
    equity.insert(0, "threshold", label)
    equity_frames.append(equity)

metrics = pd.DataFrame(metrics_rows)
metrics.to_csv(RESULTS / "backtest_metrics.csv", index=False)
pd.concat(equity_frames, ignore_index=True).to_csv(
    RESULTS / "backtest_equity_curves.csv", index=False)

print(f"Backtest period: {test.index.min().date()} to {test.index.max().date()}")
print(f"Transaction cost: {COST_BPS:.1f} bps per position change")
print("\nArticle-ready metrics (baseline threshold = 0%):")
baseline = metrics[np.isclose(metrics["threshold_%"], 0.0)]
print(baseline[[
    "model", "sentiment", "total_return_%", "annualized_return_%",
    "sharpe_ratio", "max_drawdown_%", "turnover_%"
]].round(4).to_string(index=False))
