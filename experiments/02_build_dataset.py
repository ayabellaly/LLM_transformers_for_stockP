"""
Step 2: build one tidy table with stationary price features, daily
news sentiment and the next-day log-return target.

News is aligned with common.NEWS_RULE. Under the default "prior" rule a
headline dated d (UTC calendar day) is assigned to the first trading day
strictly after d, so every feature on row t is known at the close of day t.
Weekend and holiday news therefore enters on the next trading day.
"""

import numpy as np
import pandas as pd
import ta

from common import DAILY_SENT, DATASET, NEWS_RULE, PRICES, TEST_END

raw = pd.read_csv(PRICES, header=[0, 1])
raw.columns = raw.columns.get_level_values(0)
raw = raw.rename(columns={"Price": "Date"}).iloc[1:]
df = raw[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
df["Date"] = pd.to_datetime(df["Date"])
for c in ["Open", "High", "Low", "Close", "Volume"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna().sort_values("Date").reset_index(drop=True)

c = df["Close"]
logret = np.log(c).diff()

# ---- price features (all stationary) ------------------------------
df["ret_1"] = logret
df["ret_5"] = np.log(c / c.shift(5))
df["ret_20"] = np.log(c / c.shift(20))
df["vol_20"] = logret.rolling(20).std()
df["rsi_14"] = ta.momentum.rsi(c, window=14) / 100
df["macd_hist"] = ta.trend.macd_diff(c) / c
df["dist_sma20"] = c / ta.trend.sma_indicator(c, 20) - 1
df["dist_ema20"] = c / ta.trend.ema_indicator(c, 20) - 1
hi, lo = ta.volatility.bollinger_hband(c), ta.volatility.bollinger_lband(c)
df["bb_pos"] = (c - lo) / (hi - lo)
df["atr_pct"] = ta.volatility.average_true_range(df["High"], df["Low"], c) / c
df["hl_range"] = (df["High"] - df["Low"]) / c
df["vol_chg"] = np.log(df["Volume"]).diff()
df["vol_z20"] = ((df["Volume"] - df["Volume"].rolling(20).mean())
                 / df["Volume"].rolling(20).std())

# ---- target -------------------------------------------------------
df["target"] = logret.shift(-1)          # ln(C_{t+1}/C_t)
df["next_close"] = c.shift(-1)

# ---- sentiment ----------------------------------------------------
sent = pd.read_csv(DAILY_SENT, parse_dates=["date"])
trading_days = df["Date"].values
# "left": first trading day >= news date (same-day news allowed)
# "right": first trading day > news date (only news dated before day t)
side = "right" if NEWS_RULE == "prior" else "left"
idx = np.searchsorted(trading_days, sent["date"].values, side=side)
sent = sent[idx < len(trading_days)].copy()
sent["Date"] = trading_days[idx[idx < len(trading_days)]]
sent["w"] = sent["sent_mean"] * sent["news_count"]
per_day = sent.groupby("Date").agg(w=("w", "sum"), n=("news_count", "sum"))
per_day["sent_mean"] = per_day["w"] / per_day["n"]

df = df.merge(per_day[["sent_mean", "n"]], left_on="Date", right_index=True,
              how="left")
df["has_news"] = df["n"].notna().astype(float)
df["news_count"] = np.log1p(df["n"].fillna(0))
df["sent_mean"] = df["sent_mean"].fillna(0.0)
# smoothed sentiment: decays towards 0 on days without news
df["sent_ema5"] = df["sent_mean"].ewm(span=5, adjust=False).mean()
df = df.drop(columns="n")

df = df[df["Date"] <= TEST_END].dropna().reset_index(drop=True)
DATASET.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(DATASET, index=False)

print(df.shape, df["Date"].min().date(), "->", df["Date"].max().date())
print("Days with news by year:")
print(df.groupby(df["Date"].dt.year)["has_news"].agg(["sum", "size"]))
print(f"Saved {DATASET}")
