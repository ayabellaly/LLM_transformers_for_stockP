"""
Shared data, split and metric code for the experiments.

Task: at the close of day t, forecast the next-day log return
    y_t = ln(C_{t+1} / C_t)
and turn it into a price forecast  C_hat_{t+1} = C_t * exp(y_hat_t).
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

SEEDS = [0, 1, 2, 3, 4]
WINDOW = 60  # look-back for sequence models

# Rolling-origin evaluation (multi-stock extension): expanding training
# window, the quarter before the test quarter is the validation set, and
# the four test quarters together cover all of 2023.
#            train_end      val_end        test_end
FOLDS = {
    1: ("2022-09-30", "2022-12-31", "2023-03-31"),
    2: ("2022-12-31", "2023-03-31", "2023-06-30"),
    3: ("2023-03-31", "2023-06-30", "2023-09-30"),
    4: ("2023-06-30", "2023-09-30", "2023-12-31"),
}

# News alignment rule (EXP_NEWS_RULE):
#   "prior"   (default) row t uses only news dated strictly before trading
#             day t, so every headline is public before the forecast is made
#             at the close of day t. FNSPID dates articles to the UTC calendar
#             day without an intraday time, so a headline dated t may appear
#             after the close of t and must not be used for the forecast made
#             at that close.
#   "sameday" original alignment (news dated t used on row t); kept only to
#             reproduce the first version of the results. It lets headlines
#             published after the close of t enter the forecast made at t.
NEWS_RULE = os.environ.get("EXP_NEWS_RULE", "prior")
assert NEWS_RULE in ("prior", "sameday"), NEWS_RULE
SUFFIX = "" if NEWS_RULE == "sameday" else "_prior"

# EXP_TICKER / EXP_FOLD select one (stock, fold) of the panel experiment.
# Without them every script runs the original single-split AAPL study.
TICKER = os.environ.get("EXP_TICKER")
FOLD = int(os.environ.get("EXP_FOLD", "0"))

if TICKER is None:
    TICKER = "AAPL"
    DATASET = ROOT / "data" / "processed" / f"experiment_dataset{SUFFIX}.csv"
    RESULTS = ROOT / "experiments" / f"results{SUFFIX}"
    # Chronological split (dates are the forecast origin t)
    TRAIN_END, VAL_END, TEST_END = "2022-12-31", "2023-05-31", "2023-12-31"
else:
    DATASET = ROOT / "data" / "processed" / f"panel{SUFFIX}" / f"{TICKER}.csv"
    RESULTS = ROOT / "experiments" / f"results{SUFFIX}" / "panel" / TICKER / f"fold{FOLD}"
    # FOLD 0 = no fold selected (dataset building): keep everything to 2023
    TRAIN_END, VAL_END, TEST_END = FOLDS.get(FOLD, (None, None, "2023-12-31"))
SINGLE = TICKER == "AAPL" and FOLD == 0 and "EXP_TICKER" not in os.environ
PRICES = (ROOT / "data" / "raw" / "AAPL.csv" if SINGLE
          else ROOT / "data" / "raw" / "prices" / f"{TICKER}.csv")
DAILY_SENT = (ROOT / "data" / "processed" / "fnspid_daily_sentiment.csv"
              if SINGLE
              else ROOT / "data" / "processed" / "panel_sentiment" / f"{TICKER}_daily.csv")

PREDS = RESULTS / "preds"
PREDS.mkdir(parents=True, exist_ok=True)

PRICE_FEATURES = [
    "ret_1", "ret_5", "ret_20", "vol_20", "rsi_14", "macd_hist",
    "dist_sma20", "dist_ema20", "bb_pos", "atr_pct", "hl_range",
    "vol_chg", "vol_z20",
]
SENT_FEATURES = ["sent_mean", "sent_ema5", "news_count", "has_news"]


def features(with_sentiment):
    return PRICE_FEATURES + (SENT_FEATURES if with_sentiment else [])


def load():
    df = pd.read_csv(DATASET, parse_dates=["Date"])
    df = df[df["Date"] <= TEST_END].reset_index(drop=True)
    df["split"] = np.where(df["Date"] <= TRAIN_END, "train",
                  np.where(df["Date"] <= VAL_END, "val", "test"))
    return df


def scaled(df, cols):
    """Standardise cols with mean/std from the training rows only."""
    out = df.copy()
    tr = df[df["split"] == "train"]
    mu, sd = tr[cols].mean(), tr[cols].std(ddof=0).replace(0, 1)
    out[cols] = (df[cols] - mu) / sd
    return out


def save_preds(name, variant, seed, dates, y_pred):
    pd.DataFrame({"Date": pd.to_datetime(dates), "y_pred": np.asarray(y_pred)}) \
      .to_csv(PREDS / f"{name}__{variant}__s{seed}.csv", index=False)
