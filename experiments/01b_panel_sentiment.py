"""
Step 1 (panel): FinBERT-score the FNSPID headlines of each panel ticker
and aggregate to one row per calendar day. Same scoring as 01_sentiment.py:
score = P(positive) - P(negative).

Usage: python experiments/01b_panel_sentiment.py AAPL MSFT ...
Input : data/raw/fnspid/nasdaq/<TICKER>.csv        (nasdaq_exteral_data.csv blocks)
        data/raw/fnspid/all_external/<TICKER>.csv  (All_external.csv blocks)
        data/raw/fnspid/headlines_2018_2023.csv.gz (optional full All_external pass)
Output: data/processed/panel_sentiment/<TICKER>_articles.csv
        data/processed/panel_sentiment/<TICKER>_daily.csv  (date, sent_mean, news_count)
"""

import sys
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "data" / "raw" / "fnspid" / "headlines_2018_2023.csv.gz"
OUT = ROOT / "data" / "processed" / "panel_sentiment"
OUT.mkdir(parents=True, exist_ok=True)
MODEL, BATCH = "ProsusAI/finbert", 64

tickers = [t.upper() for t in sys.argv[1:]]
todo = [t for t in tickers if not (OUT / f"{t}_daily.csv").exists()]
if not todo:
    raise SystemExit("All tickers already scored")

parts = []
if SRC.exists():
    for chunk in pd.read_csv(SRC, chunksize=1_000_000, dtype={"ticker": str}):
        parts.append(chunk[chunk["ticker"].isin(todo)])
# per-ticker blocks fetched by src/fnspid_range_fetch.py
for t in todo:
    for sub in ("nasdaq", "all_external"):
        p = ROOT / "data" / "raw" / "fnspid" / sub / f"{t}.csv"
        if p.exists():
            parts.append(pd.read_csv(p, dtype={"ticker": str}))
news_all = pd.concat(parts)
news_all = news_all[(news_all["datetime"] >= 1514764800)      # 2018-01-01
                    & (news_all["datetime"] < 1704067200)]     # 2024-01-01

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
labels = [model.config.id2label[i].lower() for i in range(3)]

for t in todo:
    news = (news_all[news_all["ticker"] == t]
            .drop_duplicates(["headline", "datetime"])
            .sort_values("datetime").reset_index(drop=True))
    news["headline"] = news["headline"].astype(str)
    print(f"{t}: {len(news)} headlines", flush=True)
    if news.empty:
        continue
    probs = []
    with torch.no_grad():
        for i in range(0, len(news), BATCH):
            enc = tok(news["headline"].iloc[i:i + BATCH].tolist(), padding=True,
                      truncation=True, max_length=64, return_tensors="pt")
            probs.append(torch.softmax(model(**enc).logits, dim=-1))
    p = torch.cat(probs).numpy()
    for j, name in enumerate(labels):
        news[f"p_{name}"] = p[:, j]
    news["score"] = news["p_positive"] - news["p_negative"]
    news["date"] = pd.to_datetime(news["datetime"], unit="s").dt.normalize()
    news.to_csv(OUT / f"{t}_articles.csv", index=False)
    daily = (news.groupby("date")
                 .agg(sent_mean=("score", "mean"), news_count=("score", "size"))
                 .reset_index())
    daily.to_csv(OUT / f"{t}_daily.csv", index=False)
    print(f"  saved {t}: {len(daily)} days with news", flush=True)
