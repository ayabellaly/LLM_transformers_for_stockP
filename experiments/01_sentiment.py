"""
Step 1: score every headline in data/raw/news.csv with FinBERT and
aggregate to one row per calendar day.

Per headline we keep the class probabilities, and use
    score = P(positive) - P(negative)   (range -1..1)
which carries more information than the hard label alone.

Output: data/processed/fnspid_daily_sentiment.csv
    date, sent_mean, news_count
"""

from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
NEWS = ROOT / "data" / "raw" / "news.csv"
OUT_ARTICLES = ROOT / "data" / "processed" / "fnspid_sentiment.csv"
OUT_DAILY = ROOT / "data" / "processed" / "fnspid_daily_sentiment.csv"

MODEL = "ProsusAI/finbert"
BATCH = 64

news = pd.read_csv(NEWS)
news["headline"] = news["headline"].astype(str)
print(f"{len(news)} headlines")

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
labels = [model.config.id2label[i].lower() for i in range(3)]

probs = []
with torch.no_grad():
    for i in range(0, len(news), BATCH):
        batch = news["headline"].iloc[i:i + BATCH].tolist()
        enc = tok(batch, padding=True, truncation=True, max_length=64,
                  return_tensors="pt")
        probs.append(torch.softmax(model(**enc).logits, dim=-1))
        if (i // BATCH) % 20 == 0:
            print(f"  {i + len(batch)}/{len(news)}")

p = torch.cat(probs).numpy()
for j, name in enumerate(labels):
    news[f"p_{name}"] = p[:, j]
news["score"] = news["p_positive"] - news["p_negative"]
news["date"] = pd.to_datetime(news["datetime"], unit="s").dt.normalize()
news.to_csv(OUT_ARTICLES, index=False)

daily = (news.groupby("date")
             .agg(sent_mean=("score", "mean"), news_count=("score", "size"))
             .reset_index())
daily.to_csv(OUT_DAILY, index=False)
print(daily.describe())
print(f"Saved {OUT_DAILY}")
