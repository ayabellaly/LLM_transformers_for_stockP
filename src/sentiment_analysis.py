from pathlib import Path
import pandas as pd
from transformers import pipeline

# -----------------------------
# Load FinBERT model
# -----------------------------
print("Loading FinBERT...")

classifier = pipeline(
    "text-classification",
    model="ProsusAI/finbert",
    tokenizer="ProsusAI/finbert"
)

# -----------------------------
# Read news.csv
# -----------------------------
project_root = Path(__file__).resolve().parent.parent

news_path = project_root / "data" / "raw" / "news.csv"

df = pd.read_csv(news_path)

print(f"\nLoaded {len(df)} news articles.")

# -----------------------------
# Analyze each headline
# -----------------------------
labels = []
scores = []

for headline in df["headline"]:

    result = classifier(str(headline))[0]

    labels.append(result["label"])
    scores.append(result["score"])

df["sentiment"] = labels
df["confidence"] = scores

# -----------------------------
# Convert sentiment to numeric
# -----------------------------
mapping = {
    "positive": 1,
    "neutral": 0,
    "negative": -1
}

df["sentiment_score"] = df["sentiment"].map(mapping)

# -----------------------------
# Convert timestamp to date
# -----------------------------
df["date"] = pd.to_datetime(df["datetime"], unit="s").dt.date

# -----------------------------
# Save article-level sentiment
# -----------------------------
processed_dir = project_root / "data" / "processed"
processed_dir.mkdir(parents=True, exist_ok=True)

article_file = processed_dir / "sentiment.csv"

df.to_csv(article_file, index=False)

print(f"\nSaved article sentiment to:\n{article_file}")

# -----------------------------
# Aggregate by day
# -----------------------------
daily = (
    df.groupby("date")["sentiment_score"]
      .mean()
      .reset_index()
)

daily_file = processed_dir / "daily_sentiment.csv"

daily.to_csv(daily_file, index=False)

print(f"Saved daily sentiment to:\n{daily_file}")

print("\nDaily sentiment preview:")
print(daily.head())