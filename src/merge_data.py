from pathlib import Path
import pandas as pd

# -----------------------------
# Project paths
# -----------------------------
project_root = Path(__file__).resolve().parent.parent

tech_path = project_root / "data" / "processed" / "technical_indicators.csv"
sentiment_path = project_root / "data" / "processed" / "daily_sentiment.csv"

# -----------------------------
# Load datasets
# -----------------------------
tech = pd.read_csv(tech_path)
sentiment = pd.read_csv(sentiment_path)

# -----------------------------
# Convert dates
# -----------------------------
tech["Date"] = pd.to_datetime(
    tech["Date"],
    format="%Y-%m-%d",
    errors="coerce"
)

sentiment["date"] = pd.to_datetime(
    sentiment["date"],
    errors="coerce"
)

# Remove invalid rows
tech = tech.dropna(subset=["Date"])
sentiment = sentiment.dropna(subset=["date"])

# -----------------------------
# Merge
# -----------------------------
merged = pd.merge(
    tech,
    sentiment,
    left_on="Date",
    right_on="date",
    how="left"
)

merged.drop(columns=["date"], inplace=True)

# Fill missing sentiment with neutral
merged["sentiment_score"] = merged["sentiment_score"].fillna(0)

# -----------------------------
# Save
# -----------------------------
output = project_root / "data" / "processed" / "merged_dataset.csv"

merged.to_csv(output, index=False)

print("Merged dataset created successfully!")
print(merged.head())

print(f"\nSaved to:\n{output}")