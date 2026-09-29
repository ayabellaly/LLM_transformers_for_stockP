from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ============================================================
# Project paths
# ============================================================

project_root = Path(__file__).resolve().parent.parent

input_file = (
    project_root
    / "data"
    / "processed"
    / "merged_dataset.csv"
)

output_dir = (
    project_root
    / "data"
    / "processed"
)


# ============================================================
# Load dataset
# ============================================================

df = pd.read_csv(input_file)

print("Original shape:", df.shape)


# ============================================================
# Date
# ============================================================

df["Date"] = pd.to_datetime(
    df["Date"],
    errors="coerce"
)

df = df.dropna(subset=["Date"])

df = df.sort_values("Date").reset_index(drop=True)


# ============================================================
# Remove rows containing NaN
# ============================================================

df = df.dropna().reset_index(drop=True)

print("After removing NaN:", df.shape)


# ============================================================
# Add TFT identifiers
# ============================================================

df["time_idx"] = range(len(df))

df["stock"] = "AAPL"


# ============================================================
# Features
# ============================================================

features = [
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "SMA20",
    "EMA20",
    "RSI",
    "MACD",
    "MACD_SIGNAL",
    "BB_UPPER",
    "BB_LOWER",
    "ATR",
    "OBV",
    "RETURN",
    "VOLATILITY",
    "sentiment_score"
]


# ============================================================
# Chronological split
# ============================================================

n = len(df)

train_end = int(n * 0.70)
validation_end = int(n * 0.85)

train = df.iloc[:train_end].copy()
validation = df.iloc[train_end:validation_end].copy()
test = df.iloc[validation_end:].copy()


print("\n===================================")
print("CHRONOLOGICAL SPLIT")
print("===================================")

print("Total:", len(df))
print("Train:", len(train))
print("Validation:", len(validation))
print("Test:", len(test))

print("\nTrain dates:")
print(train["Date"].min(), "→", train["Date"].max())

print("\nValidation dates:")
print(validation["Date"].min(), "→", validation["Date"].max())

print("\nTest dates:")
print(test["Date"].min(), "→", test["Date"].max())


# ============================================================
# Scaling
# ============================================================

scaler = StandardScaler()

# IMPORTANT:
# Fit ONLY on training data
scaler.fit(train[features])

# Transform all datasets using the training scaler
train[features] = scaler.transform(
    train[features]
)

validation[features] = scaler.transform(
    validation[features]
)

test[features] = scaler.transform(
    test[features]
)


# ============================================================
# Save datasets
# ============================================================

output_dir.mkdir(
    parents=True,
    exist_ok=True
)

train_file = output_dir / "train.csv"
validation_file = output_dir / "validation.csv"
test_file = output_dir / "test.csv"

train.to_csv(
    train_file,
    index=False
)

validation.to_csv(
    validation_file,
    index=False
)

test.to_csv(
    test_file,
    index=False
)


# ============================================================
# Final information
# ============================================================

print("\n===================================")
print("PREPROCESSING COMPLETED")
print("===================================")

print("\nFiles created:")

print(train_file)
print(validation_file)
print(test_file)

print("\nTrain shape:", train.shape)
print("Validation shape:", validation.shape)
print("Test shape:", test.shape)