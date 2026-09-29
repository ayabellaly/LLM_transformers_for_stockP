from pathlib import Path
import pandas as pd

from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer


# ============================================================
# PATHS
# ============================================================

project_root = Path(__file__).resolve().parent.parent

train_file = project_root / "data" / "processed" / "train.csv"
validation_file = project_root / "data" / "processed" / "validation.csv"


# ============================================================
# LOAD DATA
# ============================================================

train = pd.read_csv(train_file)
validation = pd.read_csv(validation_file)

train["Date"] = pd.to_datetime(train["Date"])
validation["Date"] = pd.to_datetime(validation["Date"])

train = train.sort_values("time_idx").reset_index(drop=True)
validation = validation.sort_values("time_idx").reset_index(drop=True)


print("Train shape:", train.shape)
print("Validation shape:", validation.shape)


# ============================================================
# TFT PARAMETERS
# ============================================================

MAX_ENCODER_LENGTH = 60
MAX_PREDICTION_LENGTH = 1


# ============================================================
# FEATURES
# ============================================================

known_reals = [
    "time_idx"
]

unknown_reals = [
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
# CREATE TRAINING DATASET
# ============================================================

training_dataset = TimeSeriesDataSet(

    train,

    time_idx="time_idx",

    target="Close",

    group_ids=["stock"],

    min_encoder_length=MAX_ENCODER_LENGTH,

    max_encoder_length=MAX_ENCODER_LENGTH,

    min_prediction_length=MAX_PREDICTION_LENGTH,

    max_prediction_length=MAX_PREDICTION_LENGTH,

    static_categoricals=[
        "stock"
    ],

    time_varying_known_reals=known_reals,

    time_varying_unknown_reals=unknown_reals,

    target_normalizer=GroupNormalizer(
        groups=["stock"]
    ),

    add_relative_time_idx=True,

    add_target_scales=True,

    add_encoder_length=True
)


# ============================================================
# CREATE VALIDATION DATASET
# ============================================================

# ============================================================
# CREATE VALIDATION DATASET
# ============================================================

validation_dataset = TimeSeriesDataSet.from_dataset(
    training_dataset,
    validation,
    predict=False,
    stop_randomization=True
)


# ============================================================
# DATALOADERS
# ============================================================

train_dataloader = training_dataset.to_dataloader(

    train=True,

    batch_size=64,

    num_workers=0
)


validation_dataloader = validation_dataset.to_dataloader(

    train=False,

    batch_size=64,

    num_workers=0
)


# ============================================================
# INFORMATION
# ============================================================

print("\n========================================")
print("TFT DATASET CREATED SUCCESSFULLY")
print("========================================")

print(
    "Training samples:",
    len(training_dataset)
)

print(
    "Validation samples:",
    len(validation_dataset)
)

print(
    "Encoder length:",
    MAX_ENCODER_LENGTH
)

print(
    "Prediction length:",
    MAX_PREDICTION_LENGTH
)

print(
    "Target:",
    "Close"
)

print("\nTrain DataLoader:", train_dataloader)
print("\nValidation DataLoader:", validation_dataloader)