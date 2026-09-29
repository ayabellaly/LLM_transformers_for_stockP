from pathlib import Path

import pandas as pd
import numpy as np
import torch

from pytorch_forecasting import TimeSeriesDataSet
from pytorch_forecasting.models import TemporalFusionTransformer

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)


# ============================================================
# PATHS
# ============================================================

project_root = Path(__file__).resolve().parent.parent

test_file = project_root / "data" / "processed" / "test.csv"

checkpoint_file = (
    project_root
    / "models"
    / "tft-epoch=10-val_loss=0.1096.ckpt"
)

output_file = (
    project_root
    / "data"
    / "processed"
    / "tft_test_predictions.csv"
)


# ============================================================
# LOAD TEST DATA
# ============================================================

test = pd.read_csv(test_file)

test["Date"] = pd.to_datetime(test["Date"])

test = test.sort_values("time_idx").reset_index(drop=True)

print("Test shape:", test.shape)

print("\nTest dates:")
print(test["Date"].min(), "→", test["Date"].max())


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
# CREATE TEST DATASET
# ============================================================

# We need the same dataset structure used during training.
#
# Therefore, we recreate the training dataset using train.csv
# and then use from_dataset() for the test data.

train_file = project_root / "data" / "processed" / "train.csv"

train = pd.read_csv(train_file)

train["Date"] = pd.to_datetime(train["Date"])

train = train.sort_values("time_idx").reset_index(drop=True)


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

    add_relative_time_idx=True,

    add_target_scales=True,

    add_encoder_length=True
)


# ============================================================
# TEST DATASET
# ============================================================

test_dataset = TimeSeriesDataSet.from_dataset(

    training_dataset,

    test,

    predict=False,

    stop_randomization=True
)


test_dataloader = test_dataset.to_dataloader(

    train=False,

    batch_size=64,

    num_workers=0
)


print("\n========================================")
print("TEST DATASET CREATED")
print("========================================")

print("Test samples:", len(test_dataset))


# ============================================================
# LOAD TRAINED TFT MODEL
# ============================================================

print("\n========================================")
print("LOADING BEST TFT MODEL")
print("========================================")

print(checkpoint_file)

tft = TemporalFusionTransformer.load_from_checkpoint(
    checkpoint_file
)

tft.eval()


# ============================================================
# PREDICTION
# ============================================================

print("\n========================================")
print("GENERATING TEST PREDICTIONS")
print("========================================")

predictions = tft.predict(
    test_dataloader,
    mode="prediction"
)


# Convert tensor → numpy

if isinstance(predictions, torch.Tensor):
    predictions = predictions.detach().cpu().numpy()


predictions = np.asarray(predictions)


# Flatten

predictions = predictions.reshape(-1)


print("Predictions generated:", len(predictions))


# ============================================================
# ACTUAL VALUES
# ============================================================

# Because prediction mode predicts one timestep per sample,
# the corresponding target values are the final target of
# each prediction window.

actual_values = []

for batch in test_dataloader:

    x, y = batch

    target = y[0]

    if isinstance(target, torch.Tensor):
        target = target.detach().cpu().numpy()

    target = np.asarray(target)

    actual_values.extend(
        target.reshape(-1)
    )


actual_values = np.asarray(actual_values)


# ============================================================
# ALIGN LENGTHS
# ============================================================

n = min(
    len(predictions),
    len(actual_values)
)

predictions = predictions[:n]

actual_values = actual_values[:n]


print("Actual values:", len(actual_values))
print("Predictions:", len(predictions))


# ============================================================
# METRICS
# ============================================================

mse = mean_squared_error(
    actual_values,
    predictions
)

rmse = np.sqrt(mse)

mae = mean_absolute_error(
    actual_values,
    predictions
)

r2 = r2_score(
    actual_values,
    predictions
)


# ============================================================
# DIRECTIONAL ACCURACY
# ============================================================

if len(actual_values) > 1:

    actual_direction = np.sign(
        np.diff(actual_values)
    )

    predicted_direction = np.sign(
        np.diff(predictions)
    )

    directional_accuracy = (
        np.mean(
            actual_direction == predicted_direction
        )
        * 100
    )

else:

    directional_accuracy = np.nan


# ============================================================
# RESULTS
# ============================================================

print("\n========================================")
print("TFT TEST RESULTS")
print("========================================")

print(f"MSE  : {mse:.6f}")
print(f"RMSE : {rmse:.6f}")
print(f"MAE  : {mae:.6f}")
print(f"R²   : {r2:.6f}")

print(
    f"Directional Accuracy : "
    f"{directional_accuracy:.2f}%"
)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

result = pd.DataFrame({

    "Actual_Close": actual_values,

    "Predicted_Close": predictions

})


output_file.parent.mkdir(
    parents=True,
    exist_ok=True
)

result.to_csv(
    output_file,
    index=False
)


print("\n========================================")
print("TEST COMPLETED")
print("========================================")

print("Predictions saved to:")

print(output_file)