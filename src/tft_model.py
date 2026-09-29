from pathlib import Path

import torch
from pytorch_forecasting import TemporalFusionTransformer
from pytorch_forecasting.metrics import QuantileLoss


# ============================================================
# Paths
# ============================================================

project_root = Path(__file__).resolve().parent.parent


# ============================================================
# Import the datasets created previously
# ============================================================

from tft_dataset import (
    training_dataset,
    validation_dataset,
)


# ============================================================
# TFT model
# ============================================================

tft = TemporalFusionTransformer.from_dataset(
    training_dataset,

    # Size of hidden layers
    hidden_size=32,

    # Number of attention heads
    attention_head_size=4,

    # Dropout
    dropout=0.1,

    # Hidden size of continuous variable processing
    hidden_continuous_size=16,

    # Learning rate
    learning_rate=0.001,

    # Loss function
    loss=QuantileLoss(),

    # Logging
    log_interval=10,

    # Log validation examples
    log_val_interval=1,

    # Reduce unnecessary metrics for now
    reduce_on_plateau_patience=4,
)


# ============================================================
# Print model information
# ============================================================

print("\n========================================")
print("TFT MODEL CREATED SUCCESSFULLY")
print("========================================")

print(tft)

print("\nNumber of parameters:")

print(
    sum(
        p.numel()
        for p in tft.parameters()
        if p.requires_grad
    )
)