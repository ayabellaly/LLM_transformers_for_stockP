from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

from pytorch_forecasting import TemporalFusionTransformer
from pytorch_forecasting.metrics import QuantileLoss

from tft_dataset import (
    training_dataset,
    train_dataloader,
    validation_dataloader,
)


# ============================================================
# PATHS
# ============================================================

project_root = Path(__file__).resolve().parent.parent

checkpoint_dir = project_root / "models"
checkpoint_dir.mkdir(parents=True, exist_ok=True)


# ============================================================
# CREATE TFT MODEL
# ============================================================

tft = TemporalFusionTransformer.from_dataset(
    training_dataset,

    learning_rate=0.001,

    hidden_size=32,

    attention_head_size=4,

    dropout=0.1,

    hidden_continuous_size=16,

    loss=QuantileLoss(),

    log_interval=10,

    reduce_on_plateau_patience=4,
)


# ============================================================
# CALLBACKS
# ============================================================

early_stop_callback = EarlyStopping(
    monitor="val_loss",
    min_delta=1e-4,
    patience=5,
    verbose=True,
    mode="min",
)


checkpoint_callback = ModelCheckpoint(
    dirpath=checkpoint_dir,
    filename="tft-{epoch:02d}-{val_loss:.4f}",
    monitor="val_loss",
    mode="min",
    save_top_k=1,
)


# ============================================================
# TRAINER
# ============================================================

trainer = pl.Trainer(
    max_epochs=30,

    accelerator="auto",

    devices=1,

    gradient_clip_val=0.1,

    callbacks=[
        early_stop_callback,
        checkpoint_callback,
    ],

    enable_model_summary=True,

    log_every_n_steps=10,
)


# ============================================================
# TRAIN MODEL
# ============================================================

print("\n========================================")
print("STARTING TFT TRAINING")
print("========================================")

trainer.fit(
    tft,
    train_dataloaders=train_dataloader,
    val_dataloaders=validation_dataloader,
)


# ============================================================
# RESULTS
# ============================================================

print("\n========================================")
print("TFT TRAINING COMPLETED")
print("========================================")

print("\nBest model:")
print(checkpoint_callback.best_model_path)

print("\nBest validation loss:")
print(checkpoint_callback.best_model_score)