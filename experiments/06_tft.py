"""
Step 6: Temporal Fusion Transformer, with and without sentiment,
5 seeds each. Same architecture as src/train_tft.py, but the target is
now the daily log return (in %), not the price.

The TFT reads the target's own past in the encoder, so the series it
models is ret_1 (row t's return); its one-step-ahead forecast at row
t+1 is the forecast of `target` for origin row t.
"""

import os
import sys
import tempfile
import warnings

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
from pytorch_forecasting.data import GroupNormalizer
from pytorch_forecasting.metrics import QuantileLoss

from common import SEEDS, WINDOW, features, load, save_preds, scaled

warnings.filterwarnings("ignore")
torch.set_num_threads(int(os.environ.get("EXP_THREADS", "4")))

df = load()
seeds = [int(s) for s in sys.argv[1:]] or SEEDS

# One extra row at the end carries the last target as its ret_1, so the
# final test origin also gets a forecast (its features are never used:
# unknown reals are only read in the encoder).
last = df.iloc[[-1]].copy()
last["ret_1"] = last["target"]
last["Date"] = last["Date"] + pd.Timedelta(days=1)
last["split"] = "after"
frame = pd.concat([df, last], ignore_index=True)
frame["time_idx"] = np.arange(len(frame))
frame["stock"] = "AAPL"
frame["y"] = frame["ret_1"] * 100

first = {s: frame.index[frame["split"] == s].min() for s in ("val", "test")}
last_row = {s: frame.index[frame["split"] == s].max() for s in ("train", "val")}

for with_sent in (False, True):
    variant = "sent" if with_sent else "nosent"
    cols = [c for c in features(with_sent) if c != "ret_1"]
    f = scaled(frame, cols)

    training = TimeSeriesDataSet(
        f[f["time_idx"] <= last_row["train"] + 1],
        time_idx="time_idx", target="y", group_ids=["stock"],
        min_encoder_length=WINDOW, max_encoder_length=WINDOW,
        min_prediction_length=1, max_prediction_length=1,
        static_categoricals=["stock"],
        time_varying_known_reals=["time_idx"],
        time_varying_unknown_reals=["y"] + cols,
        target_normalizer=GroupNormalizer(groups=["stock"]),
        add_relative_time_idx=True, add_target_scales=True,
        add_encoder_length=True,
    )
    validation = TimeSeriesDataSet.from_dataset(
        training, f[f["time_idx"] <= last_row["val"] + 1],
        min_prediction_idx=first["val"] + 1, stop_randomization=True)
    testing = TimeSeriesDataSet.from_dataset(
        training, f, min_prediction_idx=first["test"] + 1,
        stop_randomization=True)

    for seed in seeds:
        pl.seed_everything(seed, workers=True)
        train_dl = training.to_dataloader(train=True, batch_size=64,
                                          num_workers=0)
        val_dl = validation.to_dataloader(train=False, batch_size=256,
                                          num_workers=0)
        test_dl = testing.to_dataloader(train=False, batch_size=256,
                                        num_workers=0)
        tft = TemporalFusionTransformer.from_dataset(
            training, learning_rate=1e-3, hidden_size=32,
            attention_head_size=4, dropout=0.1, hidden_continuous_size=16,
            loss=QuantileLoss(), reduce_on_plateau_patience=4,
        )
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = ModelCheckpoint(dirpath=tmp, monitor="val_loss",
                                   mode="min", save_top_k=1)
            trainer = pl.Trainer(
                max_epochs=30, accelerator="cpu", devices=1,
                gradient_clip_val=0.1, logger=False,
                enable_progress_bar=False, enable_model_summary=False,
                callbacks=[EarlyStopping(monitor="val_loss", patience=5,
                                         min_delta=1e-4, mode="min"), ckpt],
            )
            trainer.fit(tft, train_dl, val_dl)
            best = TemporalFusionTransformer.load_from_checkpoint(
                ckpt.best_model_path)
            out = best.predict(test_dl, mode="prediction", return_index=True)

        pred = out.output.squeeze(-1).cpu().numpy() / 100
        origin = out.index["time_idx"].values - 1
        save_preds("tft", variant, seed, frame.loc[origin, "Date"], pred)
        print(variant, seed, "epochs", trainer.current_epoch,
              "val", float(ckpt.best_model_score), flush=True)
