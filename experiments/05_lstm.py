"""
Step 5: LSTM over a 60-day window of features,
with and without sentiment, 5 seeds each.
"""

import os

import numpy as np
import torch
from torch import nn

from common import SEEDS, WINDOW, features, load, save_preds, scaled

torch.set_num_threads(int(os.environ.get("EXP_THREADS", "4")))
df = load()


def windows(X, y, idx):
    xs = np.stack([X[i - WINDOW + 1:i + 1] for i in idx])
    return torch.tensor(xs, dtype=torch.float32), \
           torch.tensor(y[idx], dtype=torch.float32)


class Net(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.lstm = nn.LSTM(n_in, 32, batch_first=True)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(32, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1])).squeeze(-1)


for with_sent in (False, True):
    variant = "sent" if with_sent else "nosent"
    cols = features(with_sent)
    d = scaled(df, cols)
    X, y = d[cols].values, d["target"].values * 100
    ok = np.arange(len(d)) >= WINDOW - 1
    sets = {s: np.where(ok & (d["split"] == s).values)[0]
            for s in ("train", "val", "test")}
    Xtr, ytr = windows(X, y, sets["train"])
    Xva, yva = windows(X, y, sets["val"])
    Xte, _ = windows(X, y, sets["test"])

    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = Net(len(cols))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
        best, best_state, wait = np.inf, None, 0
        for epoch in range(200):
            net.train()
            perm = torch.randperm(len(Xtr))
            for b in range(0, len(perm), 64):
                j = perm[b:b + 64]
                opt.zero_grad()
                loss = nn.functional.mse_loss(net(Xtr[j]), ytr[j])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                v = nn.functional.mse_loss(net(Xva), yva).item()
            if v < best - 1e-5:
                best, wait = v, 0
                best_state = {k: t.clone() for k, t in net.state_dict().items()}
            else:
                wait += 1
                if wait >= 15:
                    break
        net.load_state_dict(best_state)
        net.eval()
        with torch.no_grad():
            pred = net(Xte).numpy() / 100
        save_preds("lstm", variant, seed, d["Date"].values[sets["test"]], pred)
        print(variant, seed, "epochs", epoch + 1, "val mse", round(best, 4))
