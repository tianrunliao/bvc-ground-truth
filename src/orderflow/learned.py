"""Learned estimators: gradient boosting, an MLP and two sequence models (LSTM, Mamba block)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn

from selectivity.ssm import LadderNet

if TYPE_CHECKING:
    import lightgbm as lgb

GBM_PARAMS = {
    "objective": "l1",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "verbose": -1,
    "seed": 0,
    "num_threads": 8,
}
GBM_ROUNDS = 400
NN_SAMPLE = 400_000
NN_EPOCHS = 6
NN_BATCH = 1024
NN_LR = 1e-3
NN_SEEDS = (0, 1, 2)


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def fit_gbm(X: np.ndarray, y: np.ndarray) -> lgb.Booster:
    import lightgbm as lgb

    return lgb.train(GBM_PARAMS, lgb.Dataset(X, y), num_boost_round=GBM_ROUNDS)


class MLP(nn.Module):
    def __init__(self, d_in: int, width: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, width),
            nn.ReLU(),
            nn.Linear(width, width),
            nn.ReLU(),
            nn.Linear(width, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x).squeeze(-1))


class SeqNet(nn.Module):
    """selectivity.ssm.LadderNet ('LSTM' or 'L4' = full Mamba block) with a sigmoid head output."""

    def __init__(self, arm: str, d_in: int, d_model: int = 16, n: int = 8) -> None:
        super().__init__()
        self.core = LadderNet(arm, d_in, d_model=d_model, n=n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.core(x))


def make_model(kind: str, d_in: int) -> nn.Module:
    if kind == "mlp":
        return MLP(d_in)
    if kind == "lstm":
        return SeqNet("LSTM", d_in)
    if kind == "mamba":
        return SeqNet("L4", d_in)
    raise ValueError(kind)


def train_nn(
    kind: str,
    X: np.ndarray,
    y: np.ndarray,
    seed: int,
    dev: torch.device | None = None,
    epochs: int = NN_EPOCHS,
    batch: int = NN_BATCH,
) -> nn.Module:
    dev = dev or device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(kind, X.shape[-1]).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=NN_LR)
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
    yt = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    for _ in range(epochs):
        order = rng.permutation(len(X))
        for start in range(0, len(order), batch):
            i = torch.from_numpy(order[start : start + batch])
            xb, yb = Xt[i].to(dev), yt[i].to(dev)
            loss = (model(xb) - yb).abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def predict_nn(
    model: nn.Module, X: np.ndarray, dev: torch.device | None = None, batch: int = 8192
) -> np.ndarray:
    dev = dev or device()
    out = []
    for start in range(0, len(X), batch):
        xb = torch.from_numpy(np.ascontiguousarray(X[start : start + batch], dtype=np.float32)).to(
            dev
        )
        out.append(model(xb).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
