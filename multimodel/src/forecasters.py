"""Point forecasts. Every fit sees only training targets."""
import math

import numpy as np
import torch
from catboost import CatBoostRegressor
from torch import nn

NAMES = ("Ridge", "Naive", "ARIMA", "CatBoost", "LSTM", "Transformer")
torch.set_num_threads(1)


def arima(x, train_y):
    """Pooled ARIMA(1,1,0) without drift, conditional least squares."""
    observations = np.column_stack((x[:len(train_y)], train_y))
    differences = np.diff(observations, axis=1)
    prev, current = differences[:, :-1], differences[:, 1:]
    rho = np.sum(prev * current) / max(np.sum(prev**2), 1e-12)
    rho = np.clip(rho, -0.999, 0.999)
    steps = np.arange(1, train_y.shape[1] + 1)
    return x[:, -1:] + (x[:, -1:] - x[:, -2:-1]) * np.cumsum(rho**steps)


class Recurrent(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.cell = nn.LSTM(1, 24, batch_first=True)
        self.head = nn.Linear(24, h)

    def forward(self, x):
        _, (hidden, _) = self.cell(x.unsqueeze(-1))
        return self.head(hidden[-1])


class PatchEncoder(nn.Module):
    """Small Transformer encoder with nonoverlapping patches and a direct head."""
    def __init__(self, length, h):
        super().__init__()
        self.size = math.ceil(length / 16)
        tokens = math.ceil(length / self.size)
        self.padding = tokens * self.size - length
        self.embedding = nn.Linear(self.size, 16)
        self.pos = nn.Parameter(0.02 * torch.randn(1, tokens, 16))
        self.encoder = nn.TransformerEncoderLayer(
            d_model=16, nhead=2, dim_feedforward=32, dropout=0, batch_first=True)
        self.head = nn.Linear(16 * tokens, h)

    def forward(self, x):
        blocks = nn.functional.pad(x, (self.padding, 0)).reshape(len(x), -1, self.size)
        encoded = self.encoder(self.embedding(blocks) + self.pos)
        return self.head(encoded.flatten(1))


def neural(name, xs, y, seed):
    torch.manual_seed(seed)
    mean, std = y.mean(0), np.maximum(y.std(0), 1e-8)
    x = torch.tensor(xs, dtype=torch.float32)
    target = torch.tensor((y - mean) / std, dtype=torch.float32)
    h = y.shape[1]
    model = Recurrent(h) if name == "LSTM" else PatchEncoder(xs.shape[1], h)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    for _ in range(12):
        for batch in torch.randperm(len(y)).split(64):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(x[batch]), target[batch])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.inference_mode():
        pred = torch.cat([model(chunk) for chunk in x.split(128)]).numpy()
    return mean + std * pred


def forecast(name, x, train_y, repeat):
    n, h = train_y.shape
    if name == "Naive":
        return np.repeat(x[:, -1:], h, axis=1)
    if name == "ARIMA":
        return arima(x, train_y)
    xs = (x - x[:n].mean(0)) / np.maximum(x[:n].std(0), 1e-8)
    if name == "Ridge":
        center = train_y.mean(0)
        design = xs[:n]
        weights = np.linalg.solve(design.T @ design + 10 * np.eye(x.shape[1]),
                                  design.T @ (train_y - center))
        return center + xs @ weights
    if name == "CatBoost":
        reg = CatBoostRegressor(loss_function="MultiRMSE", iterations=32,
                                depth=4, learning_rate=0.12, border_count=32,
                                random_seed=42 + repeat, thread_count=2,
                                allow_writing_files=False, verbose=False)
        reg.fit(xs[:n], train_y)
        return reg.predict(xs, thread_count=2)
    if name in ("LSTM", "Transformer"):
        return neural(name, xs, train_y, 42 + repeat)
    raise ValueError(name)
