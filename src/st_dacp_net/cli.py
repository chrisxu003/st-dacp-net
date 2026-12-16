"""Run a small end-to-end example using a directed three-sensor road."""

import argparse
import json
import math

import torch
from torch.nn import functional as F

from .model import create_spatio_temporal_gnn


def generate_windows():
    t = torch.arange(55, dtype=torch.float32)
    phase = t[None, :] - torch.arange(3)[:, None]
    signals = torch.sin(phase * 0.3) - 0.8 * ((phase >= 19) & (phase < 23)).float()
    day = 2 * math.pi * t / 288
    calendar = torch.stack([torch.zeros_like(t), torch.ones_like(t), day.sin(), day.cos()], dim=-1)
    features = torch.cat((signals.unsqueeze(-1), calendar.expand(3, -1, -1)), dim=-1)
    x = torch.stack([features[:, i : i + 8] for i in range(45)])
    y = torch.stack([features[:, i + 8 : i + 11, :1] for i in range(45)])
    return x, y


def run(epochs, seed):
    if epochs < 1:
        raise ValueError("Use at least one training epoch")
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    x, y = generate_windows()
    # Receiver rows. Node 0 influences 1, then 1 influences 2.
    adj = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    model = create_spatio_temporal_gnn(
        dict(num_nodes=3, num_enhanced_features=5, sequence_length=8, prediction_length=3), 8
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    for _ in range(epochs):
        optimizer.zero_grad()
        pred, _ = model(x[:32], adj)
        loss = F.l1_loss(pred, y[:32]) + model.get_tadags_reg()
        loss.backward()
        optimizer.step()
    model.eval()
    # Forecast targets at the boundary must not overlap training targets.
    with torch.no_grad():
        pred, _ = model(x[34:], adj)
        errors = (pred - y[34:]).abs()
    return {
        "sensors": 3,
        "test_windows": len(pred),
        "mae": errors.mean().item(),
        "horizon_mae": errors.mean((0, 1, 3)).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(run(args.epochs, args.seed), indent=2, allow_nan=False))
