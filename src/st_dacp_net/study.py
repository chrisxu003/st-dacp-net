"""Train paired road and self-loop controls on identical target windows."""

import hashlib
import tempfile
from pathlib import Path

import numpy as np
import torch

from .data.data_loader import TrafficDataLoader
from .model import create_spatio_temporal_gnn
from .train import (
    ModelEMA,
    TrainingConfig,
    checkpoint_payload,
    create_data_loaders,
    set_random_seeds,
    train_epoch,
    validate,
)

DEFAULTS = {
    "sensors": 0,
    "steps": 0,
    "history": 12,
    "horizon": 12,
    "width": 16,
    "batch": 32,
    "ema": 0.95,
}


def arguments(p):
    for key in ("sensors", "steps", "history", "horizon", "width", "batch"):
        p.add_argument("--" + key, type=int)
    p.add_argument("--ema", type=float)


def synthetic():
    t = np.arange(300)[:, None]
    i = np.arange(6)[None, :]
    rng = np.random.default_rng(42)
    phase = t - i
    flow = (
        70
        + 10 * np.sin(phase * 0.23)
        + 6 * np.sin(phase * 0.08)
        - 32 * ((phase % 47) < 4)
        + rng.normal(0, 0.4, phase.shape)
    )
    adj = np.diag(np.ones(5), -1)
    return flow[..., None].astype("float32"), adj.astype("float32"), "2018-01-01"


def connected_subset(adj, n):
    """Breadth first from the lowest ID in the largest weak component."""
    from collections import deque

    unseen = set(range(len(adj)))
    best = []
    while unseen:
        root = min(unseen)
        queue = deque([root])
        unseen.remove(root)
        group = []
        while queue:
            u = queue.popleft()
            group.append(u)
            for v in np.flatnonzero((adj[u] > 0) | (adj[:, u] > 0)).tolist():
                if v in unseen:
                    unseen.remove(v)
                    queue.append(v)
        if len(group) > len(best):
            best = group
    if len(best) < n:
        raise ValueError("Requested more sensors than the largest component")
    return best[:n]


def prepare(path, c, seed):
    if (
        min(c["sensors"], c["steps"]) < 0
        or min(c["history"], c["horizon"], c["width"], c["batch"]) < 1
        or not 0 <= c["ema"] < 1
    ):
        raise ValueError("Check sensor count, window lengths, batch size and EMA")
    if c["width"] < 2:
        raise ValueError("Use at least two hidden units")
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "raw" / "PEMS04").mkdir(parents=True)
        loader = TrafficDataLoader(folder, "PEMS04", verbose=False)
        if path is None:
            raw, adj, start = synthetic()
        else:
            if path.name != "PEMS04.npz":
                raise ValueError("Use PEMS04.npz and adjacent PEMS04.csv")
            loader.raw = path.resolve().parent
            raw, adj, start = loader.load_raw()
        n = c["sensors"] or raw.shape[1]
        steps = c["steps"] or raw.shape[0]
        if n > raw.shape[1] or steps > raw.shape[0] or n < 2:
            raise ValueError("Invalid subset")
        ids = connected_subset(adj, n) if n < len(adj) else list(range(n))
        adj = adj[np.ix_(ids, ids)]
        if not (adj - np.diag(np.diag(adj))).any():
            raise ValueError("The selected subset has no inter-sensor edges")
        raw = raw[:steps, ids]
        length, h = c["history"], c["horizon"]
        fit_end = int((steps - length - h + 1) * 0.7) + length + h - 1
        norm, stats = loader.normalize(raw, fit_end)
        x, y = loader.make_sequences(norm, length, h, start)
        splits = loader.split(x, y)
    tensors = {
        k.lower(): torch.as_tensor(v.copy(), dtype=torch.float32).transpose(1, 2).contiguous()
        for k, v in splits.items()
    }
    meta = dict(
        num_nodes=n,
        num_enhanced_features=x.shape[-1],
        sequence_length=length,
        prediction_length=h,
        dataset="synthetic" if path is None else "PEMS04",
        preprocessing_version=2,
        normalization_stats=stats,
    )
    return dict(
        tensors=tensors,
        metadata=meta,
        fit_end=fit_end,
        ids=ids,
        adj=torch.tensor(adj, dtype=torch.float32),
        road_sha256=hashlib.sha256(adj.tobytes()).hexdigest(),
    )


def config(c, seed):
    cfg = TrainingConfig()
    cfg.device = torch.device("cpu")
    cfg.use_mixed_precision = False
    cfg.batch_size = c["batch"]
    cfg.num_workers = 0
    cfg.hidden_dim = c["width"]
    cfg.epochs = c["epochs"]
    cfg.ema_decay = c["ema"]
    cfg.seed = seed
    return cfg


def train(d, c, seed):
    states = {}
    history = {}
    for name, graph in (("directed", d["adj"]), ("self", torch.eye(len(d["adj"])))):
        set_random_seeds(seed, True)
        cfg = config(c, seed)
        loaders = create_data_loaders(d["tensors"], cfg)
        m = create_spatio_temporal_gnn(d["metadata"], cfg.hidden_dim)
        opt = torch.optim.AdamW(m.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=8, factor=0.5)
        ema = ModelEMA(m, cfg.ema_decay)
        best = float("inf")
        history[name] = []
        for epoch in range(1, c["epochs"] + 1):
            m.train()
            loss = train_epoch(m, loaders["train"], opt, cfg, graph, ema=ema, epoch=epoch)
            val = validate(m, loaders["val"], cfg, graph, ema=ema)
            schedule.step(val["mae"])
            history[name].append(dict(epoch=epoch, loss=loss, validation_mae=val["mae"]))
            if val["mae"] < best:
                best = val["mae"]
                states[name] = checkpoint_payload(m, d["metadata"], cfg, val, epoch, ema)
    states["road_sha256"] = d["road_sha256"]
    return states, history


def error(pred, actual):
    diff = pred - actual
    return dict(
        mae=float(diff.abs().mean()),
        rmse=float(diff.square().mean().sqrt()),
        peak_offset_steps=float((pred.argmax(2) - actual.argmax(2)).float().abs().mean()),
        horizon_mae=diff.abs().mean(dim=(0, 1, 3)).tolist(),
    )


@torch.no_grad()
def evaluate(d, states, c, seed):
    if states["road_sha256"] != d["road_sha256"]:
        raise ValueError("Road network changed")
    stats = d["metadata"]["normalization_stats"]["traffic"]
    mean = stats["mean"][0][0][0]
    sd = stats["std"][0][0][0]
    x = d["tensors"]["x_test"]
    y = d["tensors"]["y_test"][..., :1] * sd + mean
    reports = {"persistence": error((x[:, :, -1:, :1] * sd + mean).expand_as(y), y)}
    for name, graph in (("directed", d["adj"]), ("self", torch.eye(len(d["adj"])))):
        model = create_spatio_temporal_gnn(d["metadata"], c["width"])
        model.load_state_dict(states[name]["model_state_dict"])
        model.eval()
        pred = torch.cat([model(b, graph)[0] for b in x.split(c["batch"])])
        reports[name] = error(pred * sd + mean, y)
    metrics = {
        k + "_" + metric: value
        for k, row in reports.items()
        for metric, value in row.items()
        if metric != "horizon_mae"
    }
    return dict(
        metrics=metrics,
        horizons={k: v["horizon_mae"] for k, v in reports.items()},
        selected_epoch={k: states[k]["epoch"] for k in ("directed", "self")},
        road_sha256=d["road_sha256"],
        sensors=len(d["adj"]),
        sensor_ids=d["ids"],
        roads=int((d["adj"] > 0).sum()),
        fit_end=d["fit_end"],
        samples={key: len(d["tensors"]["x_" + key]) for key in ["train", "val", "test"]},
    )
