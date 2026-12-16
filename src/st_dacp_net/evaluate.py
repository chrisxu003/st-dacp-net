"""Evaluate a version-2 checkpoint in the original target units."""

import argparse
import json
from pathlib import Path

import torch

from .model import TrafficModelEvaluator, create_spatio_temporal_gnn
from .train import TrainingConfig, create_data_loaders, load_traffic_data, resolve_data_directory


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(ckpt, dict) or ckpt.get("format_version") != 2:
        raise ValueError("Legacy checkpoint: retrain with the corrected model before evaluation")
    model = create_spatio_temporal_gnn(ckpt["metadata"], ckpt["config"]["hidden_dim"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model.eval(), ckpt


@torch.no_grad()
def evaluate_checkpoint(checkpoint, data_dir, device="cpu", batch_size=32):
    model, ckpt = load_checkpoint(checkpoint, device)
    data, metadata = load_traffic_data(str(data_dir))
    keys = (
        "dataset",
        "num_nodes",
        "sequence_length",
        "prediction_length",
        "num_enhanced_features",
        "preprocessing_version",
        "normalization_stats",
    )
    if any(metadata.get(k) != ckpt["metadata"].get(k) for k in keys):
        raise ValueError("Checkpoint and evaluation data metadata/statistics differ")
    stats = metadata.get("normalization_stats")
    if not stats:
        raise ValueError("Embedded training statistics are required; rebuild prepared data")
    mean = torch.as_tensor(stats["traffic"]["mean"]).flatten()[0]
    std = torch.as_tensor(stats["traffic"]["std"]).flatten()[0]
    cfg = TrainingConfig()
    cfg.device, cfg.batch_size = torch.device(device), batch_size
    loader = create_data_loaders(data, cfg)["test"]
    adj = data["adj_matrix"].to(cfg.device)
    predictions, targets = [], []
    for x, y in loader:
        pred, _ = model(x.to(cfg.device), adj)
        predictions.append(pred.float().cpu() * std + mean)
        targets.append(y[..., :1].float() * std + mean)
    pred, target = torch.cat(predictions), torch.cat(targets)
    result = TrafficModelEvaluator().evaluate(pred, target)
    result["horizon_mae"] = (pred - target).abs().mean(dim=(0, 1, 3)).tolist()
    result["metric_space"] = "original"
    result["mape_policy"] = "all targets; abs(target) clamped to 1e-3; percent"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset", required=True, choices=["PEMS04", "METR-LA", "PEMS-BAY"])
    parser.add_argument("--data_dir", default="./data/pyg_data")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate_checkpoint(
        args.checkpoint,
        resolve_data_directory(args.data_dir, args.dataset),
        args.device,
        args.batch_size,
    )
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
