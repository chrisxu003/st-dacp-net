"""Train a directional traffic model and save the best validation checkpoint."""

import argparse
import gc
import json
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm import tqdm

from .model import TrafficModelEvaluator, create_spatio_temporal_gnn


def set_random_seeds(seed: int, deterministic: bool = False):
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    torch.use_deterministic_algorithms(deterministic)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TrainingConfig:
    def __init__(self):
        self.epochs = 50  # 增加训练轮数
        self.learning_rate = 2e-3
        self.weight_decay = 1e-5
        self.batch_size = 32
        self.patience = 25
        self.min_epochs = 10
        self.hidden_dim = 64
        self.num_workers = 0
        self.use_mixed_precision = torch.cuda.is_available()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_ema = True
        self.ema_decay = 0.999
        self.seed = 42
        self.clear_cache_frequency = 10
        self.aux_one_step_weight = 0.20
        self.tadags_reg_weight = 0.10


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        import copy

        self.decay = decay
        self.ema_model = copy.deepcopy(model)
        for p in self.ema_model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        d = self.decay
        msd = model.state_dict()
        for k, v in self.ema_model.state_dict().items():
            if v.dtype.is_floating_point:
                v.copy_(v * d + msd[k] * (1.0 - d))
            else:
                v.copy_(msd[k])


def checkpoint_payload(model, metadata, cfg, metrics, epoch, ema=None):
    selected = ema.ema_model if ema is not None else model
    return {
        "format_version": 2,
        "model_state_dict": {k: v.detach().cpu().clone() for k, v in selected.state_dict().items()},
        "metadata": metadata,
        "config": {k: str(v) if isinstance(v, torch.device) else v for k, v in vars(cfg).items()},
        "metrics": {k: float(v) for k, v in metrics.items()},
        "epoch": epoch,
        "weight_source": "ema" if ema is not None else "model",
        "metric_space": "normalized",
    }


def memory_cleanup():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


def load_normalization_stats(data_dir):
    path = Path(data_dir) / "pyg_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    stats = metadata.get("normalization_stats")
    if not stats or stats.get("traffic", {}).get("method") != "z_score":
        raise ValueError("Version-2 embedded training normalization statistics are required")
    return stats


def load_traffic_data(data_dir: str) -> Tuple[Dict[str, torch.Tensor], Dict]:
    """
    Load traffic dataset from PyG format directory
    Works with PEMS04, METR-LA, PEMS-BAY
    """
    data_path = Path(data_dir)
    if data_path.is_dir() and (data_path / "pyg_metadata.json").exists():
        with open(data_path / "pyg_metadata.json", "r") as f:
            meta = json.load(f)
    else:
        raise FileNotFoundError(
            f"Expected dataset directory with pyg_metadata.json, got: {data_dir}"
        )

    # Load required tensor files
    required_files = ["x_train", "y_train", "x_val", "y_val", "x_test", "y_test", "adj_matrix"]
    data = {}

    for file_key in required_files:
        file_path = data_path / f"{file_key}.pt"
        if not file_path.exists():
            raise FileNotFoundError(f"Required file not found: {file_path}")
        data[file_key] = torch.load(file_path, map_location="cpu", weights_only=True)

    adj = data["adj_matrix"]
    if adj.ndim != 2 or adj.size(0) != adj.size(1):
        raise ValueError("Adjacency must be square")
    n = meta["num_nodes"]
    for split in ("train", "val", "test"):
        x, y = data["x_" + split], data["y_" + split]
        if (
            x.ndim != 4
            or y.ndim != 4
            or len(x) == 0
            or len(x) != len(y)
            or x.size(1) != n
            or y.size(1) != n
            or adj.size(0) != n
            or x.size(2) != meta["sequence_length"]
            or y.size(2) != meta["prediction_length"]
            or x.size(3) != meta["num_enhanced_features"]
            or y.size(3) < 1
        ):
            raise ValueError(f"Inconsistent tensor dimensions for {split}")
    return data, meta


class TrafficDataset(torch.utils.data.Dataset):
    """Generic traffic dataset for PyTorch DataLoader"""

    def __init__(self, X: torch.Tensor, Y: torch.Tensor):
        self.X, self.Y = X, Y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        return self.X[i], self.Y[i]


def create_data_loaders(data: Dict[str, torch.Tensor], cfg: TrainingConfig):
    """Create train/val/test dataloaders"""
    loaders = {}
    for split in ["train", "val", "test"]:
        dataset = TrafficDataset(data[f"x_{split}"], data[f"y_{split}"])
        loaders[split] = torch.utils.data.DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=(split == "train"),
            num_workers=cfg.num_workers,
            pin_memory=(cfg.device.type == "cuda"),
            drop_last=False,
        )
    return loaders


def train_epoch(model, loader, optimizer, cfg, adj, scaler=None, ema=None, epoch: int = 0):
    """Train one epoch with dynamic teacher forcing"""
    model.train()
    if len(loader) == 0:
        raise ValueError("Training loader is empty")
    adj_gpu = adj.to(cfg.device, non_blocking=True)
    running_loss = 0.0
    pbar = tqdm(loader, leave=False, desc=f"Train {epoch}")

    # Dynamic teacher forcing ratio
    E = cfg.epochs
    k = 6.0
    tf_ratio = float(1.0 / (1.0 + np.exp((epoch - 0.5 * E) / k)))
    tf_ratio = max(0.03, tf_ratio)

    for batch_x, batch_y in pbar:
        batch_x = batch_x.to(cfg.device, non_blocking=True)
        batch_y = batch_y.to(cfg.device, non_blocking=True)

        optimizer.zero_grad()

        with torch.autocast(
            device_type=cfg.device.type,
            enabled=cfg.use_mixed_precision and cfg.device.type == "cuda",
        ):
            pred, _ = model(batch_x, adj_gpu, y=batch_y, teacher_forcing_ratio=tf_ratio)
            target = batch_y[..., :1]
            T = pred.size(2)

            # Main loss: time weighting + peak value weighting
            w_temporal = (1.0 + torch.linspace(0, 0.6, T, device=pred.device)).view(1, 1, T, 1)
            q90 = torch.quantile(target.float(), 0.90)
            w_peak = 1.0 + 0.5 * torch.sigmoid(
                (target - q90) / target.float().std(unbiased=False).clamp_min(1e-3)
            )
            loss_main = (torch.abs(pred - target) * w_temporal * w_peak).mean()

            # Auxiliary one-step loss
            loss_aux = F.l1_loss(pred[:, :, 0:1], target[:, :, 0:1])

            # TADAGS regularization
            tadags_reg = model.get_tadags_reg()
            loss_tadags = tadags_reg if tadags_reg is not None else 0.0

            total_loss = (
                loss_main + cfg.aux_one_step_weight * loss_aux + cfg.tadags_reg_weight * loss_tadags
            )

        if not torch.isfinite(total_loss):
            raise FloatingPointError("Nonfinite training loss")
        stepped = True
        if scaler:
            old_scale = scaler.get_scale()
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            stepped = scaler.get_scale() >= old_scale
        else:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if ema is not None and stepped:
            ema.update(model)

        running_loss += float(total_loss.item())
        pbar.set_postfix(loss=f"{running_loss / (pbar.n + 1):.4f}", tf=f"{tf_ratio:.2f}")

    return running_loss / len(loader)


@torch.no_grad()
def validate(model, loader, cfg, adj, ema=None):
    """Validate model performance"""
    evaluator = TrafficModelEvaluator()
    eval_model = ema.ema_model if ema is not None else model
    eval_model.eval()
    if len(loader) == 0:
        raise ValueError("Validation loader is empty")
    adj_gpu = adj.to(cfg.device)

    predictions = []
    targets = []
    total_loss = 0.0
    alpha_stats = []

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(cfg.device)
        batch_y = batch_y.to(cfg.device)

        with torch.autocast(
            device_type=cfg.device.type,
            enabled=cfg.use_mixed_precision and cfg.device.type == "cuda",
        ):
            pred, _ = eval_model(batch_x, adj_gpu, y=None, teacher_forcing_ratio=0.0)
            target = batch_y[..., :1]
            loss = F.l1_loss(pred, target)

            # Collect alpha interpretation if available
            alpha_interp = eval_model.get_alpha_interpretation()
            if alpha_interp is not None:
                alpha_stats.append(alpha_interp)

        total_loss += float(loss.item())
        predictions.append(pred.float().cpu())
        targets.append(target.float().cpu())

    predictions = torch.cat(predictions, 0)
    targets = torch.cat(targets, 0)

    metrics = evaluator.evaluate(predictions, targets)
    metrics["val_loss"] = metrics["mae"]

    # Add alpha statistics if available
    if alpha_stats:
        avg_alpha = {k: np.mean([s[k] for s in alpha_stats]) for k in alpha_stats[0].keys()}
        metrics.update({f"alpha_{k}": v for k, v in avg_alpha.items()})

    return metrics


def resolve_data_directory(base_dir: str, dataset: str) -> Path:
    """
    Resolve data directory path for different input formats:
    1. base_dir points directly to dataset folder
    2. base_dir/dataset
    3. base_dir is pyg_data and contains dataset subfolder
    """
    base = Path(base_dir)

    # Case 1: Direct dataset directory
    if (base / "pyg_metadata.json").exists():
        return base

    # Case 2: base_dir/dataset
    dataset_dir = base / dataset
    if (dataset_dir / "pyg_metadata.json").exists():
        return dataset_dir

    # Case 3: Check if base is named pyg_data
    if base.name == "pyg_data":
        dataset_dir = base / dataset
        if (dataset_dir / "pyg_metadata.json").exists():
            return dataset_dir

    raise FileNotFoundError(f"Cannot find dataset directory for {dataset} under {base}")


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path)
    known, _ = pre.parse_known_args()
    parser = argparse.ArgumentParser(description="Universal Traffic Forecasting Training")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--out_root", type=Path, default=Path("outputs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--gate_hidden", type=int, default=32)
    parser.add_argument("--dir_reg_lambda", type=float, default=1e-4)
    parser.add_argument("--dir_stability_lambda", type=float, default=1e-3)
    parser.add_argument(
        "--dataset", type=str, choices=["PEMS04", "METR-LA", "PEMS-BAY"], help="Dataset name"
    )
    parser.add_argument(
        "--data_dir", type=str, default="./data/pyg_data", help="Path to data directory"
    )
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=2e-3, help="Learning rate")
    parser.add_argument("--hidden_dim", type=int, default=64, help="Hidden dimension")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    if known.config:
        defaults = json.loads(known.config.read_text(encoding="utf-8"))
        allowed = {a.dest for a in parser._actions} - {"help", "config"}
        if set(defaults) - allowed:
            parser.error(f"Unknown config keys: {set(defaults) - allowed}")
        parser.set_defaults(**defaults)
    args = parser.parse_args()
    if args.dataset not in ["PEMS04", "METR-LA", "PEMS-BAY"]:
        parser.error("A supported --dataset or config dataset is required")
    if (
        min(args.epochs, args.batch_size, args.patience, args.gate_hidden) < 1
        or args.hidden_dim < 2
        or args.num_workers < 0
        or args.lr <= 0
    ):
        parser.error("Invalid training dimensions or hyperparameters")

    # Initialize config
    cfg = TrainingConfig()
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.learning_rate = args.lr
    cfg.hidden_dim = args.hidden_dim
    cfg.seed = args.seed
    cfg.device = torch.device(args.device)
    cfg.num_workers = args.num_workers
    cfg.patience = args.patience
    cfg.use_mixed_precision = cfg.device.type == "cuda"
    cfg.dataset = args.dataset
    cfg.deterministic = args.deterministic

    if args.deterministic:
        import os

        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    set_random_seeds(cfg.seed, args.deterministic)
    save_dir = Path(args.out_root) / "models" / args.dataset / f"seed_{cfg.seed}"
    if (save_dir / "best.ckpt").exists() and not args.overwrite:
        parser.error(
            f"{save_dir} already contains a checkpoint; choose another output or --overwrite"
        )
    print(f"Training {args.dataset} with seed {cfg.seed} on {cfg.device}")

    # Load data
    data_dir = resolve_data_directory(args.data_dir, args.dataset)
    print(f"Loading data from: {data_dir}")

    data, metadata = load_traffic_data(str(data_dir))
    if metadata.get("preprocessing_version") != 2:
        raise ValueError(
            "Training requires version-2 prepared data; rebuild using prepare_dataset --force"
        )
    loaders = create_data_loaders(data, cfg)
    adj_matrix = data["adj_matrix"].to(cfg.device)

    # Determine input features from actual data
    sample_x = next(iter(loaders["train"]))[0]
    num_features = sample_x.shape[-1]

    # Update metadata with actual feature count
    metadata = dict(metadata)
    metadata["num_enhanced_features"] = num_features
    metadata.update(
        gate_hidden=args.gate_hidden,
        dir_reg_lambda=args.dir_reg_lambda,
        dir_stability_lambda=args.dir_stability_lambda,
    )

    print(f"Dataset: {args.dataset}")
    print(f"Nodes: {metadata['num_nodes']}, Features: {num_features}")
    print(
        f"Sequence length: {metadata['sequence_length']}, Prediction length: {metadata['prediction_length']}"
    )

    # Create model
    model = create_spatio_temporal_gnn(metadata, hidden_dim=cfg.hidden_dim).to(cfg.device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # Setup training
    if torch.cuda.is_available() and hasattr(optim.AdamW, "fused"):
        optimizer = optim.AdamW(
            model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay, fused=True
        )
    else:
        optimizer = optim.AdamW(
            model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )

    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=8)
    scaler = torch.cuda.amp.GradScaler() if cfg.use_mixed_precision else None
    ema = ModelEMA(model, decay=cfg.ema_decay) if cfg.use_ema else None

    # Prepare save directory
    save_dir.mkdir(parents=True, exist_ok=True)
    (save_dir / "run_config.json").write_text(
        json.dumps(vars(args), default=str, indent=2), encoding="utf-8"
    )
    import platform

    environment = dict(
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        device=str(cfg.device),
        cuda=torch.version.cuda,
    )
    (save_dir / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")
    history = []

    # Training loop
    best_val_mae = float("inf")
    patience_counter = 0

    print("Starting training...")
    for epoch in range(1, cfg.epochs + 1):
        # Train
        train_loss = train_epoch(
            model, loaders["train"], optimizer, cfg, adj_matrix, scaler, ema, epoch
        )

        # Validate
        val_metrics = validate(model, loaders["val"], cfg, adj_matrix, ema)
        scheduler.step(val_metrics["val_loss"])

        # Check for improvement
        current_val_mae = val_metrics["mae"]
        history.append({"epoch": epoch, "train_loss": train_loss, **val_metrics})
        (save_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if current_val_mae < best_val_mae:
            best_val_mae = current_val_mae
            patience_counter = 0

            # Save best model
            tmp = save_dir / "best.ckpt.tmp"
            torch.save(checkpoint_payload(model, metadata, cfg, val_metrics, epoch, ema), tmp)
            tmp.replace(save_dir / "best.ckpt")
        else:
            patience_counter += 1

        # Format alpha information for logging
        alpha_info = ""
        if "alpha_mean_alpha" in val_metrics:
            alpha_info = f" | α={val_metrics['alpha_mean_alpha']:.3f}±{val_metrics['alpha_adaptive_range']:.3f}"
            if "alpha_mean_w_up" in val_metrics and "alpha_mean_w_down" in val_metrics:
                alpha_info += f" | up={val_metrics['alpha_mean_w_up']:.2f}, down={val_metrics['alpha_mean_w_down']:.2f}"

        print(
            f"[Epoch {epoch:3d}] train={train_loss:.4f} | valMAE={current_val_mae:.4f}{alpha_info} | patience={patience_counter}/{cfg.patience}"
        )

        # Early stopping
        if patience_counter >= cfg.patience and epoch >= cfg.min_epochs:
            print("Early stopping triggered")
            break

        # Memory cleanup
        if epoch % cfg.clear_cache_frequency == 0:
            memory_cleanup()

    print(f"Training completed. Best val MAE: {best_val_mae:.4f}")
    print(f"Model saved to: {save_dir / 'best.ckpt'}")


if __name__ == "__main__":
    main()
