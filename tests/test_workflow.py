import json
import sys

import numpy as np
import pytest
import torch

from st_dacp_net.evaluate import evaluate_checkpoint
from st_dacp_net.train import main as train_main


def test_config_train_evaluate_and_overwrite_guard(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    torch.manual_seed(10)
    data_dir = tmp_path / "pyg_data" / "PEMS04"
    data_dir.mkdir(parents=True)
    metadata = dict(
        dataset="PEMS04",
        num_nodes=3,
        num_enhanced_features=5,
        sequence_length=4,
        prediction_length=3,
        preprocessing_version=2,
        normalization_stats={
            "traffic": {"method": "z_score", "mean": [[[10.0]]], "std": [[[2.0]]]}
        },
    )
    (data_dir / "pyg_metadata.json").write_text(json.dumps(metadata))
    for split in ("train", "val", "test"):
        torch.save(torch.randn(4, 3, 4, 5), data_dir / f"x_{split}.pt")
        torch.save(torch.randn(4, 3, 3, 1), data_dir / f"y_{split}.pt")
    torch.save(torch.eye(3), data_dir / "adj_matrix.pt")
    config = dict(
        dataset="PEMS04",
        data_dir=str(data_dir),
        out_root=str(tmp_path / "out"),
        epochs=1,
        hidden_dim=8,
        batch_size=3,
        device="cpu",
        num_workers=0,
    )
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config))
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(config_path), "--seed", "9"])
    train_main()
    ckpt = tmp_path / "out" / "models" / "PEMS04" / "seed_9" / "best.ckpt"
    assert ckpt.exists()
    result = evaluate_checkpoint(ckpt, data_dir, batch_size=3)
    assert result["metric_space"] == "original"
    assert len(result["horizon_mae"]) == 3
    assert np.isfinite(result["mae"])
    with pytest.raises(SystemExit):
        train_main()
