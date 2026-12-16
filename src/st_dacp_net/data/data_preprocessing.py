"""Convert prepared traffic windows to sensor-major tensors."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch

from .data_loader import TrafficDataLoader


def _atomic_json_dump(obj: dict, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _safe_torch_save(obj, path: Path, max_retries: int = 8, sleep_s: float = 0.2):
    """
    原子写 + 读回校验；采用旧序列化格式；失败指数退避重试。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    last_err = None
    for attempt in range(1, max_retries + 1):
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            # 用旧格式，避免 ZIP 解析分歧
            torch.save(obj, tmp, _use_new_zipfile_serialization=False)
            os.replace(tmp, path)
            _ = torch.load(path, map_location="cpu", weights_only=True)
            return
        except Exception as e:
            last_err = e
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass
            time.sleep(sleep_s * attempt)  # 轻等待，给杀毒/同步释放文件句柄
    raise RuntimeError(f"[data_preprocessing] Failed to write {path.name}: {last_err}")


class DataPreprocessor:
    def __init__(self, data_root: str = "./data", dataset: str = "PEMS04"):
        self.dataset = dataset
        self.root = Path(data_root).resolve()
        self.proc = self.root / "processed" / dataset
        self.tensors = self.root / "tensors" / dataset
        self.tensors.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _to_bntf(a: np.ndarray) -> np.ndarray:
        """[S, T, N, F] -> [S, N, T, F]"""
        assert a.ndim == 4, f"expect 4D array, got {a.shape}"
        return np.transpose(a, (0, 2, 1, 3)).copy()

    def _build_graph_edges(self, adj: np.ndarray):
        ei = np.array(np.nonzero(adj), dtype=np.int64)  # [2,E]
        ew = adj[ei[0], ei[1]].astype(np.float32)  # [E]
        return ei, ew

    def _verify_dir(self, tensor_dir: Path):
        keys = [
            "X_train",
            "X_val",
            "X_test",
            "y_train",
            "y_val",
            "y_test",
            "edge_index",
            "edge_weights",
            "adj_matrix",
        ]
        for k in keys:
            fp = tensor_dir / f"{k}.pt"
            if not fp.exists():
                raise FileNotFoundError(f"[data_preprocessing] Missing {fp.name}")
            if fp.stat().st_size < 64:
                raise RuntimeError(f"[data_preprocessing] File too small: {fp.name}")
            try:
                _ = torch.load(fp, map_location="cpu", weights_only=True)
            except Exception as e:
                raise RuntimeError(f"[data_preprocessing] Corrupted {fp.name}: {e}")

    def run(
        self, batch_size: int = 32, seq_len: int = 12, pred_len: int = 12
    ) -> Tuple[Dict[str, torch.Tensor], Dict]:
        # 1) 生成/复用 processed
        loader = TrafficDataLoader(str(self.root), self.dataset)
        split, adj, stats = loader.run(seq_len=seq_len, pred_len=pred_len)

        # 2) 统一形状 [S,N,T,F]
        split_bn = {
            "X_train": self._to_bntf(split["X_train"]),
            "y_train": self._to_bntf(split["y_train"]),
            "X_val": self._to_bntf(split["X_val"]),
            "y_val": self._to_bntf(split["y_val"]),
            "X_test": self._to_bntf(split["X_test"]),
            "y_test": self._to_bntf(split["y_test"]),
        }

        # 3) 图 -> 边
        ei, ew = self._build_graph_edges(adj.astype(np.float32, copy=False))

        # 4) 构造张量（float32）
        tensors = {
            "X_train": torch.from_numpy(split_bn["X_train"]).float(),
            "y_train": torch.from_numpy(split_bn["y_train"]).float(),
            "X_val": torch.from_numpy(split_bn["X_val"]).float(),
            "y_val": torch.from_numpy(split_bn["y_val"]).float(),
            "X_test": torch.from_numpy(split_bn["X_test"]).float(),
            "y_test": torch.from_numpy(split_bn["y_test"]).float(),
            "edge_index": torch.from_numpy(ei),
            "edge_weights": torch.from_numpy(ew),
            "adj_matrix": torch.from_numpy(adj.astype(np.float32, copy=False)),
        }

        # 5) 原子写 & 校验
        for k, v in tensors.items():
            _safe_torch_save(v, self.tensors / f"{k}.pt")
        self._verify_dir(self.tensors)

        # 6) 元数据（原子写）
        with open(self.proc / "metadata.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        meta.update(
            {
                "data_format": "[S,N,T,F]",
                "tensor_files": list(tensors.keys()),
                "dataset": self.dataset,
            }
        )
        _atomic_json_dump(meta, self.tensors / "tensor_metadata.json")

        return tensors, meta
