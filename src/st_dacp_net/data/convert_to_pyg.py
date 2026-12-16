"""Verify traffic tensor shapes and export the graph bundle."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, Tuple

import torch


def _atomic_json_dump(obj: dict, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def _safe_torch_save(obj, path: Path, max_retries: int = 8, sleep_s: float = 0.2):
    last_err = None
    for attempt in range(1, max_retries + 1):
        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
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
            time.sleep(sleep_s * attempt)
    raise RuntimeError(f"[convert_to_pyg] Failed to write {path.name}: {last_err}")


class TensorsToPyG:
    KEYS = [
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

    def __init__(self, data_root: str = "./data", dataset: str = "PEMS04", debug: bool = False):
        self.dataset = dataset
        self.root = Path(data_root).resolve()
        self.tensor_dir = self.root / "tensors" / dataset
        self.out_dir = self.root / "pyg_data" / dataset
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.debug = debug

    def _log(self, *a):
        if self.debug:
            print(*a)

    def _verify_tensor_dir(self) -> Tuple[bool, str]:
        meta = self.tensor_dir / "tensor_metadata.json"
        if not meta.exists():
            return False, f"missing {meta.name}"
        for k in self.KEYS:
            fp = self.tensor_dir / f"{k}.pt"
            if not fp.exists():
                return False, f"missing {fp.name}"
            if fp.stat().st_size < 64:
                return False, f"too small {fp.name} ({fp.stat().st_size} bytes)"
            try:
                _ = torch.load(fp, map_location="cpu", weights_only=True)
            except Exception as e:
                return False, f"failed to load {fp.name}: {e}"
        return True, "OK"

    def load_tensors(self) -> Tuple[Dict[str, torch.Tensor], Dict]:
        ok, msg = self._verify_tensor_dir()
        if not ok:
            raise RuntimeError(f"[convert_to_pyg] tensors invalid: {msg}")

        meta = json.load(open(self.tensor_dir / "tensor_metadata.json", "r", encoding="utf-8"))
        tensors: Dict[str, torch.Tensor] = {}
        for k in self.KEYS:
            fp = self.tensor_dir / f"{k}.pt"
            obj = torch.load(fp, map_location="cpu", weights_only=True)
            self._log("  loaded", k, "shape=", getattr(obj, "shape", None))
            tensors[k] = obj
        return tensors, meta

    def save_pyg(self, tensors: Dict[str, torch.Tensor], meta: Dict):
        rename = {
            "X_train": "x_train",
            "X_val": "x_val",
            "X_test": "x_test",
            "y_train": "y_train",
            "y_val": "y_val",
            "y_test": "y_test",
        }

        written = []
        for k, v in tensors.items():
            kk = rename.get(k, k)
            dst = self.out_dir / f"{kk}.pt"
            _safe_torch_save(v, dst)
            written.append(dst.name)

        xtr = torch.load(self.out_dir / "x_train.pt", map_location="cpu", weights_only=True)
        ytr = torch.load(self.out_dir / "y_train.pt", map_location="cpu", weights_only=True)
        adj = torch.load(self.out_dir / "adj_matrix.pt", map_location="cpu", weights_only=True)

        pyg_meta = {
            "preprocessing_version": meta.get("preprocessing_version", 1),
            "normalization_stats": meta.get("normalization_stats"),
            "dataset": self.dataset,
            "num_nodes": int(adj.shape[0]),
            "sequence_length": int(xtr.shape[2]),  # [S,N,T,F]
            "prediction_length": int(ytr.shape[2]),
            "num_enhanced_features": int(xtr.shape[3]),
            "note": "X includes 4 time features at the end; y is traffic only",
            "normalization": meta.get("normalization_method", ""),
            "files": written,
        }
        _atomic_json_dump(pyg_meta, self.out_dir / "pyg_metadata.json")
        return pyg_meta

    def run(self):
        print(f"[convert_to_pyg] tensors -> {self.out_dir}")
        tensors, meta = self.load_tensors()
        return self.save_pyg(tensors, meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="./data")
    ap.add_argument("--dataset", type=str, required=True, choices=["PEMS04", "METR-LA", "PEMS-BAY"])
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    conv = TensorsToPyG(args.data_root, args.dataset, debug=args.debug)
    conv.run()
    print("OK")


if __name__ == "__main__":
    main()
