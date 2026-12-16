"""Read road observations and directed edges. Fit normalization on the training prefix."""

import json
import re
from pathlib import Path
from typing import Dict, Tuple

import h5py
import numpy as np
import pandas as pd

DATASETS = {"PEMS04", "METR-LA", "PEMS-BAY"}


def _ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


class TrafficDataLoader:
    def __init__(self, data_root: str = "../data", dataset: str = "PEMS04", verbose: bool = True):
        assert dataset in DATASETS, f"dataset must be one of {DATASETS}"
        self.dataset = dataset
        self.verbose = verbose

        # ---- data_root 自动探测（避免因工作目录不同找不到文件）----
        root = Path(data_root)
        candidates = [
            root,
            Path.cwd() / "data",
            Path.cwd().parent / "data",
            Path(__file__).resolve().parents[1] / "data",
        ]
        final = None
        for c in candidates:
            if (c / "raw" / dataset).exists():
                final = c
                break
        self.data_root = final if final is not None else root
        self.raw = self.data_root / "raw" / dataset
        self.proc = self.data_root / "processed" / dataset
        _ensure_dir(self.raw)
        _ensure_dir(self.proc)

        if self.verbose:
            print(f"[DataRoot] {self.data_root} | dataset={self.dataset}")

    # ---------- H5 helper：从任意层级提取二维/三维数据集 ----------
    def _extract_array_from_h5(self, h5_path: Path) -> np.ndarray:
        assert h5_path.exists(), f"Missing H5: {h5_path}"
        with h5py.File(h5_path, "r") as f:
            cands = []  # (priority, name, ndarray)
            pat = re.compile(r"(speed|values|data|block0_values)", re.IGNORECASE)

            def visit(name, obj):
                if isinstance(obj, h5py.Dataset):
                    try:
                        arr = obj[()]
                    except Exception:
                        return
                    if not isinstance(arr, np.ndarray):
                        return
                    if arr.dtype.kind not in "fiu":  # 仅数值
                        return
                    if arr.ndim not in (2, 3):
                        return
                    # 候选评分：包含关键词优先、元素多者优先
                    pri = (1 if pat.search(name or "") else 0, arr.size)
                    cands.append((pri, name, arr))

            f.visititems(visit)

        if not cands:
            raise RuntimeError(
                f"No 2D/3D numeric dataset found in {h5_path}. "
                f"Please inspect file structure with h5py."
            )

        # 选最高优先级
        cands.sort(key=lambda x: (x[0][0], x[0][1]), reverse=True)
        _, name, arr = cands[0]

        # 若是三维且末维=1，则压成二维
        if arr.ndim == 3:
            if arr.shape[-1] == 1:
                arr = arr[..., 0]
            else:
                # 选择最接近 [T, N, 1] 的切片
                # 例如 [C, N, T] / [N, T, C] 等，取首/末通道
                if arr.shape[0] < arr.shape[1]:
                    arr = arr[0]
                elif arr.shape[-1] < arr.shape[0]:
                    arr = arr[..., 0]
                else:
                    arr = arr[0]

        if self.verbose:
            print(f"[H5] selected dataset: {name} | shape={arr.shape} | dtype={arr.dtype}")

        if arr.ndim != 2:
            raise RuntimeError(f"Selected dataset is not 2D after squeeze: shape={arr.shape}")

        return np.asarray(arr)

    # ---------- Raw loading ----------
    def _load_raw_pems04(self) -> Tuple[np.ndarray, np.ndarray, str]:
        csv = self.raw / "PEMS04.csv"
        npz = self.raw / "PEMS04.npz"
        start_date = "2018-01-01"
        traffic, adj = None, None

        if npz.exists():
            data = np.load(npz, allow_pickle=False)
            for k in ["data", "x", "traffic_data", "flow", "speed"]:
                if k in data:
                    traffic = data[k]
            for k in ["adj_matrix", "adj_mx", "adjacency", "adj"]:
                if k in data:
                    adj = data[k]
        else:
            raise FileNotFoundError(
                f"PEMS04.npz is required under {self.raw}; CSV contains roads, not observations"
            )

        if traffic is None:
            raise ValueError("No traffic array found in PEMS04.npz")

        if traffic.ndim == 2:  # [T,N] -> [T,N,1]
            traffic = traffic[..., None]
        if adj is None:
            if not csv.exists():
                raise FileNotFoundError("PEMS04.csv road connectivity is required")
            edges = pd.read_csv(csv)
            if not {"from", "to", "cost"} <= set(edges.columns):
                raise ValueError("Expected PEMS04.csv columns: from,to,cost")
            src, dst = edges["from"].to_numpy(), edges["to"].to_numpy()
            costs = edges["cost"].to_numpy(dtype=np.float32)
            n = traffic.shape[1]
            if (
                len(costs) == 0
                or not np.isfinite(costs).all()
                or (costs < 0).any()
                or not np.isfinite(src).all()
                or not np.isfinite(dst).all()
                or (src != src.astype(int)).any()
                or (dst != dst.astype(int)).any()
                or (src < 0).any()
                or (dst < 0).any()
                or (src >= n).any()
                or (dst >= n).any()
            ):
                raise ValueError("Invalid PEMS04 road edges")
            adj = np.zeros((n, n), dtype=np.float32)
            scale = max(float(costs.std()), 1.0)
            # Receiver-row convention: an edge from s to d contributes to row d.
            adj[dst.astype(int), src.astype(int)] = np.exp(-np.square(costs / scale))
        return traffic.astype(np.float32), adj.astype(np.float32), start_date

    def _load_raw_metr(self) -> Tuple[np.ndarray, np.ndarray, str]:
        h5f = self.raw / "METR-LA.h5"
        pkl = self.raw / "adj_METR-LA.pkl"
        arr2d = self._extract_array_from_h5(h5f)  # [?, ?]
        # 统一到 [T,N]
        traffic2d = arr2d.T if arr2d.shape[0] < arr2d.shape[1] else arr2d
        traffic = traffic2d[..., None].astype(np.float32)  # [T,N,1]
        adj = self._load_adj_from_pickle(pkl)
        return traffic, adj, "2012-03-01"

    def _load_raw_bay(self) -> Tuple[np.ndarray, np.ndarray, str]:
        h5f = self.raw / "pems-bay.h5"
        pkl = self.raw / "adj_mx_bay.pkl"
        arr2d = self._extract_array_from_h5(h5f)
        traffic2d = arr2d.T if arr2d.shape[0] < arr2d.shape[1] else arr2d
        traffic = traffic2d[..., None].astype(np.float32)
        adj = self._load_adj_from_pickle(pkl)
        return traffic, adj, "2017-01-01"

    def _load_adj_from_pickle(self, pkl_path: Path) -> np.ndarray:
        import pickle as _pkl

        import numpy as _np

        with open(pkl_path, "rb") as f:
            obj = _pkl.load(f, encoding="latin1")

        candidates = []  # list of (priority, n, density, label, array)

        def consider(x, label: str):
            try:
                arr = _np.asarray(x)
            except Exception:
                return
            if arr.ndim != 2:
                return
            if arr.shape[0] != arr.shape[1]:
                return
            if not _np.issubdtype(arr.dtype, _np.number):
                return
            n = arr.shape[0]
            # 稀疏度作为一个辅助排序指标
            dens = float((arr != 0).sum()) / max(1, n * n)
            # 名称优先级：带有 adj / W 的更靠前
            name = label.lower()
            pri = 0
            if ("adj" in name) or (name.endswith("w")) or ("_w" in name):
                pri += 2
            if ("mx" in name) or ("matrix" in name):
                pri += 1
            candidates.append((pri, n, dens, label, arr))

        # 递归搜集候选
        def walk(y, prefix="root"):
            if isinstance(y, dict):
                for k, v in y.items():
                    consider(v, f"dict[{k}]")
                    # 避免过深递归，这里只展开一层就够用了
            elif isinstance(y, (list, tuple)):
                for i, v in enumerate(y):
                    consider(v, f"idx{i}")
                    if isinstance(v, dict):
                        for k2, v2 in v.items():
                            consider(v2, f"idx{i}:{k2}")
            else:
                consider(y, prefix)

        walk(obj)

        if not candidates:
            raise RuntimeError(
                f"No square numeric matrix found in {pkl_path}. "
                f"Please inspect the pickle structure."
            )

        # 排序：先按优先级，再按维度，再按稠密度
        candidates.sort(key=lambda z: (z[0], z[1], z[2]), reverse=True)
        pri, n, dens, label, W = candidates[0]
        if self.verbose:
            print(f"[Adj] picked {label} | shape={W.shape} | density≈{dens:.3f} | priority={pri}")

        W = _np.asarray(W, dtype=_np.float32)

        # Preserve weights; the model constructs normalized supports once.
        return W.copy()

    def load_raw(self) -> Tuple[np.ndarray, np.ndarray, str]:
        if self.dataset == "PEMS04":
            return self._load_raw_pems04()
        if self.dataset == "METR-LA":
            return self._load_raw_metr()
        return self._load_raw_bay()

    # ---------- Normalization ----------
    def normalize(self, data: np.ndarray, fit_end: int) -> Tuple[np.ndarray, Dict]:
        """
        data: [T,N,C] traffic-only (no time feats).
        统一使用 Z-score 归一化所有数据集
        """
        # 统一使用 z-score 归一化
        if not 0 < fit_end <= len(data) or not np.isfinite(data).all():
            raise ValueError("Invalid training boundary or nonfinite traffic observations")
        mean = data[:fit_end].mean(axis=(0, 1), keepdims=True)
        std = data[:fit_end].std(axis=(0, 1), keepdims=True)
        std = np.where(std < 1e-6, 1.0, std)  # 避免除零
        norm = (data - mean) / std

        stats = {
            "traffic": {"method": "z_score", "mean": mean.tolist(), "std": std.tolist()},
            "overall": {"original_shape": list(data.shape), "normalized_shape": list(norm.shape)},
        }
        return norm.astype(np.float32), stats

    # ---------- Time features & sequence making ----------
    def _gen_time_feats(self, T: int, start_date: str) -> np.ndarray:
        rng = pd.date_range(start=start_date, periods=T, freq="5min")
        dow = rng.dayofweek.values.astype(np.float32)
        mins = (rng.hour.values * 60 + rng.minute.values).astype(np.float32)
        feats = np.stack(
            [
                np.sin(2 * np.pi * dow / 7.0),
                np.cos(2 * np.pi * dow / 7.0),
                np.sin(2 * np.pi * mins / 1440.0),
                np.cos(2 * np.pi * mins / 1440.0),
            ],
            axis=1,
        ).astype(np.float32)  # [T,4]
        return feats

    def make_sequences(self, data: np.ndarray, seq_len: int, pred_len: int, start_date: str):
        """
        data: [T,N,C] (traffic)
        return X:[S,seq,N,C+4], y:[S,pred,N,C]
        """
        T, N, C = data.shape
        if seq_len < 1 or pred_len < 1 or T < seq_len + pred_len:
            raise ValueError("Insufficient observations or invalid window lengths")
        S = T - seq_len - pred_len + 1
        tf = self._gen_time_feats(T, start_date)  # [T,4]
        tf = np.repeat(tf[:, None, :], N, axis=1)  # [T,N,4]
        combo = np.concatenate([data, tf], axis=-1)  # [T,N,C+4]

        X = np.zeros((S, seq_len, N, C + 4), dtype=np.float32)
        y = np.zeros((S, pred_len, N, C), dtype=np.float32)
        for i in range(S):
            X[i] = combo[i : i + seq_len]
            y[i] = data[i + seq_len : i + seq_len + pred_len]
        return X, y

    # ---------- Split / Save / Load ----------
    def split(self, X: np.ndarray, y: np.ndarray, train=0.7, val=0.2):
        S = X.shape[0]
        tr = int(S * train)
        va = int(S * val)
        gap = y.shape[1] - 1
        if tr < 1 or va <= gap or S - tr - va <= gap:
            raise ValueError("Insufficient samples for disjoint train/validation/test targets")
        return {
            "X_train": X[:tr],
            "y_train": y[:tr],
            "X_val": X[tr + gap : tr + va],
            "y_val": y[tr + gap : tr + va],
            "X_test": X[tr + va + gap :],
            "y_test": y[tr + va + gap :],
        }

    def _save(self, split: Dict[str, np.ndarray], adj: np.ndarray, stats: Dict):
        for k, v in split.items():
            np.save(self.proc / f"{k}.npy", v)
        np.save(self.proc / "adj_matrix.npy", adj)
        with open(self.proc / "data_stats.json", "w") as f:
            json.dump(stats, f, indent=2)
        meta = {
            "preprocessing_version": 2,
            "normalization_stats": stats,
            "dataset": self.dataset,
            "num_nodes": int(adj.shape[0]),
            "sequence_length": int(split["X_train"].shape[1]),
            "prediction_length": int(split["y_train"].shape[1]),
            "num_features": int(split["X_train"].shape[3]),
            "num_traffic_features": int(split["y_train"].shape[3]),
            "normalization_method": stats["traffic"]["method"],
            "features_note": "X: traffic + last-4 time feats; y: traffic only",
        }
        with open(self.proc / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

    def _load_processed(self):
        try:
            keys = ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]
            split = {k: np.load(self.proc / f"{k}.npy") for k in keys}
            adj = np.load(self.proc / "adj_matrix.npy")
            with open(self.proc / "data_stats.json", "r") as f:
                stats = json.load(f)
            return split, adj, stats
        except FileNotFoundError:
            return None, None, None

    # ---------- Public pipeline ----------
    def run(self, seq_len=12, pred_len=12, force=False):
        if not force:
            s, a, st = self._load_processed()
            if s is not None:
                if (
                    st.get("preprocessing_version") != 2
                    or s["X_train"].shape[1] != seq_len
                    or s["y_train"].shape[1] != pred_len
                ):
                    raise ValueError(
                        "Cached data uses a different protocol/window; rebuild explicitly with --force"
                    )
                return s, a, st
        data, adj, start = self.load_raw()
        samples = len(data) - seq_len - pred_len + 1
        fit_end = int(samples * 0.7) + seq_len + pred_len - 1
        norm, stats = self.normalize(data, fit_end)
        stats.update(
            preprocessing_version=2,
            fit_end=fit_end,
            split_protocol="70/20/10 windows with disjoint targets",
        )
        X, y = self.make_sequences(norm, seq_len, pred_len, start)
        split = self.split(X, y)
        self._save(split, adj, stats)
        return split, adj, stats
