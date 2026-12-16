"""Build chronological traffic windows and export their graph and training statistics."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

from .convert_to_pyg import TensorsToPyG
from .data_loader import TrafficDataLoader
from .data_preprocessing import DataPreprocessor

ALL = ["PEMS04", "METR-LA", "PEMS-BAY"]


def parse_datasets(s: str | None) -> List[str]:
    if not s:
        return ALL[:]
    items = [x.strip() for chunk in s.split(",") for x in chunk.split() if x.strip()]
    if not items or any(x not in ALL for x in items):
        raise ValueError(f"Unknown dataset; choose from {ALL}")
    return list(dict.fromkeys(items))


def exists_pyg(root: Path, ds: str) -> bool:
    return (root / "pyg_data" / ds / "pyg_metadata.json").exists()


def prep_one(
    root: Path, ds: str, seq_len: int, pred_len: int, force: bool, skip_if_ready: bool
) -> Tuple[bool, str]:
    print(f"\n====== [{ds}] ======")
    if skip_if_ready and not force and exists_pyg(root, ds):
        import json

        meta = json.loads(
            (root / "pyg_data" / ds / "pyg_metadata.json").read_text(encoding="utf-8")
        )
        if (
            meta.get("preprocessing_version") != 2
            or meta.get("sequence_length") != seq_len
            or meta.get("prediction_length") != pred_len
        ):
            return False, f"{ds}: stale prepared data; rebuild explicitly with --force"
        print(f"⚡ 已检测到 pyg_data/{ds}/pyg_metadata.json，跳过（如需重建加 --force）")
        return True, f"{ds}: skipped"
    try:
        # ① raw -> processed
        print("① raw -> processed ...")
        loader = TrafficDataLoader(str(root), ds)
        split, adj, stats = loader.run(seq_len=seq_len, pred_len=pred_len, force=force)
        print(
            f"   ✔ processed/{ds}: X_train={split['X_train'].shape}, "
            f"y_train={split['y_train'].shape}, adj={adj.shape}, norm={stats['traffic']['method']}"
        )
        # ② processed -> tensors
        print("② processed -> tensors (atomic+verify) ...")
        dp = DataPreprocessor(str(root), ds)
        _tensors, _meta = dp.run(seq_len=seq_len, pred_len=pred_len)
        print(f"   ✔ tensors/{ds}: saved 9 tensors with format [S,N,T,F]")
        # ③ tensors -> pyg
        print("③ tensors -> pyg_data ...")
        TensorsToPyG(str(root), ds).run()
        print(f"   ✔ pyg_data/{ds}: {root / 'pyg_data' / ds}")
        return True, f"{ds}: OK"
    except Exception as e:
        return False, f"{ds}: failed -> {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--datasets",
        type=str,
        default=None,
        help='Comma/space separated (default: "PEMS04, METR-LA, PEMS-BAY")',
    )
    ap.add_argument("--data_root", type=str, default="./data")
    ap.add_argument("--seq_len", type=int, default=12)
    ap.add_argument("--pred_len", type=int, default=12)
    ap.add_argument("--force", action="store_true", help="rebuild processed even if files exist")
    ap.add_argument(
        "--skip_if_ready", action="store_true", help="skip dataset if pyg_data already exists"
    )
    args = ap.parse_args()

    root = Path(args.data_root).resolve()
    datasets = parse_datasets(args.datasets)

    print("data_root =", root)
    print("datasets  =", ", ".join(datasets))
    print("seq/pred  =", args.seq_len, "/", args.pred_len)
    if args.force:
        print("force     = True")

    results = []
    for ds in datasets:
        ok, msg = prep_one(root, ds, args.seq_len, args.pred_len, args.force, args.skip_if_ready)
        results.append(("OK" if ok else "FAIL", msg))

    print("\n====== Summary ======")
    for st, msg in results:
        print(f"[{st}] {msg}")
    if any(st == "FAIL" for st, _ in results):
        raise SystemExit(1)

    print("Prepared datasets:", ", ".join(datasets))


if __name__ == "__main__":
    main()
