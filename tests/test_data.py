import numpy as np
import pytest

from st_dacp_net.data.data_loader import TrafficDataLoader
from st_dacp_net.data.prepare_dataset import parse_datasets, prep_one
from st_dacp_net.train import load_traffic_data


def make_raw(root):
    folder = root / "raw" / "PEMS04"
    folder.mkdir(parents=True)
    data = np.arange(240 * 3, dtype=np.float32).reshape(240, 3, 1)
    np.savez(folder / "PEMS04.npz", data=data)
    (folder / "PEMS04.csv").write_text("from,to,cost\n0,1,1\n1,2,2\n", encoding="utf-8")
    return data


def test_stats_fit_only_train_and_targets_disjoint(tmp_path):
    raw = make_raw(tmp_path)
    loader = TrafficDataLoader(str(tmp_path), "PEMS04", verbose=False)
    splits, adj, stats = loader.run(seq_len=4, pred_len=3)
    assert (
        stats["traffic"]["mean"]
        == raw[: stats["fit_end"]].mean(axis=(0, 1), keepdims=True).tolist()
    )
    assert splits["y_train"].max() < splits["y_val"].min()
    assert splits["y_val"].max() < splits["y_test"].min()
    assert adj[1, 0] > 0 and adj[0, 1] == 0
    assert adj[2, 1] > 0 and adj[0, 2] == 0
    with pytest.raises(ValueError, match="Cached data"):
        loader.run(seq_len=5, pred_len=3)


def test_entire_preparation_preserves_custom_windows(tmp_path):
    make_raw(tmp_path)
    ok, message = prep_one(tmp_path, "PEMS04", 4, 3, False, False)
    assert ok, message
    data, metadata = load_traffic_data(str(tmp_path / "pyg_data" / "PEMS04"))
    assert data["x_train"].shape[2:] == (4, 5)
    assert data["y_train"].shape[2:] == (3, 1)
    assert metadata["preprocessing_version"] == 2
    assert metadata["normalization_stats"]["fit_end"] > 0
    ok, _ = prep_one(tmp_path, "PEMS04", 5, 3, False, True)
    assert not ok


def test_unknown_dataset_rejected():
    with pytest.raises(ValueError):
        parse_datasets("PEMSO4")
