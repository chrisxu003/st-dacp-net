import pytest
import torch

from st_dacp_net.study import DEFAULTS, evaluate, prepare, synthetic, train


def test_held_out_shift_leaves_train_statistics_unchanged(monkeypatch):
    a = prepare(None, DEFAULTS, 1)
    raw, adj, start = synthetic()
    raw[a["fit_end"] :] += 900.0
    monkeypatch.setattr("st_dacp_net.study.synthetic", lambda: (raw, adj, start))
    b = prepare(None, DEFAULTS, 1)
    torch.testing.assert_close(a["tensors"]["x_train"], b["tensors"]["x_train"])
    assert a["metadata"] == b["metadata"]


def test_paired_evaluation_checks_graph():
    c = dict(DEFAULTS, epochs=1, width=8)
    d = prepare(None, c, 7)
    weights, _ = train(d, c, 7)
    out = evaluate(d, weights, c, 7)
    assert set(out["horizons"]) == {"directed", "self", "persistence"}
    assert all(len(y) == 12 for y in out["horizons"].values())
    d["road_sha256"] = "changed"
    with pytest.raises(ValueError, match="network changed"):
        evaluate(d, weights, c, 7)
