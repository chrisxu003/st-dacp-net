import math

import pytest
import torch

from st_dacp_net.evaluate import load_checkpoint
from st_dacp_net.model import EnhancedTCNBlock, _roll_future_time_feats, create_spatio_temporal_gnn
from st_dacp_net.train import (
    ModelEMA,
    TrainingConfig,
    checkpoint_payload,
    create_data_loaders,
    train_epoch,
    validate,
)


@pytest.fixture(autouse=True)
def deterministic_small_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(7)


def metadata():
    return dict(num_nodes=3, num_enhanced_features=5, sequence_length=4, prediction_length=3)


def test_regularizer_has_gate_gradients():
    model = create_spatio_temporal_gnn(metadata(), 8)
    model(torch.randn(2, 3, 4, 5), torch.ones(3, 3))
    reg = model.get_tadags_reg()
    assert reg.requires_grad
    reg.backward()
    grad = model.tadags_dir.weight_mlp[-1].weight.grad
    assert grad is not None and grad.abs().sum() > 0


def test_predictions_do_not_depend_on_other_batch_members():
    model = create_spatio_temporal_gnn(metadata(), 8).eval()
    x = torch.randn(2, 3, 4, 5)
    adj = torch.ones(3, 3)
    with torch.no_grad():
        together = model(x, adj)[0]
        separate = torch.cat([model(x[i : i + 1], adj)[0] for i in range(2)])
    torch.testing.assert_close(together, separate, atol=1e-6, rtol=1e-5)


def test_tcn_is_causal_and_preserves_length():
    block = EnhancedTCNBlock(2, 4, 3, 2)
    x = torch.randn(2, 2, 12)
    modified = x.clone()
    modified[..., 7:] += 100
    assert block(x).shape == (2, 4, 12)
    torch.testing.assert_close(block(x)[..., :7], block(modified)[..., :7])


def test_reverse_graph_and_mutation_invalidation():
    model = create_spatio_temporal_gnn(metadata(), 8)
    adj = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    up, down, _ = model.graph_supports(adj)
    assert up[1, 0] > 0 and down[0, 1] > 0
    assert up[0, 1] == 0 and down[1, 0] == 0
    torch.testing.assert_close(up.sum(1), torch.ones(3))
    torch.testing.assert_close(down.sum(1), torch.ones(3))
    assert model.graph_supports(adj)[0] is up
    adj[0, 2] = 1
    changed = model.graph_supports(adj)[0]
    assert changed is not up and changed[0, 2] > 0
    assert not any("cached" in k for k in model.state_dict())


def test_future_weekday_matches_discrete_encoding():
    angle = 2 * math.pi * 287 / 288
    last = torch.tensor([[[0.0, 1.0, math.sin(angle), math.cos(angle)]]])
    future = _roll_future_time_feats(last, 2)
    torch.testing.assert_close(future[0, 0, :, 0], torch.full((2,), math.sin(2 * math.pi / 7)))
    torch.testing.assert_close(future[0, 0, 0, 2:], torch.tensor([0.0, 1.0]), atol=1e-6, rtol=0)
    noon = torch.tensor([[[0.0, 1.0, 0.0, -1.0]]])
    assert _roll_future_time_feats(noon, 3)[..., 0].abs().max() < 1e-6


def test_training_backward_and_ema_reload(tmp_path):
    meta = metadata()
    model = create_spatio_temporal_gnn(meta, 8)
    ema = ModelEMA(model, decay=0.8)
    cfg = TrainingConfig()
    cfg.device = torch.device("cpu")
    cfg.hidden_dim, cfg.batch_size, cfg.num_workers = 8, 32, 0
    cfg.use_mixed_precision = False
    data = {}
    for split in ("train", "val", "test"):
        data["x_" + split] = torch.randn(3, 3, 4, 5)
        data["y_" + split] = torch.randn(3, 3, 3, 1)
    loaders = create_data_loaders(data, cfg)
    assert len(loaders["train"]) == 1
    adj = torch.ones(3, 3)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    loss = train_epoch(model, loaders["train"], opt, cfg, adj, ema=ema, epoch=1)
    assert math.isfinite(loss)
    metrics = validate(model, loaders["val"], cfg, adj, ema)
    payload = checkpoint_payload(model, meta, cfg, metrics, 1, ema)
    path = tmp_path / "best.ckpt"
    torch.save(payload, path)
    restored, ckpt = load_checkpoint(path)
    assert ckpt["weight_source"] == "ema"
    reproduced = validate(restored, loaders["val"], cfg, adj)
    assert reproduced["mae"] == pytest.approx(metrics["mae"])
    original = payload["model_state_dict"]["input_projection.0.weight"].clone()
    with torch.no_grad():
        ema.ema_model.input_projection[0].weight.add_(1)
    torch.testing.assert_close(payload["model_state_dict"]["input_projection.0.weight"], original)


def test_validation_weights_incomplete_batch():
    model = create_spatio_temporal_gnn(metadata(), 8)
    cfg = TrainingConfig()
    cfg.device, cfg.batch_size = torch.device("cpu"), 2
    cfg.use_mixed_precision = False
    data = {}
    for split in ("train", "val", "test"):
        data["x_" + split] = torch.randn(3, 3, 4, 5)
        data["y_" + split] = torch.randn(3, 3, 3, 1)
    loaders = create_data_loaders(data, cfg)
    result = validate(model, loaders["val"], cfg, torch.eye(3))
    assert result["val_loss"] == result["mae"]
