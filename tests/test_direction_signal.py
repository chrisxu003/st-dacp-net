"""A single sensor impulse distinguishes the forward and reverse operators."""

import pytest
import torch

from st_dacp_net import study
from st_dacp_net.model import TADAGSDir


def test_middle_sensor_pulse_moves_to_opposite_ends():
    d = study.prepare(None, study.DEFAULTS, 7)
    net = study.create_spatio_temporal_gnn(d["metadata"], 8)
    adj = torch.zeros(3, 3)
    adj[1, 0] = adj[2, 1] = 1
    up, down, _ = net.graph_supports(adj)
    pulse = torch.tensor([0.0, 1.0, 0.0]).reshape(1, 3, 1, 1)
    run = lambda support: TADAGSDir._batched_spatial(pulse, support).flatten().tolist()
    assert run(up) == pytest.approx([0.0, 0.5, 0.5])
    assert run(down) == pytest.approx([0.5, 0.5, 0.0])
    adj.zero_()
    for support in net.graph_supports(adj)[:2]:
        assert run(support) == pytest.approx([0.0, 1.0, 0.0])


def test_window_positions_use_first_maximum_on_a_tie():
    y = torch.tensor([1.0, 5.0, 5.0, 0.0]).reshape(1, 1, 4, 1)
    pred = torch.tensor([2.0, 3.0, 4.0, 5.0]).reshape_as(y)
    errors = study.error(pred, y)
    assert errors["peak_offset_steps"] == 2
    assert errors["mae"] == pytest.approx(sum(errors["horizon_mae"]) / 4)
