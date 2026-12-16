import math

from st_dacp_net.cli import run


def test_three_horizon_smoke():
    result = run(1, 42)
    assert len(result["horizon_mae"]) == 3
    assert math.isfinite(result["mae"])
