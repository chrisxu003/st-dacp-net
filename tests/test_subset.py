import numpy as np
import pytest

from st_dacp_net.study import connected_subset


def test_subset_tracks_actual_roads():
    a = np.zeros((6, 6))
    a[5, 0] = a[1, 5] = a[3, 4] = 1
    assert connected_subset(a, 3) == [0, 5, 1]
    with pytest.raises(ValueError):
        connected_subset(a, 4)
