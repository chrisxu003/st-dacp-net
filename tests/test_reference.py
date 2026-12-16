import pytest

from st_dacp_net.research import check_equal, execute


def test_numeric_reference_does_not_accept_missing_keys_or_rounding_drift():
    check_equal({"auc": 0.81230001}, {"auc": 0.8123})
    with pytest.raises(ValueError):
        check_equal({"auc": 0.8127}, {"auc": 0.8123})
    with pytest.raises(ValueError):
        check_equal({}, {"auc": 0.8123})


def test_reference_is_read_only(tmp_path):
    with pytest.raises(SystemExit):
        execute(["--out", str(tmp_path / "new"), "--reference", str(tmp_path / "metrics.json")])
    assert not (tmp_path / "new").exists()
