import json

import pytest

from st_dacp_net.research import check_equal, execute


def test_checkpoint_replay_is_independent_of_training(tmp_path, monkeypatch):
    folder = tmp_path / "run"
    args = ["--out", str(folder)]
    report = execute([*args, "--seeds", "9", "--epochs", "3"])
    assert report["summary"]
    with pytest.raises(FileExistsError):
        execute(args)

    def fail(*a, **kw):
        raise AssertionError("Replay must not retrain the model")

    monkeypatch.setattr("st_dacp_net.study.train", fail)
    other = execute([*args, "--verify"])
    check_equal(other["summary"], report["summary"])
    file = folder / "report.json"
    damaged = json.loads(file.read_text(encoding="utf-8"))
    metrics = damaged["runs"][0]["evaluation"]["metrics"]
    metrics[next(iter(metrics))] += 0.5
    file.write_text(json.dumps(damaged), encoding="utf-8")
    with pytest.raises(ValueError, match="evaluation"):
        execute([*args, "--verify"])


def test_refuse_duplicate_seeds(tmp_path):
    with pytest.raises(ValueError, match="distinct"):
        execute(["--out", str(tmp_path / "run"), "--seeds", "4", "4"])
