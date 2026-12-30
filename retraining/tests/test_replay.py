"""Check the label join separately from the classification metrics."""

import json

import pandas as pd
import pytest

from pipeline import replay
from pipeline.config import read_json, write_json
from pipeline.data import FEATURES
from pipeline.replay import join_labels


@pytest.fixture
def sample():
    frame = pd.DataFrame(
        {
            "age": [30, 55, 24, 40, 25],
            "pace_5": [300] * 5,
            "pace_10": [310] * 5,
            "pace_15": [315] * 5,
            "pace_change": [0.05] * 5,
            "target": [0, 0, 1, 0, 1],
        }
    )
    rows = [
        {"request_id": f"r{i}", "user_id": f"u{i}", "features": record}
        for i, record in enumerate(frame[FEATURES].to_dict("records"), 1)
    ]
    return frame, rows


def test_join_matches_ids_when_requests_arrive_out_of_order(sample):
    frame, rows = sample
    result = join_labels(map(json.dumps, reversed(rows)), frame)
    truth = result.set_index("request_id").y_true
    for i, expected in enumerate(frame.target, 1):
        assert truth[f"r{i}"] == expected


@pytest.mark.parametrize(
    "error", ["missing", "extra", "modified", "user", "duplicate", "empty"]
)
def test_join_rejects_bad_requests(sample, error):
    frame, rows = sample
    if error == "missing":
        rows.pop()
    elif error == "extra":
        rows.append(dict(rows[0], request_id="x"))
    elif error == "modified":
        rows[1]["features"]["age"] += 1
    elif error == "user":
        rows[1]["user_id"] = "alien"
    elif error == "empty":
        rows.clear()
    else:
        rows.append(rows[0])
    with pytest.raises(ValueError):
        join_labels(map(json.dumps, rows), frame)


def test_replay_serves_each_runner_before_join(sample, monkeypatch, tmp_path):
    class Estimator:
        def predict_proba(self, frame):
            assert list(frame.columns) == FEATURES and len(frame) == 1
            return [[0.5, 0.5]]

    frame, _ = sample
    monkeypatch.setattr(replay, "windows", lambda: ({"replay": frame}, {}))
    monkeypatch.setattr(replay, "STATE", tmp_path)
    monkeypatch.setattr(replay, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(replay, "SHARE_B", 0.5)
    pair = {"A": ("1", Estimator(), 0.5), "B": ("2", Estimator(), 0.7)}
    monkeypatch.setattr("pipeline.registry.load_models", lambda: pair)
    write_json(tmp_path / "baseline.json", {"version": "1", "threshold": 0.5})
    write_json(tmp_path / "candidate.json", {"version": "2", "threshold": 0.6})
    with pytest.raises(RuntimeError, match="threshold"):
        replay.replay()
    assert not replay.LOGS.exists()
    write_json(tmp_path / "candidate.json", {"version": "2", "threshold": 0.7})
    replay.replay()
    metadata = read_json(tmp_path / "replay.json")
    log = replay.LOGS / (metadata["experiment_id"] + ".jsonl")
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == metadata["n"] == len(frame)
    assert all("target" not in line and "y_true" not in line for line in lines)
    scored = join_labels(lines, frame)
    assert scored.arm.tolist() == ["A", "B", "B", "A", "B"]
    assert scored.prediction.tolist() == [1, 0, 0, 1, 0]
    assert scored.y_true.tolist() == frame.target.tolist()
    write_json(tmp_path / "decision.json", {"decision": "keep"})
    with pytest.raises(RuntimeError, match="completed"):
        replay.replay()
