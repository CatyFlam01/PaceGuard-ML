"""Drift, selection gates and the two possible registry outcomes."""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from pipeline import monitor, registry, train
from pipeline.config import read_json, write_json
from pipeline.data import FEATURES
from pipeline.drift import measure


def sample():
    return pd.DataFrame({name: np.arange(20) for name in FEATURES})


def test_target_is_invisible_and_threshold_is_strict():
    reference = sample().assign(target=0)
    current = sample().assign(target=1)
    assert measure(reference, current, threshold=0)["max_psi"] == 0
    current.age += 15
    signal = measure(reference, current)
    assert signal["drift"] and set(signal["psi"]) == set(FEATURES)
    assert not measure(reference, current, signal["max_psi"])["drift"]
    for column, rows in signal["bins"].items():
        assert sum(r["reference_count"] for r in rows) == len(reference)
        assert sum(r["current_count"] for r in rows) == len(current)
        assert sum(r["contribution"] for r in rows) == pytest.approx(
            signal["psi"][column]
        )


@pytest.mark.parametrize("delta", [-1, 1])
def test_constant_feature_detects_both_tails(delta):
    ref = sample().assign(age=30)
    assert not measure(ref, ref)["drift"]
    assert measure(ref, ref.assign(age=30 + delta))["drift"]


@pytest.mark.parametrize("bad", [None, float("inf"), "26"])
def test_invalid_observations_stop_the_sensor(bad):
    with pytest.raises(ValueError):
        measure(sample(), sample().assign(age=bad))


@pytest.mark.parametrize("bad", [-1, np.nan, True])
def test_invalid_threshold(bad):
    with pytest.raises(ValueError):
        measure(sample(), sample(), bad)


def test_control_trigger_replay_and_stale_signal(tmp_path, monkeypatch):
    metadata = {"sha256": "batch-1"}
    frames = {
        "reference": sample(),
        "current": sample().assign(age=60),
        "stable": sample(),
    }
    for module in (train, monitor):
        monkeypatch.setattr(module, "STATE", tmp_path)
        monkeypatch.setattr(module, "windows", lambda: (frames, metadata))
        monkeypatch.setattr(module, "PSI_THRESHOLD", 0.2)
    assert not monitor.monitor("stable")
    with pytest.raises(RuntimeError, match="fresh"):
        train.training_window()
    assert monitor.monitor()
    assert train.training_window() == "current"
    with monkeypatch.context() as context:
        context.setattr(train, "PSI_THRESHOLD", 100.0)
        with pytest.raises(RuntimeError, match="stale"):
            train.training_window()
    write_json(tmp_path / "decision.json", {"data": metadata})
    assert not monitor.monitor()
    assert read_json(tmp_path / "last_check.json")["consumed"]
    assert read_json(tmp_path / "monitor.json")["retrain"]
    with pytest.raises(RuntimeError, match="fresh"):
        train.training_window()
    metadata["sha256"] = "batch-2"
    with pytest.raises(RuntimeError, match="STATE_DIR"):
        monitor.monitor()


def test_stage_blocked_before_registry_on_low_recall(tmp_path, monkeypatch):
    monkeypatch.setattr(train, "STATE", tmp_path)
    monkeypatch.setattr(train, "training_window", lambda: "current")
    monkeypatch.setattr(train, "MIN_RECALL", 0.45)
    monkeypatch.setattr(train, "MIN_AUC", 0.6)
    client = Mock()
    monkeypatch.setattr(train, "connect", client)
    write_json(
        tmp_path / "candidate.json",
        {"training_window": "current", "metrics": {"auc": 0.95, "recall": 0.44}},
    )
    with pytest.raises(RuntimeError, match="validation"):
        train.stage()
    client.assert_not_called()
    assert train.eligible({"auc": 0.6, "recall": 0.45})


@pytest.mark.parametrize("passed", [True, False])
def test_registry_promotes_only_on_unanimous_checks(passed, monkeypatch):
    client = Mock()
    monkeypatch.setattr(
        registry, "stages", lambda _: {"1": "Production", "2": "Staging"}
    )
    checks = dict.fromkeys(
        ["sample_size", "allocation", "value", "accuracy", "recall"], True
    )
    checks["recall"] = passed
    result = {
        "checks": checks,
        "arms": {"A": {"version": "1"}, "B": {"version": "2"}},
        "promote": passed,
        "decision": "promote" if passed else "keep",
    }
    registry.apply_decision(client, result)
    if passed:
        client.transition_model_version_stage.assert_called_once_with(
            registry.NAME, "2", "Production", archive_existing_versions=True
        )
    else:
        client.transition_model_version_stage.assert_not_called()
    result["promote"] = not passed
    with pytest.raises(ValueError):
        registry.apply_decision(client, result)
