"""Regression checks for the cutoff, class balance, and submitted monitoring snapshot."""

import json

import pandas as pd
import pytest

from paceguard.data import FEATURES, clean, simulate
from paceguard.download import ROOT
from paceguard.exporter import generate_metrics
from paceguard.report import render


def test_cutoff_and_strict_boundary():
    rows = pd.DataFrame(
        {
            "age": [29] * 4,
            "sex": ["W"] * 4,
            "5K": [1500] * 4,
            "10K": [3000] * 4,
            "15K": [4600, 4600, 2000, None],
            "HALF": [6500] * 4,
            "finish": [13975, 13976, 13975, 13975],
        }
    )
    result = clean(rows)
    assert result.target.tolist() == [0, 1]
    assert result.sex.tolist() == ["F", "F"]
    assert result.pace_15.tolist() == [320, 320]
    assert result[FEATURES].iloc[0].equals(result[FEATURES].iloc[1])
    assert not set(FEATURES).intersection(
        {"sex", "RunnerID", "HALF", "finish", "target"}
    )


def test_controlled_shifts_do_not_relabel_runners():
    rows = pd.DataFrame({"age": range(20, 40), "target": [0, 1] * 10})
    original = rows.copy()
    current = simulate(rows, shift_age=True, shift_labels=True)
    assert len(current) == 12
    assert (current.age == rows.loc[current.index, "age"] + 5).all()
    assert current.target.equals(rows.loc[current.index, "target"])
    assert rows.equals(original)
    pd.testing.assert_frame_equal(
        current, simulate(rows, shift_age=True, shift_labels=True)
    )


def test_submitted_evidence_agrees():
    report = ROOT / "reports"
    result = json.loads((report / "summary.json").read_text(encoding="utf-8"))
    assert render(result) == (report / "index.html").read_text(encoding="utf-8")
    assert generate_metrics(result) == (report / "metrics.prom").read_bytes()
    assert result["reference"]["rows"] + result["reserved"] == result["nyc_valid_rows"]
    for key in ("reference", "current", "age_only", "labels_only", "boston_2024"):
        sample = result[key]
        counts = sample["confusion"]
        assert sum(counts.values()) == sample["rows"]
        assert (
            sum(group["rows"] for group in sample["by_sex"].values()) == sample["rows"]
        )
        assert sample["f1"] == pytest.approx(
            2 * counts["tp"] / (2 * counts["tp"] + counts["fp"] + counts["fn"])
        )
    for key in ("drift", "external_drift"):
        assert set(result[key]) == {*FEATURES, "target"}
        for item in result[key].values():
            assert item["detected"] == (item["score"] >= item["threshold"])
    assert {k for k, v in result["drift"].items() if v["detected"]} == {
        "age",
        "target",
        "pace_change",
    }
    original = result["reference"]["confusion"]
    older = result["age_only"]["confusion"]
    changes = result["age_decision_changes"]
    assert (older["tp"] + older["fp"]) - (original["tp"] + original["fp"]) == (
        changes["added"] - changes["removed"]
    )
    assert result["current"]["f1"] < 0.9 * result["reference"]["f1"]
    alerts = json.loads((report / "alerts.json").read_text(encoding="utf-8"))["data"][
        "alerts"
    ]
    alarm = next(
        row for row in alerts if row["labels"]["alertname"] == "PaceGuardF1Low"
    )
    assert alarm["state"] == "firing"
    assert float(alarm["value"]) == pytest.approx(result["current"]["f1"])
