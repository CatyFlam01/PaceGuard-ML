"""Проверки содержания и корректности экспорта Prometheus."""

import pytest
from prometheus_client.parser import text_string_to_metric_families

from paceguard.exporter import generate_metrics


@pytest.fixture
def summary():
    metrics = {
        "rows": 100,
        "positive_rate": 0.4,
        "f1": 0.8,
        "precision": 0.8,
        "recall": 0.8,
        "dp_gap": 0.1,
        "tpr_gap": 0.02,
    }
    return {
        "reference": metrics,
        "current": {**metrics, "f1": 0.6, "precision": 0.6, "recall": 0.6},
        "drift": {
            "age": {"score": 0.41, "detected": True},
            "pace_5": {"score": 0.01, "detected": False},
        },
        "metadata": {"RunnerID": "private-runner-id"},
    }


def test_exports_valid_prometheus_samples_without_personal_data(summary):
    text = generate_metrics(summary).decode("utf-8")
    assert "private-runner-id" not in text
    values = {
        (sample.name, tuple(sample.labels.items())): sample.value
        for family in text_string_to_metric_families(text)
        for sample in family.samples
    }
    assert values["paceguard_f1", (("sample", "reference"),)] == 0.8
    assert values["paceguard_f1", (("sample", "current"),)] == 0.6
    assert values["paceguard_drift_detected", (("column", "age"),)] == 1
    assert values["paceguard_drift_detected", (("column", "pace_5"),)] == 0
    assert values["paceguard_drift_score", (("column", "age"),)] == 0.41
    assert values["paceguard_tpr_gap", (("sample", "current"),)] == 0.02


def test_new_report_replaces_old_series_and_skips_undefined_gap(summary):
    generate_metrics(summary)
    del summary["drift"]["pace_5"]
    summary["current"]["tpr_gap"] = None
    text = generate_metrics(summary).decode("utf-8")
    assert 'column="pace_5"' not in text
    assert 'paceguard_tpr_gap{sample="current"}' not in text
    assert 'paceguard_tpr_gap{sample="reference"}' in text


@pytest.mark.parametrize(
    ("field", "value"),
    [("f1", float("nan")), ("f1", 1.1), ("precision", -0.5), ("rows", 0)],
)
def test_invalid_report_is_rejected(summary, field, value):
    summary["current"][field] = value
    with pytest.raises(ValueError, match=field):
        generate_metrics(summary)
