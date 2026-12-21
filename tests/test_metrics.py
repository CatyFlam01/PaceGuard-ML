import json

import pandas as pd
import pytest

from paceguard.metrics import evaluate


def test_fairness_uses_separate_denominators_and_scores_for_auc():
    frame = pd.DataFrame(
        {
            "sex": ["F"] * 4 + ["M"] * 5,
            "target": [1, 1, 0, 0, 1, 1, 0, 0, 0],
            "prediction": [1, 0, 1, 0, 1, 1, 1, 0, 0],
            "probability": [0.8, 0.4, 0.51, 0.1, 0.7, 0.6, 0.52, 0.2, 0.3],
        }
    )
    result = evaluate(frame)
    assert result["confusion"] == {"tn": 3, "fp": 2, "fn": 1, "tp": 3}
    assert result["positive_rate"] == pytest.approx(4 / 9)
    assert result["accuracy"] == pytest.approx(6 / 9)
    assert result["precision"] == pytest.approx(3 / 5)
    assert result["recall"] == pytest.approx(3 / 4)
    assert result["f1"] == pytest.approx(6 / 9)
    assert result["roc_auc"] == pytest.approx(18 / 20)
    assert result["dp_gap"] == pytest.approx(3 / 5 - 2 / 4)
    assert result["tpr_gap"] == pytest.approx(1 / 2)
    assert result["fpr_gap"] == pytest.approx(1 / 2 - 1 / 3)
    assert result["equalized_odds_gap"] == pytest.approx(1 / 2)
    female = result["by_sex"]["F"]
    assert female["positives"] == 2
    assert female["f1"] == 0.5
    assert female["tpr_ci95"] == pytest.approx([0.09453, 0.90547], abs=1e-5)
    json.dumps(result, allow_nan=False)


def test_undefined_metrics_are_null_and_all_groups_are_counted():
    frame = pd.DataFrame(
        {
            "sex": ["F", "M", "X", None],
            "target": [0, 0, 0, 0],
            "prediction": [0, 0, 0, 0],
            "probability": [0.3, 0.2, 0.1, 0.0],
        }
    )
    result = evaluate(frame)
    assert set(result["by_sex"]) == {"F", "M", "X", "Unknown"}
    assert sum(group["rows"] for group in result["by_sex"].values()) == 4
    assert result["by_sex"]["F"]["tpr_ci95"] is None
    for metric in (
        "roc_auc",
        "precision",
        "recall",
        "f1",
        "tpr_gap",
        "equalized_odds_gap",
    ):
        assert result[metric] is None
    assert result["dp_gap"] == result["fpr_gap"] == 0
    json.dumps(result, allow_nan=False)


def test_missing_group_has_no_gap_even_when_all_predictions_are_correct():
    frame = pd.DataFrame(
        {
            "sex": ["M", "M"],
            "target": [0, 1],
            "prediction": [0, 1],
            "probability": [0.1, 0.9],
        }
    )
    result = evaluate(frame)
    assert result["f1"] == 1
    assert result["dp_gap"] is None
    assert result["equalized_odds_gap"] is None


@pytest.mark.parametrize(
    ("column", "invalid"),
    [
        ("target", 2),
        ("prediction", -1),
        ("probability", 1.1),
        ("probability", float("nan")),
    ],
)
def test_rejects_invalid_values(column, invalid):
    row = {"sex": "F", "target": 0, "prediction": 0, "probability": 0.2}
    row[column] = invalid
    with pytest.raises(ValueError, match=column):
        evaluate(pd.DataFrame([row]))
