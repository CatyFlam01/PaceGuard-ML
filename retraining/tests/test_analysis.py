import gzip
import json

import numpy as np
import pandas as pd
import pytest

from pipeline.analysis import analyze, render_markdown


def trial(n=500):
    # A пропускает половину замедлений и предупреждает половину остальных.
    # B не ошибается. Доли классов одинаковы.
    truth = np.arange(2 * n) % 2
    predicted = truth.copy()
    predicted[:n] = np.arange(n) % 4 >= 2
    return pd.DataFrame(
        {
            "request_id": np.arange(2 * n),
            "user_id": np.arange(2 * n),
            "experiment_id": "test",
            "arm": np.repeat(["A", "B"], n),
            "version": np.repeat(["1", "2"], n),
            "y_true": truth,
            "prediction": predicted,
            "probability": 0.1 + 0.8 * predicted,
            "share_b": 0.5,
            "threshold": np.repeat([0.3275, 1 / 3], n),
        }
    )


def test_metrics_direction_and_report():
    df = trial()
    result = analyze(df)
    a, b = result["arms"]["A"], result["arms"]["B"]
    assert a["confusion_matrix"] == [[125, 125], [125, 125]]
    assert a["value_per_request"] == -0.25
    assert a["conversion_rate"] == 0.25
    assert a["engagement_rate"] == 0.5
    assert b["value_total"] == 250
    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert a[metric] == 0.5
        assert b[metric] == 1
    test = result["primary"]
    assert test["delta"] == 0.75
    assert test["delta_per_1000"] == 750
    assert test["p_value"] < 0.05
    assert 0 < test["ci95"][0] < 0.75 < test["ci95"][1]
    assert result["srm"]["p_value"] == 1
    assert result["accuracy_test"]["method"] == "χ² Пирсона"
    assert result["accuracy_test"]["p_value"] < 0.05
    assert result["promote"] is True
    report = render_markdown(json.loads(json.dumps(result, allow_nan=False)))
    assert "Перевести B в Production" in report
    assert "Все пять условий выполнены." in report
    assert "| A | Замедление | 125 | 125 |" in report
    assert analyze(df.sample(frac=1, random_state=10)) == result


def test_negative_significant_effect_stays_in_staging():
    df = trial()
    df["arm"] = df.arm.map({"A": "B", "B": "A"})
    result = analyze(df)
    assert result["primary"]["p_value"] < 0.05
    assert result["primary"]["ci95"][1] < 0
    assert not result["checks"]["recall"]
    assert not result["checks"]["accuracy"]
    assert result["decision"] == "keep"
    report = render_markdown(result)
    assert "снизилась доля верных ответов" in report.lower()
    assert "снизилась доля обнаруженных замедлений" in report.lower()


def test_sample_size_and_srm_can_each_block_a_win():
    small = analyze(trial(496))
    assert small["checks"]["value"]
    assert not small["checks"]["sample_size"]
    assert not small["promote"]
    srm = analyze(trial().assign(share_b=0.3))
    assert srm["srm"]["p_value"] < 0.01
    assert srm["checks"]["value"]
    assert not srm["promote"]


@pytest.mark.parametrize(
    "guard, a, b",
    [
        ("accuracy", (0, 0), (150, 170)),
        ("recall", (250, 250), (249, 0)),
    ],
)
def test_guardrails_can_each_block_a_profitable_change(guard, a, b):
    df = trial().assign(prediction=0)
    for arm, (tp, fp) in zip(["A", "B"], [a, b]):
        group = df[df.arm == arm]
        df.loc[group[group.y_true == 1].index[:tp], "prediction"] = 1
        df.loc[group[group.y_true == 0].index[:fp], "prediction"] = 1
    df["probability"] = df.prediction
    result = analyze(df)
    assert [key for key, passed in result["checks"].items() if not passed] == [guard]
    assert not result["promote"]


def test_no_effect_and_no_errors():
    df = trial(4)
    df["prediction"] = df.y_true
    df["probability"] = df.y_true
    result = analyze(df)
    assert result["primary"]["p_value"] == 1
    assert result["accuracy_test"]["method"] == "Fisher"
    assert result["accuracy_test"]["p_value"] == 1
    assert result["srm"]["method"] == "биномиальный тест"
    assert not result["promote"]
    json.dumps(result, allow_nan=False)


def test_ranking_uses_probabilities_even_when_no_predictions_are_positive():
    df = trial().assign(prediction=0)
    df["probability"] = df.y_true * 0.3
    result = analyze(df)
    assert result["arms"]["A"]["precision"] is None
    assert result["arms"]["A"]["roc_auc"] == 1
    assert "н/д" in render_markdown(result)


@pytest.mark.parametrize(
    "column, value",
    [
        ("request_id", 1),
        ("user_id", 500),
        ("experiment_id", "other"),
        ("arm", "C"),
        ("version", "3"),
        ("version", "2"),
        ("version", "  "),
        ("share_b", 0.3),
        ("threshold", 0.4),
        ("threshold", np.inf),
        ("threshold", -0.01),
        ("probability", np.inf),
        ("probability", -0.3),
        ("probability", 0.5),
        ("prediction", 0.7),
        ("y_true", np.nan),
    ],
)
def test_invalid_log(column, value):
    df = trial()
    if column in {"prediction", "y_true"}:
        df[column] = df[column].astype(float)
    df.loc[0, column] = value
    with pytest.raises(ValueError):
        analyze(df)


@pytest.mark.parametrize(
    "bad",
    [
        trial().iloc[:0],
        trial().iloc[:500],
        trial().drop(columns=["y_true"]),
        trial().assign(version="1"),
        trial().assign(share_b=0),
        trial().assign(y_true=1),
    ],
)
def test_incomplete_or_inconsistent_experiment(bad):
    with pytest.raises(ValueError):
        analyze(bad)


def test_threshold_inclusive_and_specific_to_each_version():
    frame = trial()
    frame.loc[frame.prediction == 1, "probability"] = frame.threshold
    result = analyze(frame)
    assert result["arms"]["A"]["threshold"] == 0.3275
    assert result["arms"]["B"]["threshold"] == 1 / 3
    with pytest.raises(ValueError):
        analyze(frame.assign(threshold=0.5))


def test_inconclusive_constant_utility_cannot_trigger_promotion():
    frame = trial()
    frame["prediction"] = 1 - frame.y_true
    frame["probability"] = frame.prediction
    with pytest.raises(ValueError):
        analyze(frame)


@pytest.fixture
def local_archive(tmp_path, monkeypatch):
    from app import choose_arm
    from pipeline import report
    from pipeline.config import write_json

    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(report, "STATE", tmp_path)
    df = trial(50)
    df["request_id"] = [f"r{i + 1}" for i in range(len(df))]
    df["user_id"] = [f"u{i + 1}" for i in range(len(df))]
    df["arm"] = df.user_id.map(lambda user: choose_arm(user, 0.5))
    df["version"] = df.arm.map({"A": "1", "B": "2"})
    df["threshold"] = df.arm.map({"A": 0.3275, "B": 1 / 3})
    df.loc[df.prediction == 1, "probability"] = df.threshold
    df["features"] = [
        {"age": 31, "pace_5": 300, "pace_10": 300, "pace_15": 300, "pace_change": 0}
    ] * len(df)
    df["timestamp"] = "2026-01-02T03:04:05+00:00"
    result = analyze(df)
    before = {"1": "Production", "2": "Staging"}
    candidate = {
        "version": "2",
        "threshold": 1 / 3,
        "stages": before,
        "gate": {"min_auc": 0.6, "min_recall": 0.45},
        "metrics": {"auc": 0.8, "recall": 0.7, "accuracy": 0.65},
        "models_logged": 5,
        "winner": "gbc",
    }
    result.update(
        before=before,
        after=before,
        baseline={
            "version": "1",
            "threshold": 0.3275,
            "metrics": {"auc": 0.75, "recall": 0.71, "accuracy": 0.6},
        },
        candidate=candidate,
        data={"sha256": "test"},
        period_utc=[df.timestamp.min(), df.timestamp.max()],
        journal_sha256=report._archive(
            df.sample(frac=1, random_state=7), tmp_path / "requests.jsonl.gz"
        ),
    )
    write_json(tmp_path / "decision.json", result)
    rows = pd.DataFrame(df.features.tolist()).assign(target=df.y_true)
    monkeypatch.setattr(report, "windows", lambda: ({"replay": rows}, result["data"]))
    return result, rows


def test_archived_experiment_verifies_without_raw_data_and_with_original_labels(
    tmp_path, local_archive
):
    from pipeline import report
    from pipeline.config import write_json

    result, rows = local_archive
    candidate = result["candidate"]
    path = tmp_path / "decision.json"
    report.verify(tmp_path)
    candidate["threshold"] = 0.5
    write_json(path, result)
    with pytest.raises(ValueError, match="threshold"):
        report.verify(tmp_path)
    candidate["threshold"] = 1 / 3
    write_json(path, result)
    write_json(tmp_path / "data" / "windows.json", result["data"])
    report.verify(tmp_path)
    rows.loc[0, "target"] = 1 - rows.loc[0, "target"]
    with pytest.raises(ValueError, match="labels"):
        report.verify(tmp_path)
    with (tmp_path / "requests.jsonl.gz").open("ab") as out:
        out.write(b"modified")
    with pytest.raises(ValueError, match="checksum"):
        report.verify(tmp_path)


@pytest.mark.parametrize("with_http", [True, False])
def test_export_minimizes_public_records_without_changing_local_decision(
    tmp_path, local_archive, with_http
):
    from pipeline import report
    from pipeline.config import read_json, write_json

    result, rows = local_archive
    journal = tmp_path / "requests.jsonl.gz"
    original = journal.read_bytes()
    write_json(
        tmp_path / "monitor.json",
        {
            "scenario": "current",
            "windows": {
                "stable": {"n": 100, "max_psi": 0.04},
                "current": {"n": 100, "max_psi": 0.3, "threshold": 0.2},
                "reference": {"n": 100},
                "calibration": {"n": 50},
                "holdout": {"n": 50},
            },
        },
    )
    for name in ("experiments.json", "ranking.csv"):
        (tmp_path / name).write_text("test", encoding="utf-8")
    (tmp_path / "report.md").write_text("outdated", encoding="utf-8")
    if with_http:
        write_json(tmp_path / "http.json", {"status": "ok"})
    report.export()
    dest = tmp_path / "reports"
    text = (dest / "report.md").read_text(encoding="utf-8")
    assert "Оставить A в Production" in text
    assert "| B | v2 | 0,8000 | 65,00% | 70,00% | Staging | Staging |" in text
    assert (tmp_path / "report.md").read_text(encoding="utf-8") == "outdated"
    assert (dest / "http.json").exists() == with_http
    assert journal.read_bytes() == original
    assert read_json(tmp_path / "decision.json") == result
    published = read_json(dest / "decision.json")
    digest = published["journal_sha256"]
    assert digest != result["journal_sha256"]
    assert published == {**result, "journal_sha256": digest}
    with gzip.open(dest / journal.name, "rt", encoding="utf-8") as lines:
        records = [json.loads(line) for line in lines]
    assert len(records) == len(rows)
    assert all(set(record) == set(report.PUBLIC_COLUMNS) for record in records)
    assert not set(report.PUBLIC_COLUMNS).intersection({"features", *rows.columns})
    report.verify(dest)
    write_json(tmp_path / "data" / "windows.json", result["data"])
    report.verify(dest)
    rows.loc[0, "target"] = 1 - rows.loc[0, "target"]
    with pytest.raises(ValueError, match="labels"):
        report.verify(dest)
