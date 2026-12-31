"""Cross-check the published evidence without a running MLflow or Docker."""

from csv import DictReader

import pytest

from app import choose_arm
from pipeline.config import ROOT, read_json
from pipeline.report import save_report, verify

REPORTS = ROOT / "reports"


def test_recompute_public_experiment():
    verify(REPORTS)


def test_published_report_matches_the_decision(tmp_path):
    for file in ("monitor.json", "decision.json"):
        (tmp_path / file).write_bytes((REPORTS / file).read_bytes())
    save_report(tmp_path)
    text = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert text == (REPORTS / "report.md").read_text(encoding="utf-8")


def test_pycaret_and_mlflow_agree():
    candidate = read_json(REPORTS / "decision.json")["candidate"]
    with (REPORTS / "ranking.csv").open(encoding="utf-8") as file:
        ranking = list(DictReader(file))
    runs = read_json(REPORTS / "experiments.json")
    logged = {r["name"]: r for r in runs if "AUC" in r["metrics"]}
    assert len(logged) == len(ranking) == candidate["models_logged"] == 5
    assert len({r["run_id"] for r in logged.values()}) == len(ranking)
    assert candidate["winner"] == max(ranking, key=lambda row: float(row["AUC"]))["id"]
    for row in ranking:
        run = logged[row["Model"]]
        assert run["params"] and run["status"] == "FINISHED"
        for key in ["AUC", "Accuracy", "Recall", "F1"]:
            assert float(row[key]) == pytest.approx(run["metrics"][key], abs=1e-6)


def test_http_changes_and_versions():
    smoke = read_json(REPORTS / "http.json")
    trial = read_json(REPORTS / "decision.json")
    assert smoke["logged"] == len(smoke["routes"]) == 2 and smoke["status"] == "ok"
    assert [row["share_b"] for row in smoke["routes"]] == [0.3, 0.5]
    assert [row["arm"] for row in smoke["routes"]] == ["A", "B"]
    for row in smoke["routes"]:
        arm = choose_arm(smoke["user_id"], row["share_b"])
        assert arm == row["arm"]
        assert row["version"] == trial["arms"][arm]["version"]
        assert row["prediction"] == int(row["probability"] >= row["threshold"])


def test_airflow_matches_local_trial():
    replay = read_json(REPORTS / "decision.json")
    dag = read_json(REPORTS / "airflow.json")
    monitor = read_json(REPORTS / "monitor.json")
    assert monitor["data"] == replay["data"]
    assert dag["schedule"] == "@daily"
    assert dag["experiment_id"] != replay["experiment_id"]
    assert [run["retrain"] for run in dag["runs"]] == [False, True, False]
    for run in dag["runs"]:
        window = monitor["windows"][run["scenario"]]
        assert run["max_psi"] == pytest.approx(max(window["psi"].values()))
        assert run["threshold"] == window["threshold"]
        assert run["retrain"] == (
            not run["consumed"] and run["max_psi"] > run["threshold"]
        )
        assert run["state"] == "success"
        assert len(run["tasks"]) == 6
        for task, state in run["tasks"].items():
            active = run["retrain"] or task == "ensure_production"
            assert state == ("success" if active else "skipped")
    for key in ["n", "decision", "before", "after"]:
        assert dag[key] == replay[key]
    assert dag["primary"]["delta"] == pytest.approx(replay["primary"]["delta"])
    assert dag["primary"]["p_value"] == pytest.approx(replay["primary"]["p_value"])

    scheduled = read_json(REPORTS / "scheduler.json")
    assert scheduled["schedule"] == dag["schedule"]
    assert scheduled["run_type"] == "scheduled" and not scheduled["external_trigger"]
    assert scheduled["state"] == "success"
    assert scheduled["tasks"] == dag["runs"][1]["tasks"]
    assert scheduled["data_sha256"] == replay["data"]["sha256"]
    assert scheduled["experiment_id"] not in (
        dag["experiment_id"],
        replay["experiment_id"],
    )
    for key in ["n", "decision", "before", "after", "checks"]:
        assert scheduled[key] == replay[key]
    for key in ["delta", "p_value"]:
        assert scheduled["primary"][key] == pytest.approx(replay["primary"][key])
