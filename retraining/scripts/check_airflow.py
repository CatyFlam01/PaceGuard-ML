"""Run in the Airflow image with an empty state and prepared data mounted read-only."""

import json
import os
import sys
from pathlib import Path

import airflow
import pendulum
from airflow.models import DagBag


def check():
    root = Path(__file__).resolve().parents[1]
    state = Path(os.environ["STATE_DIR"])
    if (state / "decision.json").exists():
        raise RuntimeError("Run integration checks with an empty STATE_DIR")
    bag = DagBag(dag_folder=str(root / "dags"), include_examples=False)
    assert not bag.import_errors, bag.import_errors
    dag = bag.dags["paceguard_retraining"]
    evidence = {
        "airflow": airflow.__version__,
        "dag_id": dag.dag_id,
        "schedule": dag.schedule_interval,
        "runs": [],
    }
    # Logical dates in the fixture do not represent the historical race dates.
    for day, scenario in enumerate(("stable", "current", "current"), start=1):
        run = dag.test(
            execution_date=pendulum.datetime(2026, 1, day, tz="UTC"),
            run_conf={"scenario": scenario},
        )
        tasks = {i.task_id: i.state for i in run.get_task_instances()}
        assert run.state == "success", tasks
        assert len(tasks) == 6 and tasks["ensure_production"] == "success"
        assert all(
            outcome == ("success" if day == 2 else "skipped")
            for key, outcome in tasks.items()
            if key != "ensure_production"
        ), tasks
        snapshot = state / ("last_check.json" if day == 3 else "monitor.json")
        signal = json.loads(snapshot.read_text(encoding="utf-8"))
        window = signal["windows"][scenario]
        assert signal["retrain"] == (day == 2)
        assert signal["consumed"] == (day == 3)
        assert window["drift"] == (window["max_psi"] > window["threshold"])
        assert window["drift"] == (day != 1)
        evidence["runs"].append(
            {
                "id": run.run_id,
                "scenario": scenario,
                "state": run.state,
                "tasks": tasks,
                "max_psi": window["max_psi"],
                "threshold": window["threshold"],
                "retrain": signal["retrain"],
                "consumed": signal["consumed"],
            }
        )
        if day == 1:
            assert not (state / "candidate.json").exists()
        if day == 2:
            decision_bytes = (state / "decision.json").read_bytes()
    assert (state / "decision.json").read_bytes() == decision_bytes
    result = json.loads(decision_bytes)
    for field in ("experiment_id", "n", "decision", "before", "after", "primary"):
        evidence[field] = result[field]
    return evidence


if __name__ == "__main__":
    output = check()
    print("AIRFLOW_EVIDENCE=" + json.dumps(output), flush=True)
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(
            json.dumps(output, indent=2) + "\n", encoding="utf-8"
        )
