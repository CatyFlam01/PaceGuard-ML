"""One scheduled check per day, with the automated replay gated on fresh drift."""

import os
import subprocess
from datetime import timedelta
from pathlib import Path

import pendulum
from airflow import DAG
from airflow.exceptions import AirflowSkipException
from airflow.operators.python import PythonOperator
from airflow.sensors.python import PythonSensor

PROJECT = Path(__file__).resolve().parents[1]
ML_PYTHON = os.getenv("ML_PYTHON", "/opt/ml/bin/python")


def execute_step(step):
    # Load PyCaret and MLflow only in an isolated child process during execution.
    subprocess.run([ML_PYTHON, "-u", "run.py", step], cwd=PROJECT, check=True)


def check_drift(**context):
    scenario = (context["dag_run"].conf or {}).get("scenario", "current")
    if scenario not in ("stable", "current"):
        raise ValueError("Expected stable or current")
    proc = subprocess.run(
        [ML_PYTHON, "-u", "run.py", "monitor", "--scenario", scenario],
        cwd=PROJECT,
        check=False,
    )
    if proc.returncode == 10:
        # Windows are immutable during each check. Re-evaluate on the next schedule.
        raise AirflowSkipException("No fresh drift exceeding threshold")
    proc.check_returncode()
    return True


with DAG(
    dag_id="paceguard_retraining",
    start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
    schedule="@daily",
    catchup=False,
    max_active_runs=1,
    default_args={"owner": "paceguard", "execution_timeout": timedelta(minutes=30)},
    tags=["paceguard", "pycaret", "mlflow"],
) as dag:
    baseline = PythonOperator(
        task_id="ensure_production", python_callable=execute_step, op_args=["bootstrap"]
    )
    sensor = PythonSensor(
        task_id="drift_sensor", python_callable=check_drift, mode="poke", timeout=300
    )
    fit = PythonOperator(
        task_id="pycaret_cv", python_callable=execute_step, op_args=["train"]
    )
    stage = PythonOperator(
        task_id="validate_and_stage", python_callable=execute_step, op_args=["stage"]
    )
    replay = PythonOperator(
        task_id="flask_ab", python_callable=execute_step, op_args=["replay"]
    )
    decide = PythonOperator(
        task_id="evaluate_and_promote", python_callable=execute_step, op_args=["decide"]
    )
    baseline >> sensor >> fit >> stage >> replay >> decide
