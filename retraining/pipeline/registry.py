"""MLflow 2.x Registry. SQLite and the model files must share a persistent volume."""

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from .config import NAME, ROOT, STATE
from .data import windows


def connect():
    STATE.mkdir(parents=True, exist_ok=True)
    uri = "sqlite:///" + (STATE / "mlflow.db").as_posix()
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    client = MlflowClient()
    if client.get_experiment_by_name(NAME) is None:
        client.create_experiment(NAME, artifact_location=(STATE / "runs").as_uri())
    mlflow.set_experiment(NAME)
    return client


def record(model, sample, role, metrics, params, extra_files=()):
    """Store the fitted estimator on the same numeric schema as the router."""
    with mlflow.start_run(run_name=role) as run:
        mlflow.set_tags({"role": role, "data_sha256": windows()[1]["sha256"]})
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            model,
            "model",
            signature=infer_signature(sample, model.predict(sample)),
            input_example=sample,
            pip_requirements=str(ROOT / "requirements.txt"),
        )
        for path in extra_files:
            mlflow.log_artifact(str(path))
        return run.info.run_id


def stages(client):
    rows = client.search_model_versions(f"name='{NAME}'")
    return {str(row.version): row.current_stage for row in rows}


def register(client, run_id, stage, metrics):
    versions = client.search_model_versions(f"name='{NAME}'")
    version = next((v for v in versions if v.run_id == run_id), None)
    if version is None:
        version = mlflow.register_model(f"runs:/{run_id}/model", NAME)
    for key, value in metrics.items():
        client.set_model_version_tag(NAME, version.version, key, str(value))
    if version.current_stage != stage:
        client.transition_model_version_stage(
            NAME, version.version, stage, archive_existing_versions=True
        )
    return str(version.version)


def load_models():
    client = connect()
    models = {}
    for version, stage in stages(client).items():
        if stage in ("Production", "Staging"):
            # A failed experiment is retained in Staging for inspection, not for new traffic.
            if (
                stage == "Staging"
                and client.get_model_version(NAME, version).tags.get("ab_decision")
                == "keep"
            ):
                continue
            arm = "A" if stage == "Production" else "B"
            threshold = float(client.get_model_version(NAME, version).tags["threshold"])
            models[arm] = (
                version,
                mlflow.sklearn.load_model(f"models:/{NAME}/{version}"),
                threshold,
            )
    if "A" not in models:
        raise RuntimeError("Run bootstrap first")
    return models


def apply_decision(client, result):
    checks = result["checks"]
    expected = {"sample_size", "allocation", "value", "accuracy", "recall"}
    if (
        set(checks) != expected
        or any(type(v) is not bool for v in checks.values())
        or result["promote"] is not all(checks.values())
        or result["decision"] != ("promote" if result["promote"] else "keep")
    ):
        raise ValueError("Incomplete or inconsistent A/B decision")
    a, b = [result["arms"][k]["version"] for k in ("A", "B")]
    before = stages(client)
    if before.get(a) != "Production" or before.get(b) != "Staging":
        raise RuntimeError("Registry versions changed during the experiment")
    if result["promote"] and all(result["checks"].values()):
        client.transition_model_version_stage(
            NAME, b, "Production", archive_existing_versions=True
        )
    client.set_model_version_tag(NAME, b, "ab_decision", result["decision"])
    return stages(client)
