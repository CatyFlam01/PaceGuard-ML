"""Bootstrap the historical model and compare five classifiers on current data."""

import mlflow
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
)

from .config import (
    MIN_AUC,
    MIN_RECALL,
    MODELS,
    NAME,
    PSI_THRESHOLD,
    SEED,
    STATE,
    read_json,
    write_json,
)
from .data import windows, xy
from .drift import measure
from .registry import connect, record, register, stages

ALGORITHMS = ["lr", "dt", "rf", "gbc", "lightgbm"]
# TP +1, FP -1, FN -1, TN 0: a calibrated score favours warning above 1/3.
CANDIDATE_THRESHOLD = 1 / 3


def evaluate(model, frame, threshold):
    x, y = xy(frame)
    prob = model.predict_proba(x)[:, 1]
    return {
        "auc": float(roc_auc_score(y, prob)),
        "threshold": threshold,
        "f1": float(f1_score(y, prob >= threshold)),
        "accuracy": float(accuracy_score(y, prob >= threshold)),
        "recall": float(recall_score(y, prob >= threshold)),
    }


def bootstrap():
    client = connect()
    if "Production" in stages(client).values():
        return
    w, _ = windows()
    x, y = xy(w["reference"])
    # Rebuild the original PaceGuard classifier and its 2023 F1 threshold.
    model = CatBoostClassifier(
        iterations=250,
        depth=6,
        learning_rate=0.07,
        random_seed=SEED,
        loss_function="Logloss",
        verbose=False,
        allow_writing_files=False,
        thread_count=4,
    ).fit(x, y)
    xv, yv = xy(w["calibration"])
    p, r, cut = precision_recall_curve(yv, model.predict_proba(xv)[:, 1])
    f = 2 * p * r / np.maximum(p + r, 1e-12)
    threshold = float(cut[np.argmax(f[:-1])])
    metrics = evaluate(model, w["holdout"], threshold)
    run = record(
        model,
        x.head(),
        "historical",
        metrics,
        {
            "algorithm": "CatBoost",
            "features": ",".join(x.columns),
            **model.get_params(),
        },
    )
    version = register(client, run, "Production", metrics)
    write_json(
        STATE / "baseline.json",
        {"run_id": run, "version": version, "metrics": metrics, "threshold": threshold},
    )


def eligible(metrics):
    return MIN_AUC <= metrics["auc"] <= 1 and MIN_RECALL <= metrics["recall"] <= 1


def training_window():
    signal = read_json(STATE / "monitor.json")
    scenario = signal["scenario"]
    if (
        (STATE / "decision.json").exists()
        or not signal["retrain"]
        or signal["consumed"]
    ):
        raise RuntimeError("Retraining requires a fresh drift signal")
    frames, metadata = windows()
    if scenario not in ("current", "stable") or signal["data"] != metadata:
        raise RuntimeError("Different input data. Run monitor again.")
    observed = measure(frames["reference"], frames[scenario], PSI_THRESHOLD)
    logged = signal["windows"][scenario]
    if not observed["drift"] or any(
        logged[k] != observed[k] for k in ("threshold", "max_psi", "drift")
    ):
        raise RuntimeError("Missing or stale drift. Run monitor again.")
    return scenario


def train():
    scenario = training_window()
    from pycaret.classification import ClassificationExperiment

    client = connect()
    MODELS.mkdir(parents=True, exist_ok=True)
    w, _ = windows()
    x, y = xy(w[scenario])
    x_test, y_test = xy(w["holdout"])
    # PyCaret receives the validation set separately. Never finalize on validation rows.
    exp = ClassificationExperiment()
    exp.setup(
        data=pd.concat([x, y], axis=1),
        target="target",
        test_data=pd.concat([x_test, y_test], axis=1),
        index=False,
        session_id=SEED,
        fold_strategy="stratifiedkfold",
        fold=5,
        fold_shuffle=True,
        preprocess=False,
        n_jobs=1,
        html=False,
        verbose=False,
        system_log=False,
        log_experiment=True,
        experiment_name=NAME,
        log_plots=False,
    )
    parent = mlflow.active_run().info.run_id
    try:
        best_model = exp.compare_models(
            include=ALGORITHMS, sort="AUC", round=6, errors="raise", verbose=False
        )
        ranking = exp.pull().rename_axis("id").reset_index()
        if set(ranking.id) != set(ALGORITHMS):
            raise RuntimeError("Incomplete CV leaderboard")
        exp.save_model(best_model, str(MODELS / "best_model"), verbose=False)
        ranking.to_csv(STATE / "ranking.csv", index=False)
    except Exception:
        mlflow.end_run(status="FAILED")
        raise
    else:
        mlflow.end_run()

    runs = client.search_runs(
        [client.get_experiment_by_name(NAME).experiment_id],
        f"tags.`mlflow.parentRunId` = '{parent}'",
    )
    logged = [
        {
            "name": r.info.run_name,
            "run_id": r.info.run_id,
            "status": r.info.status,
            "params": r.data.params,
            "metrics": r.data.metrics,
        }
        for r in runs
    ]
    write_json(STATE / "experiments.json", logged)
    good = [
        r
        for r in logged
        if r["params"] and "AUC" in r["metrics"] and r["status"] == "FINISHED"
    ]
    if len(good) < len(ALGORITHMS):
        raise RuntimeError("Incomplete MLflow logs. Inspect experiments.json")
    metrics = evaluate(best_model, w["holdout"], CANDIDATE_THRESHOLD)
    run = record(
        best_model,
        x.head(),
        "candidate",
        metrics,
        {
            "winner": ranking.id.iloc[0],
            "selection": "AUC",
            "folds": 5,
            "seed": SEED,
            "pycaret_parent": parent,
            **best_model.get_params(),
        },
        [STATE / f for f in ("ranking.csv", "experiments.json", "monitor.json")],
    )
    result = {
        "run_id": run,
        "parent_run_id": parent,
        "metrics": metrics,
        "winner": ranking.id.iloc[0],
        "training_window": scenario,
        "threshold": CANDIDATE_THRESHOLD,
        "models_logged": len(good),
        "gate": {"min_auc": MIN_AUC, "min_recall": MIN_RECALL},
    }
    write_json(STATE / "candidate.json", result)
    print(ranking.to_string(index=False), metrics, sep="\n")


def stage():
    scenario = training_window()
    result = read_json(STATE / "candidate.json")
    if result["training_window"] != scenario or not eligible(result["metrics"]):
        raise RuntimeError("Candidate failed validation. Production unchanged.")
    client = connect()
    run = client.get_run(result["run_id"])
    if (
        run.data.tags["data_sha256"] != windows()[1]["sha256"]
        or run.data.tags["role"] != "candidate"
        or any(run.data.metrics[key] != val for key, val in result["metrics"].items())
    ):
        raise RuntimeError("Candidate does not match the MLflow run")
    result["gate"] = {"min_auc": MIN_AUC, "min_recall": MIN_RECALL}
    result["version"] = register(client, result["run_id"], "Staging", result["metrics"])
    result["stages"] = stages(client)
    write_json(STATE / "candidate.json", result)
