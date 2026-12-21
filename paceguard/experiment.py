"""Train the baseline, run the held-out stress tests and publish aggregate evidence."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import precision_recall_curve

from paceguard.data import FEATURES, SEED, load_boston, load_nyc, simulate
from paceguard.download import ROOT
from paceguard.exporter import generate_metrics
from paceguard.metrics import evaluate
from paceguard.report import render

REPORTS = ROOT / "reports"
MODEL = ROOT / "models/paceguard.cbm"
DRIFT_THRESHOLD = 0.1


def fit(
    train: pd.DataFrame, validation: pd.DataFrame
) -> tuple[CatBoostClassifier, float]:
    model = CatBoostClassifier(
        iterations=250,
        depth=6,
        learning_rate=0.07,
        random_seed=SEED,
        loss_function="Logloss",
        verbose=False,
        allow_writing_files=False,
        thread_count=4,
    )
    model.fit(train[FEATURES], train["target"])
    scores = model.predict_proba(validation[FEATURES])[:, 1]
    precision, recall, thresholds = precision_recall_curve(validation["target"], scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return model, float(thresholds[np.argmax(f1[:-1])])


def drift(reference: pd.DataFrame, current: pd.DataFrame, out: Path) -> dict:
    os.environ["DO_NOT_TRACK"] = "1"
    os.environ["EVIDENTLY_DISABLE_TELEMETRY"] = "1"
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift

    # Keep the drift report aligned with all inputs, including the pace ratio.
    numeric = FEATURES.copy()
    definition = DataDefinition(
        numerical_columns=numeric, categorical_columns=["target"]
    )
    methods = dict.fromkeys(numeric, "wasserstein")
    methods["target"] = "jensenshannon"

    def as_dataset(frame):
        data = frame[list(methods)].copy().reset_index(drop=True)
        data["target"] = data["target"].map({0: "steady", 1: "slowdown"})
        return Dataset.from_pandas(data, data_definition=definition)

    report = Report(
        [
            ValueDrift(column=key, method=value, threshold=DRIFT_THRESHOLD)
            for key, value in methods.items()
        ],
        include_tests=True,
    )
    snapshot = report.run(
        reference_data=as_dataset(reference), current_data=as_dataset(current)
    )
    snapshot.save_html(str(out))
    results = {}
    for key, item in zip(methods, snapshot.dict()["metrics"], strict=True):
        score = float(item["value"])
        results[key] = {
            "score": score,
            "method": methods[key],
            "threshold": DRIFT_THRESHOLD,
            "detected": score >= DRIFT_THRESHOLD,
        }
    return results


def main() -> None:
    boston = load_boston()
    train = boston[boston.Year <= 2022]
    validation = boston[boston.Year == 2023]
    model, threshold = fit(train, validation)
    nyc = load_nyc()
    # Reserve odd IDs for the future A/B replay. IDs never enter the feature matrix.
    reference = nyc.loc[nyc.index % 2 == 0]
    current = simulate(reference, shift_age=True, shift_labels=True)

    def predict(frame):
        prob = model.predict_proba(frame[FEATURES])[:, 1]
        return frame.assign(
            probability=prob, prediction=(prob >= threshold).astype(int)
        )

    original = predict(reference)
    older = predict(simulate(reference, shift_age=True, shift_labels=False))
    changed = older.prediction - original.prediction

    summary = {
        "train_rows": len(train),
        "validation_rows": len(validation),
        "features": FEATURES,
        "seed": SEED,
        "decision_threshold": threshold,
        "boston_2024": evaluate(predict(boston[boston.Year == 2024])),
        "nyc_valid_rows": len(nyc),
        "reserved": len(nyc) - len(reference),
        "reference": evaluate(original),
        "age_only": evaluate(older),
        "age_decision_changes": {
            "added": int((changed == 1).sum()),
            "removed": int((changed == -1).sum()),
        },
        "labels_only": evaluate(
            predict(simulate(reference, shift_age=False, shift_labels=True))
        ),
        "current": evaluate(predict(current)),
    }
    for key in ("boston_2024", "reference", "age_only", "labels_only", "current"):
        print(key, summary[key]["rows"], "F1", round(summary[key]["f1"], 5), flush=True)

    REPORTS.mkdir(exist_ok=True)
    MODEL.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT) as folder:
        stage = Path(folder)
        summary["drift"] = drift(reference, current, stage / "evidently.html")
        summary["external_drift"] = drift(
            boston[boston.Year == 2024], reference, stage / "cities.html"
        )
        (stage / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
        )
        (stage / "metrics.prom").write_bytes(generate_metrics(summary))
        (stage / "index.html").write_text(render(summary), encoding="utf-8")
        model.save_model(str(stage / MODEL.name))
        (stage / MODEL.name).replace(MODEL)
        for name in (
            "cities.html",
            "evidently.html",
            "index.html",
            "metrics.prom",
            "summary.json",
        ):
            (stage / name).replace(REPORTS / name)
    print("Reports: reports/index.html")


if __name__ == "__main__":
    main()
