"""Run real Flask views through their WSGI interface and reveal labels afterwards."""

import json
from uuid import uuid4

import pandas as pd

from .config import LOGS, SHARE_B, STATE, read_json, write_json
from .data import FEATURES, windows, xy


def load_pair():
    """Only serve the pair and thresholds fixed before the A/B trial."""
    if (STATE / "decision.json").exists():
        raise RuntimeError("Experiment already completed")
    from .registry import load_models

    models = load_models()
    for arm, name in (("A", "baseline"), ("B", "candidate")):
        expected = read_json(STATE / f"{name}.json")
        if (
            arm not in models
            or str(models[arm][0]) != str(expected["version"])
            or models[arm][2] != expected["threshold"]
        ):
            raise RuntimeError(f"Missing or changed {name} version or threshold")
    return models


def replay():
    from app import create_app

    if not 0 < SHARE_B < 1:
        raise ValueError("Both arms need traffic")
    models = load_pair()
    experiment = "paceguard-" + uuid4().hex[:12]
    path = LOGS / (experiment + ".jsonl")
    app = create_app(models, path, experiment, SHARE_B)
    rows = windows()[0]["replay"]
    with app.test_client() as client:
        for i, features in enumerate(rows[FEATURES].to_dict("records"), start=1):
            # Use the shuffled position only. No real runner IDs or labels go to Flask.
            response = client.post(
                "/predict",
                json={"request_id": f"r{i}", "user_id": f"u{i}", "features": features},
            )
            if response.status_code != 200:
                raise RuntimeError(
                    f"Request {i} failed: {response.get_data(as_text=True)}"
                )
            if i % 1000 == 0:
                print(f"Flask: {i}/{len(rows)}", flush=True)
    write_json(
        STATE / "replay.json",
        {
            "experiment_id": experiment,
            "n": len(rows),
            "versions": {k: str(v[0]) for k, v in models.items()},
        },
    )


def join_labels(lines, rows):
    """Match requests by ID, checking coverage and input integrity before scoring."""
    requests = pd.DataFrame(json.loads(line) for line in lines)
    if rows.empty or not {"request_id", "user_id", "features"}.issubset(
        requests.columns
    ):
        raise ValueError("Incomplete request log")
    _, truth = xy(rows)
    outcomes = pd.DataFrame(
        {
            "request_id": [f"r{i + 1}" for i in range(len(rows))],
            "expected_id": [f"u{i + 1}" for i in range(len(rows))],
            "y_true": truth.to_numpy(),
            "expected": rows[FEATURES].to_dict("records"),
        }
    )
    full = requests.merge(outcomes, on="request_id", how="outer", validate="one_to_one")
    if (
        len(full) != len(rows)
        or not full.features.eq(full.expected).all()
        or not full.user_id.eq(full.expected_id).all()
    ):
        raise ValueError(
            "Missing requests or mismatch between logged features and labels"
        )
    return full.drop(columns=["expected", "expected_id"])
