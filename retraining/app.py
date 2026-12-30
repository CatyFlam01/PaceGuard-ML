"""Локальный A/B-роутер. Один процесс Flask обслуживает фиксированную пару версий."""

import hashlib
import hmac
import json
import math
import os
from datetime import UTC, datetime
from pathlib import Path
from threading import Lock

import pandas as pd
from flask import Flask, abort, g, request
from werkzeug.exceptions import HTTPException

from pipeline.data import FEATURES, to_features


def choose_arm(user_id, share_b):
    """При увеличении доли B в неё добавляются новые пользователи, прежние остаются."""
    digest = hashlib.sha256(str(user_id).encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big")
    return "B" if bucket < share_b * (1 << 64) else "A"


def _valid_share(value):
    return type(value) in (float, int) and 0 <= value <= 1


def _valid_id(value):
    if type(value) is int:
        return True
    if not isinstance(value, str) or not value.strip() or len(value) > 128:
        return False
    return value.isprintable()


def _features(raw):
    if not isinstance(raw, dict) or set(raw) != set(FEATURES):
        abort(400, f"Expected exactly these features: {', '.join(FEATURES)}")
    if any(type(raw[k]) not in (int, float) for k in FEATURES):
        abort(400, "Invalid feature types")
    try:
        if not all(math.isfinite(raw[k]) for k in FEATURES):
            abort(400, "Non-finite measurement")
        # То же преобразование и те же ограничения, что при обучении.
        return to_features(pd.DataFrame([raw]))
    except (ValueError, OverflowError):
        abort(400, "Invalid age or pace at 15 km")


def create_app(models, log_path, experiment_id, share_b=0.5, admin_token=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 16 * 1024
    if set(models) not in ({"A"}, {"A", "B"}) or not _valid_share(share_b):
        raise ValueError("Expected A or A+B and share_b within [0, 1]")
    models = dict(models)
    if any(len(pair) != 3 or not _valid_share(pair[2]) for pair in models.values()):
        raise ValueError(
            "Every model requires a version, estimator and threshold in [0, 1]"
        )
    thresholds = {arm: float(pair[2]) for arm, pair in models.items()}
    versions = {arm: str(pair[0]) for arm, pair in models.items()}
    if "B" not in models:
        share_b = 0.0
    elif versions["A"] == versions["B"]:
        raise ValueError("A and B must be distinct model versions")

    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    error_path = log_path.with_suffix(".errors.jsonl")
    lock = Lock()

    def append(path, record):
        row = dict(record, timestamp=datetime.now(UTC).isoformat())
        line = json.dumps(row, allow_nan=False, separators=(",", ":"))
        with lock, path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    @app.errorhandler(HTTPException)
    def handle_error(error):
        # Тело отклонённого запроса и токен в журнал не попадают.
        try:
            append(
                error_path,
                {
                    "experiment_id": experiment_id,
                    "request_id": g.get("request_id"),
                    "path": request.path,
                    "status": error.code,
                    "error": error.description,
                },
            )
        except OSError:
            app.logger.exception("Could not write error log")
        return {"error": error.description}, error.code

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "experiment_id": experiment_id,
            "versions": versions,
            "share_b": share_b,
        }

    @app.post("/traffic")
    def traffic():
        nonlocal share_b
        if not admin_token:
            abort(403, "Traffic changes are disabled")
        supplied = request.headers.get("Authorization", "").encode()
        if not hmac.compare_digest(supplied, f"Bearer {admin_token}".encode()):
            abort(401, "Invalid bearer token")
        body = request.get_json()
        if (
            not isinstance(body, dict)
            or set(body) != {"share_b"}
            or not _valid_share(body["share_b"])
        ):
            abort(400, "Expected share_b within [0, 1]")
        if "B" not in models and body["share_b"] > 0:
            abort(409, "No Staging model")
        with lock:
            share_b = float(body["share_b"])
            return health()

    @app.post("/predict")
    def predict():
        body = request.get_json()
        if not isinstance(body, dict) or set(body) != {
            "request_id",
            "user_id",
            "features",
        }:
            abort(400, "Expected request_id, user_id and features")
        if not _valid_id(body["request_id"]) or not _valid_id(body["user_id"]):
            abort(400, "IDs must be non-empty printable strings or integers")
        g.request_id = body["request_id"]
        frame = _features(body["features"])
        # Сохраняем долю на момент маршрутизации, даже если она изменится во время инференса.
        with lock:
            fraction = share_b
        arm = choose_arm(body["user_id"], fraction)
        try:
            probability = float(models[arm][1].predict_proba(frame)[0][1])
        except Exception:
            app.logger.exception("Prediction failed for version %s", versions[arm])
            abort(500, "Prediction failed")
        if not 0 <= probability <= 1:
            abort(500, "Invalid output probability")
        result = {
            "request_id": g.request_id,
            "user_id": body["user_id"],
            "experiment_id": experiment_id,
            "arm": arm,
            "version": versions[arm],
            "threshold": thresholds[arm],
            "prediction": int(probability >= thresholds[arm]),
            "probability": probability,
            "share_b": fraction,
        }
        append(log_path, dict(result, features=body["features"]))
        return result

    return app


if __name__ == "__main__":
    from pipeline.config import LOGS, SHARE_B
    from pipeline.registry import load_models

    create_app(
        load_models(),
        LOGS / "requests.jsonl",
        os.getenv("EXPERIMENT_ID", "live"),
        SHARE_B,
        os.getenv("ADMIN_TOKEN"),
    ).run(host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "5001")))
