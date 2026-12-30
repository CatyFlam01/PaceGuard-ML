"""Проверка HTTP после регистрации в Staging, до принятия решения."""

import json
import logging
import secrets
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from urllib.request import ProxyHandler, Request, build_opener

from werkzeug.serving import make_server

from app import create_app
from pipeline.config import STATE, write_json
from pipeline.data import FEATURES, to_features, windows
from pipeline.replay import load_pair


def probe(url, token, models):
    opener = build_opener(ProxyHandler({}))

    def call(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(
            url + path, data=data, headers={"Content-Type": "application/json"}
        )
        if path == "/traffic":
            req.add_unredirected_header("Authorization", f"Bearer {token}")
        with opener.open(req, timeout=15) as response:
            if response.status != 200:
                raise RuntimeError(f"Unexpected status {response.status} for {path}")
            return json.load(response)

    versions = {arm: str(pair[0]) for arm, pair in models.items()}
    expected = {
        "status": "ok",
        "experiment_id": "smoke",
        "versions": versions,
        "share_b": 0.3,
    }
    if call("/health") != expected:
        raise RuntimeError("Unexpected initial health response")

    # У тестового ID "1" доля по хешу около 0.42. Используем валидационную
    # запись, чтобы не обращаться к отложенной A/B-выборке до теста.
    row = windows()[0]["holdout"].iloc[[0]][FEATURES]
    features = row.to_dict("records")[0]
    records = []
    for arm, share in [("A", 0.3), ("B", 0.5)]:
        if arm == "B":
            expected["share_b"] = share
            if (
                call("/traffic", {"share_b": share}) != expected
                or call("/health") != expected
            ):
                raise RuntimeError("Traffic update did not persist")
        payload = {"request_id": f"probe-{arm}", "user_id": "1", "features": features}
        result = call("/predict", payload)
        p = float(models[arm][1].predict_proba(to_features(row))[0][1])
        if result != {
            "request_id": payload["request_id"],
            "user_id": "1",
            "experiment_id": "smoke",
            "arm": arm,
            "version": versions[arm],
            "probability": p,
            "threshold": float(models[arm][2]),
            "prediction": int(p >= models[arm][2]),
            "share_b": share,
        }:
            raise RuntimeError(f"Incorrect routing or prediction for arm {arm}")
        records.append(dict(result, features=features))
    return records


def main():
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    # Эти запросы не должны попасть в журнал основного эксперимента.
    with TemporaryDirectory() as temp:
        models = load_pair()
        token = secrets.token_urlsafe(32)
        log = Path(temp) / "probe.jsonl"
        app = create_app(models, log, "smoke", share_b=0.3, admin_token=token)
        with make_server("127.0.0.1", 0, app) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                records = probe(f"http://127.0.0.1:{server.server_port}", token, models)
            finally:
                server.shutdown()
                thread.join()

        lines = [
            json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()
        ]
        for line in lines:
            if datetime.fromisoformat(line.pop("timestamp")).tzinfo is None:
                raise RuntimeError("Missing log timezone")
        if lines != records:
            raise RuntimeError("Prediction log differs from HTTP responses")
        fields = ["share_b", "arm", "version", "prediction", "probability", "threshold"]
        routes = [{key: row[key] for key in fields} for row in records]
        result = {
            "status": "ok",
            "user_id": "1",
            "routes": routes,
            "logged": len(lines),
        }
        write_json(STATE / "http.json", result)
        return result


if __name__ == "__main__":
    print(json.dumps(main(), separators=(",", ":")))
