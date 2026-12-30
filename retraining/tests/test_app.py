import json
from datetime import datetime

import pytest

from app import choose_arm, create_app

AUTH = {"Authorization": "Bearer test-secret"}


class Estimator:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, frame):
        assert len(frame) == 1
        assert set(frame) == {"age", "pace_5", "pace_10", "pace_15", "pace_change"}
        return [[1 - self.p, self.p]]


@pytest.fixture
def payload():
    return {
        "request_id": "r1",
        "user_id": "a",
        "features": {
            "age": 34,
            "pace_5": 300.0,
            "pace_10": 310.0,
            "pace_15": 315.0,
            "pace_change": 0.05,
        },
    }


@pytest.fixture
def client(tmp_path):
    models = {"A": ("1", Estimator(0.38), 0.38), "B": ("2", Estimator(0.6), 0.7)}
    return create_app(
        models, tmp_path / "log.jsonl", "demo", admin_token="test-secret"
    ).test_client()


def test_sticky_assignment_and_prediction_log(client, payload, tmp_path):
    assert client.get("/health").json["versions"] == {"A": "1", "B": "2"}
    for i, (user, arm, version, p) in enumerate(
        [("a", "A", "1", 0.38), ("b", "B", "2", 0.6), ("a", "A", "1", 0.38)]
    ):
        response = client.post(
            "/predict", json=dict(payload, request_id=i, user_id=user)
        )
        assert response.status_code == 200
        assert response.json == {
            "request_id": i,
            "user_id": user,
            "experiment_id": "demo",
            "arm": arm,
            "version": version,
            "probability": p,
            "threshold": 0.38 if arm == "A" else 0.7,
            "prediction": int(arm == "A"),
            "share_b": 0.5,
        }
        lines = (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == i + 1
        record = json.loads(lines[i])
        assert datetime.fromisoformat(record.pop("timestamp")).tzinfo is not None
        assert record == dict(response.json, features=payload["features"])


def test_split_ratio_and_monotonicity():
    def group(share):
        return {uid for uid in range(10000) if choose_arm(uid, share) == "B"}

    assert 2800 < len(group(0.3)) < 3200
    assert group(0.3) < group(0.5)


def test_traffic_control(client, payload, tmp_path):
    assert client.post("/traffic", json={"share_b": 1}).status_code == 401
    for value in (None, "0.5", True, -0.1, 1.1, float("nan")):
        assert (
            client.post("/traffic", json={"share_b": value}, headers=AUTH).status_code
            == 400
        )
    assert client.get("/health").json["share_b"] == 0.5
    for value, arm in [(1, "B"), (0.3, "A"), (0, "A")]:
        response = client.post("/traffic", json={"share_b": value}, headers=AUTH)
        assert response.json["share_b"] == value
        pred = client.post("/predict", json=payload).json
        assert (pred["arm"], pred["share_b"]) == (arm, value)
    assert "test-secret" not in (tmp_path / "log.errors.jsonl").read_text(
        encoding="utf-8"
    )


def test_no_staging_no_token(payload, tmp_path):
    args = ({"A": ("2", Estimator(0.8), 0.4)}, tmp_path / "log.jsonl", "after")
    client = create_app(*args).test_client()
    assert client.get("/health").json["share_b"] == 0
    assert client.post("/predict", json=dict(payload, user_id="b")).json["arm"] == "A"
    assert client.post("/traffic", json={"share_b": 1}, headers=AUTH).status_code == 403
    client = create_app(*args, admin_token="test-secret").test_client()
    assert client.post("/traffic", json={"share_b": 1}, headers=AUTH).status_code == 409


@pytest.mark.parametrize(
    "change",
    [
        {"target": 1},
        {"finish": 13540},
        {"age": False},
        {"age": 17},
        {"pace_5": float("inf")},
        {"pace_5": 0},
        {"pace_10": []},
        {"pace_15": "unknown"},
        {"pace_15": -15},
        {"pace_change": 0.2},
    ],
)
def test_invalid_features_logged_separately(client, payload, tmp_path, change):
    payload["features"].update(change)
    assert client.post("/predict", json=payload).status_code == 400
    assert not (tmp_path / "log.jsonl").exists()
    error = json.loads((tmp_path / "log.errors.jsonl").read_text(encoding="utf-8"))
    assert (error["request_id"], error["status"]) == ("r1", 400)
    assert "features" not in error


def test_invalid_request(client, payload):
    assert (
        client.post("/predict", data="bad", content_type="application/json").status_code
        == 400
    )
    for bad in [
        {},
        dict(payload, y_true=0),
        dict(payload, user_id=True),
        dict(payload, request_id=" "),
    ]:
        assert client.post("/predict", json=bad).status_code == 400


def test_invalid_probability_is_not_recorded_as_success(tmp_path, payload):
    models = {"A": ("1", Estimator(float("nan")), 0.4)}
    client = create_app(models, tmp_path / "log.jsonl", "demo").test_client()
    assert client.post("/predict", json=payload).status_code == 500
    assert not (tmp_path / "log.jsonl").exists()


@pytest.mark.parametrize("threshold", [None, float("nan"), -0.01, 1.1])
def test_bad_production_threshold(tmp_path, threshold):
    with pytest.raises(ValueError):
        create_app(
            {"A": ("1", Estimator(0.9), threshold)}, tmp_path / "log.jsonl", "demo"
        )
