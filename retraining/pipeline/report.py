"""Derive the decision from the request log and save an auditable evidence bundle."""

import gzip
import hashlib
import json
import math
import shutil
from pathlib import Path

import pandas as pd

from .analysis import analyze, render_markdown
from .config import LOGS, ROOT, STATE, read_json, write_json
from .data import FEATURES, to_features, windows
from .replay import join_labels

# Only these fields may leave the local replay. Never infer the public schema
# from a Flask request or extend it implicitly when adding an analysis field.
PUBLIC_COLUMNS = [
    "experiment_id",
    "request_id",
    "user_id",
    "arm",
    "version",
    "y_true",
    "prediction",
    "probability",
    "share_b",
    "threshold",
    "timestamp",
]
LOG_COLUMNS = [*PUBLIC_COLUMNS, "features"]


def _check_routes(df):
    from app import choose_arm

    if set(df.request_id) != {f"r{i + 1}" for i in range(len(df))}:
        raise ValueError("Invalid request IDs")
    for r in df.itertuples():
        if (
            r.user_id != "u" + r.request_id[1:]
            or choose_arm(r.user_id, r.share_b) != r.arm
        ):
            raise ValueError("Invalid allocation")
    if "features" in df:
        if any(
            not isinstance(row, dict) or set(row) != set(FEATURES)
            for row in df.features
        ):
            raise ValueError("Invalid features in log")
        to_features(pd.DataFrame(df.features.tolist()))


def _check_models(result):
    candidate = result["candidate"]
    if candidate["stages"] != result["before"] or any(
        not candidate["gate"]["min_" + key] <= candidate["metrics"][key] <= 1
        for key in ("auc", "recall")
    ):
        raise ValueError("Inconsistent staging or offline quality checks")
    for key, model, stage in [
        ("A", "baseline", "Production"),
        ("B", "candidate", "Staging"),
    ]:
        version = result["arms"][key]["version"]
        if (
            result[model]["version"] != version
            or result["before"][version] != stage
            or result["arms"][key]["threshold"] != result[model]["threshold"]
        ):
            raise ValueError("Unexpected model version, stage or threshold")


def _archive(df, journal, *, public=False):
    # JSON's round-trip floats preserve comparisons at the decision boundary.
    columns = PUBLIC_COLUMNS if public else LOG_COLUMNS
    with gzip.GzipFile(journal, "wb", mtime=0) as out:
        for record in df[columns].to_dict("records"):
            line = json.dumps(record, allow_nan=False, separators=(",", ":"))
            out.write(line.encode("utf-8") + b"\n")
    return hashlib.sha256(journal.read_bytes()).hexdigest()


def decide():
    if (STATE / "decision.json").exists():
        raise RuntimeError("Experiment already completed")
    import mlflow

    from .registry import apply_decision, connect

    replay = read_json(STATE / "replay.json")
    monitor = read_json(STATE / "monitor.json")
    candidate = read_json(STATE / "candidate.json")
    path = LOGS / (replay["experiment_id"] + ".jsonl")
    source, metadata = windows()
    if monitor["data"]["sha256"] != metadata["sha256"]:
        raise ValueError("Race data changed after drift detection")
    with path.open(encoding="utf-8") as lines:
        df = join_labels(lines, source["replay"])
    result = analyze(df)
    versions = {k: v["version"] for k, v in result["arms"].items()}
    if (
        replay["versions"] != versions
        or replay["experiment_id"] != result["experiment_id"]
        or result["n"] != replay["n"]
        or candidate["version"] != versions["B"]
    ):
        raise ValueError("Inconsistent experiment or model versions")
    result["period_utc"] = [df.timestamp.min(), df.timestamp.max()]
    result["data"] = monitor["data"]
    result["before"] = candidate["stages"]
    result["candidate"] = candidate
    result["baseline"] = read_json(STATE / "baseline.json")
    _check_routes(df)
    _check_models(result)
    journal = STATE / "requests.jsonl.gz"
    result["journal_sha256"] = _archive(df, journal)
    client = connect()
    with mlflow.start_run(run_name="ab-" + result["experiment_id"]) as run:
        result["ab_run"] = run.info.run_id
        mlflow.log_params(
            {"A": versions["A"], "B": versions["B"], "share_b": result["share_b"]}
        )
        for arm, metrics in result["arms"].items():
            mlflow.log_metrics(
                {
                    arm + "_" + k: v
                    for k, v in metrics.items()
                    if isinstance(v, (int, float))
                }
            )
        mlflow.log_metrics(
            {
                "value_delta": result["primary"]["delta"],
                "p_value": result["primary"]["p_value"],
                "srm_p": result["srm"]["p_value"],
            }
        )
        mlflow.log_artifact(str(journal))
        result["after"] = apply_decision(client, result)
        write_json(STATE / "decision.json", result)
        save_report(STATE)
        for file in ("decision.json", "report.md"):
            mlflow.log_artifact(str(STATE / file))
    print(result["decision"], result["after"], result["primary"])


def save_report(directory):
    result = read_json(directory / "decision.json")
    monitor = read_json(directory / "monitor.json")
    windows_ = monitor["windows"]
    stable, current = windows_["stable"], windows_[monitor["scenario"]]
    baseline, candidate = result["baseline"], result["candidate"]
    start, end = result["period_utc"]
    table = []
    for key in ("A", "B"):
        v = result["arms"][key]["version"]
        metrics = (baseline if key == "A" else candidate)["metrics"]
        table.append(
            f"| {key} | v{v} | {metrics['auc']:.4f} | {metrics['accuracy']:.4f} | "
            f"{metrics['recall']:.4f} | {result['before'][v]} | {result['after'][v]} |"
        )
    text = (
        render_markdown(result)
        + f"""
## Как получены прогнозы

Локальный прогон Flask через WSGI с {start} по {end} (UTC).
Для каждого финишёра рассчитан прогноз на отметке 15 км. Модель использует возраст,
темп на трёх пятикилометровых отрезках и относительное изменение темпа от первого
отрезка к третьему. Положительный класс означает, что прохождение второй половины
марафона заняло более чем на 15% больше времени, чем первой. Метки присоединены
после расчёта прогнозов по историческим результатам Нью-Йоркского марафона.
Участникам предупреждения не отправлялись.

В контрольной выборке Бостона 2024 года (n = {stable["n"]}) максимальный PSI равен {stable["max_psi"]:.4f}.
В окне обучения `{monitor["scenario"]}` он достиг {current["max_psi"]:.4f} при пороге {current["threshold"]:g}.
PyCaret сравнил {candidate["models_logged"]} моделей по средней ROC-AUC на пяти фолдах.
Победил алгоритм `{candidate["winner"]}`. На отдельной выборке из {windows_["holdout"]["n"]}
записей он прошёл пороги ROC-AUC ≥ {candidate["gate"]["min_auc"]:.2f} и
recall ≥ {candidate["gate"]["min_recall"]:.2f}.

| Модель | Версия | ROC-AUC на проверке | Accuracy | Recall | До A/B | После A/B |
|:---|:---|---:|---:|---:|:---|:---|
"""
        + "\n".join(table)
        + f"""

Модель A (CatBoost) обучена на результатах Бостонского марафона 2021–2022 годов
(n = {windows_["reference"]["n"]}). Порог A выбран на данных Бостона 2023 года
(n = {windows_["calibration"]["n"]}). Для B заранее установлен порог 1/3, при котором
ожидаемая полезность предупреждения и его отсутствия совпадает для калиброванных вероятностей.
Для модели B использованы {current["n"]} записей Нью-Йоркского марафона.
Обе модели проверялись на одних и тех же финишёрах из отложенной выборки.
В A/B-эксперименте использованы другие участники, каждый попал только в одну группу.
Сравнение учитывает одновременно смену алгоритма, данных обучения и порога предупреждения.
Эффект каждого изменения по отдельности этот эксперимент оценить не позволяет.
"""
    )
    (directory / "report.md").write_text(text, encoding="utf-8")


def export():
    """Keep the original journal in STATE and MLflow. Publish only scoring data."""
    dest = ROOT / "reports"
    dest.mkdir(exist_ok=True)
    if dest.samefile(STATE):
        raise ValueError("Use separate directories for local and public data")
    result, df = _verify_archive(STATE)
    if "features" not in df:
        raise ValueError("Export requires the complete local replay")
    result["journal_sha256"] = _archive(df, dest / "requests.jsonl.gz", public=True)
    write_json(dest / "decision.json", result)
    for name in ("monitor.json", "experiments.json", "ranking.csv", "report.md"):
        shutil.copyfile(STATE / name, dest / name)
    if (STATE / "http.json").is_file():
        shutil.copyfile(STATE / "http.json", dest / "http.json")


def _equal(x, y):
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(_equal(x[k], y[k]) for k in x)
    if isinstance(x, list):
        return len(x) == len(y) and all(_equal(a, b) for a, b in zip(x, y))
    if isinstance(x, float):
        return math.isclose(x, y, rel_tol=1e-8, abs_tol=1e-12)
    return x == y


def _verify_archive(directory):
    """Recalculate the decision from either the private or the public journal."""
    result = read_json(directory / "decision.json")
    path = directory / "requests.jsonl.gz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != result["journal_sha256"]:
        raise ValueError("Unexpected request journal checksum")
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        df = pd.DataFrame(json.loads(line) for line in lines)
    if set(df) not in (set(LOG_COLUMNS), set(PUBLIC_COLUMNS)):
        raise ValueError("Unexpected log columns")
    _check_routes(df)
    _check_models(result)
    observed = analyze(df)
    for key in observed:
        if not _equal(observed[key], result[key]):
            raise ValueError(f"Mismatch in {key}")
    if result["period_utc"] != [df.timestamp.min(), df.timestamp.max()]:
        raise ValueError("Mismatch in recorded time interval")
    a, b = [result["arms"][k]["version"] for k in ("A", "B")]
    expected = (
        ("Archived", "Production") if observed["promote"] else ("Production", "Staging")
    )
    if (result["after"][a], result["after"][b]) != expected:
        raise ValueError("Inconsistent registry decision")
    if (ROOT / "data" / "windows.json").is_file():
        source, metadata = windows()
        if metadata["sha256"] != result["data"]["sha256"]:
            raise ValueError("Incompatible race data")
        replay = source["replay"]
        if len(replay) != len(df):
            raise ValueError("Incomplete replay")
        if "features" in df:
            requests = (
                json.dumps(row) for row in df.drop(columns="y_true").to_dict("records")
            )
            truth = join_labels(requests, replay).set_index("request_id").y_true
        else:
            # IDs encode the shuffled row position, never the runner's bib.
            truth = pd.Series(
                replay.target.to_numpy(),
                index=[f"r{i + 1}" for i in range(len(replay))],
            )
        if not df.y_true.eq(df.request_id.map(truth)).all():
            raise ValueError("Logged labels disagree with race outcomes")
        print("Checked against the original replay labels.")
    return result, df


def verify(directory: Path = ROOT / "reports"):
    """Audit reports without requiring the training environment or MLflow."""
    result, _ = _verify_archive(directory)
    print("Verified", result["n"], "requests.", result["decision"])
