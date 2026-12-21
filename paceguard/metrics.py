"""Качество прогноза замедления и сравнение частоты ошибок по полу."""

from math import sqrt
from statistics import NormalDist

import pandas as pd
from sklearn.metrics import roc_auc_score


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _wilson95(hits: int, total: int) -> list[float] | None:
    """95%-й интервал Уилсона для доли распознанных замедлений."""
    if not total:
        return None
    z = NormalDist().inv_cdf(0.975)
    center = (hits + z**2 / 2) / (total + z**2)
    radius = z * sqrt(hits * (1 - hits / total) + z**2 / 4) / (total + z**2)
    return [max(0.0, center - radius), min(1.0, center + radius)]


def _confusion(frame: pd.DataFrame) -> dict[str, int]:
    actual = frame["target"] == 1
    flagged = frame["prediction"] == 1
    return {
        "tn": int((~actual & ~flagged).sum()),
        "fp": int((~actual & flagged).sum()),
        "fn": int((actual & ~flagged).sum()),
        "tp": int((actual & flagged).sum()),
    }


def _f1(counts: dict[str, int]) -> float | None:
    doubled_hits = 2 * counts["tp"]
    return _ratio(doubled_hits, doubled_hits + counts["fp"] + counts["fn"])


def _group_metrics(group: pd.DataFrame) -> dict:
    counts = _confusion(group)
    positives = counts["tp"] + counts["fn"]
    return {
        "rows": len(group),
        "positives": positives,
        "selection_rate": _ratio(counts["tp"] + counts["fp"], len(group)),
        "tpr": _ratio(counts["tp"], positives),
        "fpr": _ratio(counts["fp"], len(group) - positives),
        "f1": _f1(counts),
        "tpr_ci95": _wilson95(counts["tp"], positives),
    }


def _gap(by_sex: dict, metric: str) -> float | None:
    female = by_sex.get("F", {}).get(metric)
    male = by_sex.get("M", {}).get(metric)
    if female is None or male is None:
        return None
    return abs(female - male)


def evaluate(frame: pd.DataFrame) -> dict:
    """Одна строка на участника. Единица означает замедление на второй половине.

    Все группы входят в общие метрики. Разрывы измеряем между F и M в долях
    единицы. Если показатель нельзя вычислить, в JSON ему соответствует null.
    """
    for column in ("target", "prediction"):
        if not frame[column].isin([0, 1]).all():
            raise ValueError(f"{column} must contain only 0 and 1")
    probability = frame["probability"]
    if probability.isna().any() or not probability.between(0, 1).all():
        raise ValueError("probability must be in [0, 1]")

    counts = _confusion(frame)
    positives = counts["tp"] + counts["fn"]
    auc = None
    if 0 < positives < len(frame):
        auc = float(roc_auc_score(frame["target"], probability))

    sex = (
        frame["sex"]
        .astype("string")
        .str.strip()
        .replace("", "Unknown")
        .fillna("Unknown")
    )
    by_sex = {str(key): _group_metrics(group) for key, group in frame.groupby(sex)}
    tpr_gap = _gap(by_sex, "tpr")
    fpr_gap = _gap(by_sex, "fpr")
    odds_gap = None
    if tpr_gap is not None and fpr_gap is not None:
        odds_gap = max(tpr_gap, fpr_gap)

    return {
        "rows": len(frame),
        "positive_rate": _ratio(positives, len(frame)),
        "accuracy": _ratio(counts["tp"] + counts["tn"], len(frame)),
        "precision": _ratio(counts["tp"], counts["tp"] + counts["fp"]),
        "recall": _ratio(counts["tp"], positives),
        "f1": _f1(counts),
        "roc_auc": auc,
        "confusion": counts,
        "by_sex": by_sex,
        "dp_gap": _gap(by_sex, "selection_rate"),
        "tpr_gap": tpr_gap,
        "fpr_gap": fpr_gap,
        "equalized_odds_gap": odds_gap,
    }
