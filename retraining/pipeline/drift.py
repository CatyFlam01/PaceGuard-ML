"""Дрейф пяти признаков на отметке 15 км. Метка не участвует в расчёте."""

from numbers import Real

import numpy as np
import pandas as pd

from .data import FEATURES

EPSILON = 1e-6


def _validate(frame: pd.DataFrame, name: str) -> None:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{name}: нужна непустая таблица")
    for column in FEATURES:
        if column not in frame or not isinstance(frame[column], pd.Series):
            raise ValueError(f"{name}: ожидается ровно один столбец {column}")
        values = frame[column]
        if values.isna().any():
            raise ValueError(f"{name}: пропуски в {column}")
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            raise ValueError(f"{name}: нужны конечные числа в {column}")


def _numeric_bins(reference: pd.Series, current: pd.Series):
    """Границы определяет только эталон. Повторяющиеся децили объединяются."""
    ref = reference.to_numpy(dtype=float)
    low, high = ref.min(), ref.max()
    cuts = np.unique(np.quantile(ref, np.arange(1, 10) / 10, method="inverted_cdf"))
    cuts = cuts[cuts < high]
    if not cuts.size and low < high:
        cuts = np.array([low])

    # Отдельные хвосты фиксируют даже сдвиг константы в любую сторону.
    labels = [f"< {low}"]
    start = low
    for end in np.append(cuts, high):
        bracket = "[" if len(labels) == 1 else "("
        labels.append(f"{bracket}{start}, {end}]")
        start = end
    labels.append(f"> {high}")

    def counts(values):
        indices = np.searchsorted(cuts, values, side="left") + 1
        indices[values < low] = 0
        indices[values > high] = len(labels) - 1
        return np.bincount(indices, minlength=len(labels))

    return labels, counts(ref), counts(current.to_numpy(dtype=float))


def _shares(counts: np.ndarray) -> np.ndarray:
    """Нулевые доли заменяем на малый порог и восстанавливаем сумму 1."""
    shares = np.maximum(counts / counts.sum(), EPSILON)
    return shares / shares.sum()


def measure(
    reference: pd.DataFrame, current: pd.DataFrame, threshold: float = 0.2
) -> dict:
    """PSI = Σ(q − p) ln(q / p), где p и q — доли эталона и потока.

    Порог применяется к максимуму по признакам без округления. Таблицы содержат
    исходные количества и сглаженные доли, по которым воспроизводится каждый PSI.
    """
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, Real)
        or not np.isfinite(threshold)
        or threshold < 0
    ):
        raise ValueError("threshold должен быть конечным неотрицательным числом")
    _validate(reference, "reference")
    _validate(current, "current")
    psi, bins = {}, {}
    for name in FEATURES:
        labels, ref, cur = _numeric_bins(reference[name], current[name])
        p, q = _shares(ref), _shares(cur)
        contributions = (q - p) * np.log(q / p)
        psi[name] = float(contributions.sum())
        bins[name] = [
            {
                "bin": label,
                "reference_count": int(ref[i]),
                "current_count": int(cur[i]),
                "reference_share": float(p[i]),
                "current_share": float(q[i]),
                "contribution": float(contributions[i]),
            }
            for i, label in enumerate(labels)
        ]
    maximum = max(psi.values())
    return {
        "drift": maximum > float(threshold),
        "max_psi": maximum,
        "threshold": float(threshold),
        "psi": psi,
        "bins": bins,
    }
