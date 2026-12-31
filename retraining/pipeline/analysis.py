"""Анализ одного заранее ограниченного A/B-эксперимента по журналу с разметкой."""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix, roc_auc_score

ALPHA = 0.05
SRM_ALPHA = 0.01
MIN_PER_ARM = 500
# Строка — истинный класс, столбец — решение предупредить о замедлении.
VALUE = np.array([[0, -1], [-1, 1]], dtype=int)
KEYS = ["experiment_id", "request_id", "user_id", "arm", "version"]
NUMERIC = ["y_true", "prediction", "probability", "share_b", "threshold"]


def _validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(KEYS + NUMERIC) - set(df.columns)
    if missing:
        raise ValueError(f"В журнале отсутствуют поля {sorted(missing)}")
    if df.empty or not df.columns.is_unique:
        raise ValueError("Нужен непустой журнал с уникальными именами столбцов")
    data = df[KEYS + NUMERIC].copy()
    if data.isna().any().any():
        raise ValueError("Дождитесь полной разметки и проверьте пропуски в журнале")
    for key in KEYS:
        data[key] = data[key].astype(str).str.strip()
        if data[key].eq("").any():
            raise ValueError(f"Пустое значение {key}")
    for key in ["request_id", "user_id"]:
        if data[key].duplicated().any():
            raise ValueError(f"Повтор {key} нарушает независимость наблюдений")
    if data.experiment_id.nunique() != 1 or set(data.arm) != {"A", "B"}:
        raise ValueError("Нужен один experiment_id с группами A и B")
    if data.version.nunique() != 2 or data.groupby("arm").version.nunique().max() != 1:
        raise ValueError("Для каждой группы требуется своя фиксированная версия")
    for key in NUMERIC:
        data[key] = pd.to_numeric(data[key], errors="coerce")
        if not data[key].between(0, 1).all():
            raise ValueError(f"Допустимый диапазон {key} от 0 до 1")
    if not data[["y_true", "prediction"]].isin([0, 1]).all().all():
        raise ValueError("y_true и prediction должны быть бинарными")
    if data.groupby("arm").threshold.nunique().max() != 1:
        raise ValueError("Для каждой версии необходим фиксированный порог")
    if not data.prediction.eq(data.probability.ge(data.threshold)).all():
        raise ValueError(
            "prediction расходится с правилом Flask probability >= threshold"
        )
    if data.groupby("arm").y_true.nunique().min() != 2:
        raise ValueError("Для ROC-AUC нужны оба класса в каждой группе")
    if data.share_b.nunique() != 1 or not 0 < data.share_b.iloc[0] < 1:
        raise ValueError("Нужна одна доля share_b строго между 0 и 1 на эксперимент")
    return data


def _metrics(group: pd.DataFrame) -> tuple[dict, np.ndarray]:
    truth = group.y_true.to_numpy(dtype=int)
    labels = group.prediction.to_numpy(dtype=int)
    values = VALUE[truth, labels]
    matrix = confusion_matrix(truth, labels, labels=[0, 1])
    (tn, fp), (fn, tp) = matrix.tolist()
    n = len(group)
    return {
        "version": group.version.iloc[0],
        "threshold": float(group.threshold.iloc[0]),
        "n": n,
        "accuracy": (tp + tn) / n,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "roc_auc": float(roc_auc_score(truth, group.probability)),
        "confusion_matrix": matrix.tolist(),
        "value_per_request": float(values.mean()),
        "value_total": int(values.sum()),
        "conversion_rate": tp / n,
        "engagement_rate": (tp + fp) / n,
        "prevalence": (tp + fn) / n,
    }, values


def _accuracy_test(a: dict, b: dict) -> dict:
    rows = []
    for arm in (a, b):
        (tn, fp), (fn, tp) = arm["confusion_matrix"]
        rows.append([tn + tp, fp + fn])
    delta = b["accuracy"] - a["accuracy"]
    # При редких ошибках или пустом столбце нет оснований для аппроксимации χ².
    expected = stats.contingency.expected_freq(rows)
    if expected.min() < 5:
        p = stats.fisher_exact(rows, alternative="two-sided").pvalue
        # Отношение шансов бывает бесконечным. Возвращаем только точное p.
        return {
            "delta": delta,
            "method": "Fisher",
            "statistic": None,
            "p_value": float(p),
        }
    chi, p, _, _ = stats.chi2_contingency(rows, correction=False)
    return {
        "delta": delta,
        "method": "χ² Пирсона",
        "statistic": float(chi),
        "p_value": float(p),
    }


def _allocation_test(n_a: int, n_b: int, share_b: float) -> dict:
    n = n_a + n_b
    expected = [n * (1 - share_b), n * share_b]
    if min(expected) < 5:
        p = stats.binomtest(n_b, n, share_b).pvalue
        return {"method": "биномиальный тест", "statistic": None, "p_value": float(p)}
    chi, p = stats.chisquare([n_a, n_b], expected)
    return {"method": "χ² Пирсона", "statistic": float(chi), "p_value": float(p)}


def analyze(df: pd.DataFrame) -> dict:
    """Сравнить B с A один раз после получения всех меток. Не смешивать доли трафика."""
    data = _validate(df)
    share_b = float(data.share_b.iloc[0])
    a, values_a = _metrics(data[data.arm == "A"])
    b, values_b = _metrics(data[data.arm == "B"])
    # Порядок аргументов задаёт знак эффекта и границы интервала B − A.
    if np.ptp(values_a) == np.ptp(values_b) == 0:
        raise ValueError(
            "Нельзя оценить неопределённость при нулевой дисперсии обеих групп"
        )
    test = stats.ttest_ind(values_b, values_a, equal_var=False, alternative="two-sided")
    ci = test.confidence_interval(confidence_level=1 - ALPHA)
    delta = b["value_per_request"] - a["value_per_request"]
    primary = {
        "delta": delta,
        "delta_per_1000": 1000 * delta,
        "ci95": [float(ci.low), float(ci.high)],
        "t": float(test.statistic),
        "df": float(test.df),
        "p_value": float(test.pvalue),
    }
    srm = _allocation_test(a["n"], b["n"], share_b)
    checks = {
        "sample_size": min(a["n"], b["n"]) >= MIN_PER_ARM,
        "allocation": srm["p_value"] >= SRM_ALPHA,
        "value": delta > 0 and primary["p_value"] < ALPHA,
        "accuracy": b["accuracy"] >= a["accuracy"],
        "recall": b["recall"] >= a["recall"],
    }
    promote = all(checks.values())
    return {
        "experiment_id": data.experiment_id.iloc[0],
        "n": len(data),
        "share_b": share_b,
        "arms": {"A": a, "B": b},
        "primary": primary,
        "accuracy_test": _accuracy_test(a, b),
        "srm": srm,
        "checks": checks,
        "promote": promote,
        "decision": "promote" if promote else "keep",
        "policy": {
            "alpha": ALPHA,
            "srm_alpha": SRM_ALPHA,
            "min_per_arm": MIN_PER_ARM,
            "value_matrix": VALUE.tolist(),
        },
    }


def number(value, fmt=",d"):
    """Russian decimal separator and digit grouping for the human-readable report."""
    return format(value, fmt).replace(",", " ").replace(".", ",")


def render_markdown(result: dict) -> str:
    """Summarise the replay. Proxy utility is conditional on the declared weights."""
    a, b = result["arms"]["A"], result["arms"]["B"]
    main, acc, srm = result["primary"], result["accuracy_test"], result["srm"]
    policy = result["policy"]
    (tn, fp), (fn, tp) = policy["value_matrix"]
    decision = (
        "Перевести B в Production" if result["promote"] else "Оставить A в Production"
    )
    low, high = (1000 * bound for bound in main["ci95"])
    reasons = {
        "sample_size": "в одной из групп мало участников",
        "allocation": "доли трафика отличаются от плана",
        "value": "значимый рост полезности не подтверждён",
        "accuracy": "снизилась доля верных ответов",
        "recall": "снизилась доля обнаруженных замедлений",
    }
    failed = [reason for key, reason in reasons.items() if not result["checks"][key]]
    explanation = ", ".join(failed) if failed else "все пять условий выполнены"
    lines = [
        "# PaceGuard ML. Результаты A/B-теста",
        "",
        f"**{decision}.** {explanation.capitalize()}.",
        "",
        (
            f"Доля верных прогнозов у A составила {number(a['accuracy'], '.2%')}, "
            f"у B — {number(b['accuracy'], '.2%')}. Из всех участников, которые замедлились, "
            f"A выявила {number(a['recall'], '.2%')}, а B — {number(b['recall'], '.2%')}."
        ),
        "",
        (
            f"Разница в полезности B − A на тысячу прогнозов составила "
            f"{number(main['delta_per_1000'], '+.2f')} у. е. "
            f"(95% ДИ от {number(low, '+.2f')} до {number(high, '+.2f')}, "
            f"p = {number(main['p_value'], '.4g')}). "
            "Этот тест оценивает разницу в средней полезности. Полноту я проверял отдельно."
        ),
        "",
        (
            f"В эксперименте `{result['experiment_id']}` я воспроизвёл по одному запросу "
            f"для каждого из {number(result['n'])} финишёров. "
            f"На долю B по плану приходилось {number(result['share_b'], '.1%')} запросов, "
            f"фактически — {number(b['n'] / result['n'], '.2%')}."
        ),
        "",
        f"| Метрика | A · v{a['version']} | B · v{b['version']} |",
        "|:---|---:|---:|",
        f"| Число прогнозов | {number(a['n'])} | {number(b['n'])} |",
    ]
    for key, name, fmt in [
        ("threshold", "Порог предупреждения", ".6f"),
        ("prevalence", "Доля участников с замедлением", ".2%"),
        ("accuracy", "Accuracy", ".2%"),
        ("precision", "Precision", ".2%"),
        ("recall", "Recall", ".2%"),
        ("f1", "F1", ".4f"),
        ("roc_auc", "ROC-AUC", ".4f"),
        ("conversion_rate", "Верные предупреждения / все прогнозы", ".2%"),
        ("engagement_rate", "Доля участников с предупреждением", ".2%"),
        ("value_per_request", "Средняя полезность, у. е.", ".5f"),
        ("value_total", "Суммарная полезность, у. е.", ",d"),
    ]:
        cells = ["н/д" if arm[key] is None else number(arm[key], fmt) for arm in (a, b)]
        lines.append(f"| {name} | {cells[0]} | {cells[1]} |")
    lines.extend(
        [
            "",
            "## Матрицы ошибок",
            "",
            "| Группа | Факт | Без предупреждения | Предупреждение |",
            "|:---|:---|---:|---:|",
        ]
    )
    for arm, metrics in result["arms"].items():
        for label, (skip, send) in zip(
            ["Без замедления", "Замедление"], metrics["confusion_matrix"]
        ):
            lines.append(f"| {arm} | {label} | {number(skip)} | {number(send)} |")
    lines.extend(
        [
            "",
            "## Правило принятия решения",
            "",
            (
                f"Полезность одного решения задана в условных единицах. Верный сигнал (TP) даёт {tp:+}, "
                f"ложное предупреждение (FP) даёт {fp:+}, пропуск замедления (FN) даёт {fn:+}, "
                f"верное отсутствие сигнала (TN) даёт {tn}. Для перевода нужны все пять условий."
            ),
            "",
            (
                f"- Двусторонний t-тест Уэлча сравнивает среднюю полезность в группах "
                f"(t = {number(main['t'], '.3f')}, df = {number(main['df'], '.1f')}, p = {number(main['p_value'], '.4g')})."
            ),
            (
                f"- Доля правильных решений изменилась на {number(acc['delta'] * 100, '+.2f')} п. п. "
                f"({acc['method']}, p = {number(acc['p_value'], '.4g')}). Это дополнительный анализ."
            ),
            (
                f"- Проверка трафика (SRM) сопоставляет размеры "
                f"групп с планом ({srm['method']}, p = {number(srm['p_value'], '.4g')})."
            ),
            "",
            "| Условие перевода в Production | Выполнено |",
            "|:---|:---:|",
        ]
    )
    for key, rule in [
        ("sample_size", f"Не менее {policy['min_per_arm']} участников в каждой группе"),
        ("allocation", f"Нет сигнала SRM при p ≥ {number(policy['srm_alpha'], 'g')}"),
        ("value", f"Рост средней полезности при p < {number(policy['alpha'], 'g')}"),
        ("accuracy", "Accuracy B ≥ Accuracy A"),
        ("recall", "Recall B ≥ Recall A"),
    ]:
        lines.append(f"| {rule} | {'Да' if result['checks'][key] else 'Нет'} |")
    lines.extend(
        [
            "",
            "## Что означают бизнес-метрики",
            "",
            (
                "В исторических данных нет сведений о том, открывал ли участник уведомление, "
                "менял ли поведение и совершал ли покупки. Верные сигналы среди всех прогнозов "
                "(TP/n) служат приближением к целевому результату, а доля предупреждений "
                "((TP + FP)/n) измеряет потенциальный охват. Фактические конверсия, выручка "
                "и вовлечённость неизвестны. Влияние на выручку можно оценить только после "
                "калибровки стоимости ошибок и эксперимента на живой аудитории."
            ),
            "",
            (
                "Результат относится к однократному анализу после получения всех меток. "
                "Ограничения по accuracy и recall проверяют точечные оценки, поэтому "
                "статистическая эквивалентность качества из них не следует."
            ),
            "",
        ]
    )
    return "\n".join(lines)
