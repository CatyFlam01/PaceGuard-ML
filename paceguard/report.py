"""Отчёт о качестве прогноза и дрейфе данных в PaceGuard ML."""

from html import escape

STYLES = """
* { box-sizing: border-box }
body { margin: 0; background: #eaf0f3; color: #12324b;
       font: 17px/1.35 "Segoe UI", Arial, sans-serif; font-variant-numeric: tabular-nums }
main { max-width: 1060px; margin: auto; padding: 18px 0 }
header, section { padding: 26px 34px; margin: 0 0 18px; background: white }
header { background: #102f49; color: white; padding-block: 34px }
header p { color: #c9dfe9; margin-bottom: 0 }
header strong { color: #91e3d6 }
h1, h2 { margin: 0; line-height: 1.15; letter-spacing: -.025em }
h1 { font-size: 41px; margin-top: 12px }
h2 { font-size: 30px }
p { margin: 10px 0 16px }
section { break-inside: avoid }
section p:last-child { margin-bottom: 0 }
div { overflow-x: auto }
table { border-collapse: collapse; width: 100%; text-align: right }
th, td { padding: 8px 11px; border-bottom: 1px solid #dfe9ec; white-space: nowrap }
th { font-weight: 600 }
thead { background: #143953; color: white }
th:first-child, .left { text-align: left }
tbody tr:nth-child(even) { background: #f3f7f8 }
tbody tr.focus { background: #e1f4ef; font-weight: 700 }
.ref, a { color: #006f68 }
.sim { color: #ad4425 }
.legend { color: #476074; font-size: 15px }
.conclusion { padding-left: 15px; border-left: 4px solid #0b8179; margin-top: 16px }
.bar { display: inline-block; vertical-align: middle; width: 92px; height: 8px;
       margin-right: 12px; background: #dce5e9 }
.bar span { display: block; height: 100%; background: currentColor }
#fairness th, #fairness td { padding: 6px 9px }
@media (max-width: 780px) {
    header, section { padding: 18px }
    h1 { font-size: 32px }
    h2 { font-size: 26px }
    .bar { display: none }
}
@media print {
    @page { size: A4 landscape; margin: 12mm }
    body { background: white; print-color-adjust: exact }
    main { padding: 0 }
    header, section { padding: 12px }
    div { overflow: visible }
}
"""


def _number(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "н/д"
    return f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")


def _percent(value: float | None) -> str:
    return "н/д" if value is None else _number(100 * value, 1) + "%"


def _points(value: float | None) -> str:
    return "н/д" if value is None else _number(100 * value, 2) + " п. п."


def _score_cell(value: float | None, color: str, as_percent: bool) -> str:
    if value is None:
        return "<td>н/д</td>"
    label = _percent(value) if as_percent else _number(value)
    return (
        f'<td class="{color}"><span class="bar" aria-hidden="true">'
        f'<span style="width:{100 * value:.2f}%"></span></span>{label}</td>'
    )


def _quality(before: dict, after: dict) -> str:
    rows = []
    for metric, label in [
        ("positive_rate", "Фактическая доля замедлений"),
        ("precision", "Точность предупреждений (Precision)"),
        ("recall", "Полнота (Recall)"),
        ("f1", "F1 для класса «замедление»"),
        ("accuracy", "Доля верных прогнозов (Accuracy)"),
        ("roc_auc", "ROC AUC"),
    ]:
        as_percent = metric not in ("f1", "roc_auc")
        style = ' class="focus"' if metric == "f1" else ""
        rows.append(
            f"<tr{style}><th>{label}</th>"
            + _score_cell(before[metric], "ref", as_percent)
            + _score_cell(after[metric], "sim", as_percent)
            + "</tr>"
        )
    counts = after["confusion"]
    alerts = counts["tp"] + counts["fp"]
    return f"""
    <section id="quality">
    <h2>Качество прогноза на отметке 15 км</h2>
    <p>Замедление означает, что на вторую половину марафона ушло более чем на 15% больше
    времени, чем на первую. CatBoost использует возраст и время на отметках 5, 10 и 15 км.</p>
    <div><table>
    <thead><tr><th>Показатель</th><th>Контроль, n = {_number(before["rows"], 0)}</th>
    <th>Сдвиг, n = {_number(after["rows"], 0)}</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table></div>
    <p class="legend">Длина полосы соответствует значению от 0 до 1.
    F1 объединяет точность и полноту прогноза.</p>
    <p class="conclusion">После сдвига модель выдала <b>{_number(alerts, 0)}</b> предупреждений.
    Из них верных <b>{_number(counts["tp"], 0)}</b>, ложных <b>{_number(counts["fp"], 0)}</b>.
    Модель пропустила <b>{_number(counts["fn"], 0)}</b> замедлений.
    При сравнении точности важно учитывать, что замедления стали встречаться реже.</p>
    </section>"""


def _fairness(before: dict, after: dict) -> str:
    rows = []
    for sample, color, stats in [("Контроль", "ref", before), ("Сдвиг", "sim", after)]:
        for key, group in sorted(stats["by_sex"].items()):
            interval = group["tpr_ci95"]
            bounds = (
                "н/д" if interval is None else "–".join(_percent(x) for x in interval)
            )
            rows.append(
                f'<tr><th class="{color}">{sample}, {escape(key)}</th>'
                f"<td>{_number(group['rows'], 0)}</td><td>{_number(group['positives'], 0)}</td>"
                f"<td>{_percent(group['selection_rate'])}</td><td>{_percent(group['tpr'])}</td>"
                f"<td>{bounds}</td><td>{_percent(group['fpr'])}</td>"
                f"<td>{_number(group['f1'])}</td></tr>"
            )
    return f"""
    <section id="fairness">
    <h2>Различия в качестве прогноза по полу</h2>
    <p>Я исключил пол из обучения и использовал его для проверки ошибок.
    Разрывы показывают абсолютную разницу между женщинами (F) и мужчинами (M).</p>
    <div><table>
    <thead><tr><th>Выборка</th><th>Бегунов</th><th>Замедлений</th><th>Сигналы</th>
    <th>TPR</th><th>95% ДИ для TPR</th><th>FPR</th><th>F1</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table></div>
    <p class="legend">Сигналы показывают долю бегунов с предупреждением.
    TPR отражает долю обнаруженных замедлений, FPR показывает долю ложных сигналов среди
    бегунов без замедления. Для TPR приведён доверительный интервал Уилсона.</p>
    <p class="conclusion">Разрыв в доле предупреждений составил
    <b>{_points(before["dp_gap"])}</b> в контроле и <b>{_points(after["dp_gap"])}</b> после сдвига.
    Разрыв в полноте составил <b>{_points(before["tpr_gap"])}</b> и
    <b>{_points(after["tpr_gap"])}</b> соответственно.
    Эти различия зависят от состава групп и сами по себе не устанавливают причину ошибок.</p>
    </section>"""


def _drift(metrics: dict) -> str:
    labels = {
        "age": "Возраст",
        "pace_5": "Темп на 0–5 км",
        "pace_10": "Темп на 5–10 км",
        "pace_15": "Темп на 10–15 км",
        "pace_change": "Изменение темпа",
        "target": "Класс замедления",
    }
    methods = {
        "wasserstein": "Вассерштейна",
        "jensenshannon": "Дженсена и Шеннона",
    }
    rows = []
    for key, result in metrics.items():
        method = result["method"]
        label = labels.get(key, key)
        detected = result["detected"]
        rows.append(
            f'<tr><th>{escape(label)}</th><td class="left">{escape(methods.get(method, method))}'
            f"</td><td>{_number(result['score'])}</td><td>{_number(result['threshold'])}</td>"
            f'<td class="{"sim" if detected else "ref"}"><b>'
            f"{'Есть сдвиг' if detected else 'В пределах порога'}</b></td></tr>"
        )
    return f"""
    <section id="drift">
    <h2>Какие распределения изменились по оценке Evidently</h2>
    <p>Из контрольной выборки я отобрал подмножество с меньшей долей замедлений
    и увеличил возраст каждого участника на пять лет. Фактические результаты забега сохранил.</p>
    <div><table>
    <thead><tr><th>Показатель</th><th class="left">Расстояние</th><th>Значение</th>
    <th>Порог</th><th>Результат</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
    <p class="legend">Чем больше расстояние, тем сильнее сдвиг по выбранной метрике.
    Значения разных методов сравнивают с их собственными порогами.</p>
    <p class="conclusion">Темп на отдельных отрезках остался в пределах порога,
    а отношение темпа на третьем отрезке к первому изменилось. Этот показатель доступен уже
    на 15-м км. Долю замедлений можно проверить только после финиша.</p>
    <p><a href="evidently.html">Открыть подробный отчёт Evidently</a></p>
    </section>"""


def _scenarios(summary: dict) -> str:
    rows = []
    for key, label in [
        ("boston_2024", "Бостон 2024"),
        ("reference", "Нью-Йорк 2025, контроль"),
        ("age_only", "Только возраст +5 лет"),
        ("labels_only", "Только доля замедлений"),
        ("current", "Оба сдвига"),
    ]:
        result = summary[key]
        rows.append(
            f"<tr><th>{label}</th><td>{_number(result['rows'], 0)}</td>"
            f"<td>{_percent(result['positive_rate'])}</td><td>{_number(result['precision'])}</td>"
            f"<td>{_number(result['recall'])}</td><td>{_number(result['f1'])}</td></tr>"
        )
    base = summary["reference"]["f1"]
    changes = summary["age_decision_changes"]
    loss = 1 - summary["current"]["f1"] / base
    return f"""
    <section id="scenarios">
    <h2>Как меняется F1 при каждом сдвиге</h2>
    <p>Я обучил CatBoost на {_number(summary["train_rows"], 0)} результатах Бостона 2021–2022 годов.
    На данных 2023 года выбрал порог вероятности {_number(summary["decision_threshold"], 4)}
    по максимуму F1. Для всех проверок порог и модель одинаковы.</p>
    <div><table><thead><tr><th>Сценарий</th><th>Бегунов</th><th>Замедлились</th>
    <th>Precision</th><th>Recall</th><th>F1</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>
    <p class="legend">Для изменения баланса классов я случайно оставил 20% случаев замедления
    и все остальные наблюдения. Три симуляции используют данные контрольной группы.</p>
    <p>При сдвиге только возраста F1 изменился мало, но модель добавила
    {_number(changes["added"], 0)} предупреждение и сняла {_number(changes["removed"], 0)}.</p>
    <p class="conclusion">При двух сдвигах F1 снизился на <b>{_percent(loss)}</b> относительно контроля.
    Основная потеря точности проявилась при уменьшении доли замедлений.
    Prometheus подаёт сигнал, если F1 держится ниже {_number(0.9 * base, 4)} в течение 10 секунд.</p>
    <p><a href="cities.html">Evidently. Сравнение Бостона и Нью-Йорка</a></p>
    </section>"""


def render(summary: dict) -> str:
    """Вернуть HTML с результатами одного завершённого запуска."""
    before, after = summary["reference"], summary["current"]
    return f"""<!doctype html>
    <html lang="ru"><head><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>PaceGuard ML. Мониторинг модели на данных Нью-Йоркского марафона</title>
    <style>{STYLES}</style></head>
    <body><main>
    <header><strong>PaceGuard ML</strong> / Нью-Йоркский марафон 2025 года
    <h1>Прогноз замедления после середины дистанции</h1>
    <p>Гогита Мандзулашвили, РИМ-250922к</p></header>
{_quality(before, after)}
{_scenarios(summary)}
{_fairness(before, after)}
{_drift(summary["drift"])}
    </main></body></html>"""
