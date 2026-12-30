"""Generate the offline PaceGuard A/B dashboard with Python's standard library."""

import json
from html import escape
from pathlib import Path

REPORTS = Path(__file__).resolve().parents[1] / "reports"
NAMES = {
    "age": "Возраст",
    "pace_5": "Темп на 0–5 км",
    "pace_10": "Темп на 5–10 км",
    "pace_15": "Темп на 10–15 км",
    "pace_change": "Изменение темпа",
}

STYLE = """
:root{--ink:#092943;--teal:#006E73;--rust:#ae3d22;--line:#dce7ea;--muted:#51687b}
*{box-sizing:border-box}
body{margin:0;color:var(--ink);background:#eff5f6;font:16px/1.4 'Segoe UI',Arial,sans-serif;font-variant-numeric:tabular-nums}
main,.details{width:min(1280px,100%);margin:auto;padding:26px 36px}
header{background:var(--ink);color:white;padding:26px 32px 31px;border-radius:20px}
nav,.row,.heading{display:flex;align-items:center;justify-content:space-between;gap:14px;flex-wrap:wrap}
nav{font-size:15px;color:#c5e1e6;border-bottom:1px solid #ffffff30;padding-bottom:18px}
nav strong{font-size:19px;color:#fff;letter-spacing:.1px}
nav strong:before{content:'';display:inline-block;width:25px;height:14px;margin-right:10px;background:repeating-linear-gradient(90deg,#61dace 0 5px,transparent 5px 9px);transform:skew(-22deg)}
h1,h2,h3,p{margin:0}
h1{font-size:clamp(29px,3vw,40px);line-height:1.16;letter-spacing:-.9px;margin:21px 0 9px}
header p{font-size:18px;color:#dceef4}
h2{font-size:23px;letter-spacing:-.45px}
h3{font-size:17px}
p{color:var(--muted)}
.grid{display:grid;grid-template-columns:1.48fr 1fr;gap:18px;margin:18px 0}
article,section{background:white;border:1px solid var(--line);border-radius:16px;padding:24px 27px;min-width:0}
section{margin-bottom:18px}
small,.small{font-size:14px;color:var(--muted)}
.tag{font-size:14px;font-weight:650;border-radius:6px;color:var(--teal);background:#dff3ef;padding:5px 10px}
table{width:100%;border-collapse:collapse;text-align:right;font-size:16px}
td,th{padding:10px 0 10px 10px;border-bottom:1px solid var(--line)}
td:first-child, th:first-child{text-align:left;padding-left:0}
th{font-size:14px;color:var(--muted);font-weight:550}
tr:last-child td{border-bottom:0}
td:first-child{font-weight:600}
.better{color:var(--teal)}
.worse{color:var(--rust)}
.diff{width:31%;position:relative}
.track{display:block;height:14px;position:relative;background:#f0f5f6}
.diff .track:before{content:'';background:#658394;position:absolute;left:50%;width:1px;top:-4px;bottom:-4px}
.track i{position:absolute;height:100%;background:currentColor;border-radius:2px}
.metric{font-size:15px;color:var(--muted)}
.metric b{color:var(--ink)}
.switch{position:relative}
input[type=radio]{opacity:0;position:absolute;width:0;height:0}
label{cursor:pointer;display:inline-block;font-size:15px;font-weight:600;color:var(--teal);margin:14px 0 5px;padding:6px 12px;border-radius:7px;background:#edf5f5}
input:checked+label{color:#fff;background:var(--teal)}
input:focus-visible+label{outline:3px solid #e7a43a;outline-offset:3px}
.alt{display:none}
.second:checked~.alt{display:block}
.second:checked~.first{display:none}
.guard{display:flex;gap:12px;padding:12px 0;border-bottom:1px solid var(--line);align-items:center}
.guard:last-child{border-bottom:none;padding-bottom:0}
.guard i{flex:none;text-align:center;width:26px;line-height:26px;font-weight:700;font-style:normal;border-radius:50%;background:#dff3ef}
.guard.worse i{background:#ffede7}
.guard b{display:block}
.guard.better b{color:var(--ink)}
.guard small{display:block;margin-top:1px}
.band{display:grid;grid-template-columns:1fr 1.15fr 1.2fr;gap:24px;background:#d9eeeb;border:0}
.band b{display:block;font-size:26px;letter-spacing:-.45px;line-height:1.35}
.band span{color:var(--teal);font-size:14px;font-weight:650}
.band p{font-size:15px;margin-top:3px;color:#35596a}
.band div+div{border-left:1px solid #b1d3d1;padding-left:24px}
.psi{width:52%}
.psi .track:after{content:'';position:absolute;left:var(--threshold);width:2px;top:-6px;bottom:-6px;background:var(--ink)}
.flow{display:grid;grid-template-columns:repeat(3,1fr);gap:24px;margin-top:18px}
.flow h3{margin-bottom:6px}
.note{margin-top:14px;font-size:15px;line-height:1.55}
footer{padding:0 6px 16px}
details{margin-top:18px}
summary{cursor:pointer;color:var(--teal);font-weight:600}
@media(max-width:980px){.grid{grid-template-columns:1fr}main,.details{padding:16px}.band,.flow{gap:15px}.band div+div{padding-left:12px}.band b{font-size:22px}}
@media(max-width:650px){main,.details{padding:10px}header,section,article{padding:17px 14px}nav{gap:4px}header p{font-size:16px}h2{font-size:20px}.band,.flow{grid-template-columns:1fr}.band div+div{border:0;border-top:1px solid #b1d3d1;padding:12px 0 0}.diff{display:none}.psi{width:33%}td,th{font-size:13px;padding:9px 0 9px 4px}label{font-size:13px;padding:7px 9px}.grid{gap:12px;margin:12px 0}.metric{font-size:13px}}
@media print{body{background:white}main,.details{padding:0}section,article,header{break-inside:avoid}*{print-color-adjust:exact}}
"""


def num(value, digits=0, *, signed=False):
    if value is None:
        return "—"
    text = format(value, f"{'+' if signed else ''},.{digits}f")
    return text.replace(",", " ").replace(".", ",").replace("-", "−")


def percent(value):
    return num(value * 100, 2) + " %"


def comparison(a, b):
    metrics = [
        ("Accuracy", "accuracy"),
        ("Recall", "recall"),
        ("Precision", "precision"),
        ("F1", "f1"),
        ("ROC AUC", "roc_auc"),
    ]
    rows = []
    scale = max(
        [0.03] + [abs(b[k] - a[k]) for _, k in metrics if None not in (a[k], b[k])]
    )
    for name, key in metrics:
        change = "—"
        bar = ""
        color = ""
        if None not in (a[key], b[key]):
            delta = b[key] - a[key]
            change = num(delta, 4, signed=True)
            color = "better" if delta >= 0 else "worse"
            width = 50 * abs(delta) / scale
            left = 50 if delta >= 0 else 50 - width
            bar = f'<i style="left:{left:.3f}%;width:{width:.3f}%"></i>'
        rows.append(f"""<tr><td>{name}</td><td>{num(a[key], 4)}</td><td>{num(b[key], 4)}</td>
            <td class="diff {color}"><span class="track">{bar}</span></td>
            <td class="{color}"><b>{change}</b></td></tr>""")
    errors = []
    for key, i, j in [
        ("Верные сигналы", 1, 1),
        ("Ложные сигналы", 0, 1),
        ("Пропуски", 1, 0),
        ("Без сигнала и замедления", 0, 0),
    ]:
        x, y = (arm["confusion_matrix"][i][j] for arm in (a, b))
        errors.append(f"""<tr><td>{key}</td><td>{num(x)}</td><td>{num(y)}</td>
            <td>{num(1000 * (y / b["n"] - x / a["n"]), 1, signed=True)}</td></tr>""")
    return f"""
    <article class="switch">
      <h2>Качество прогноза</h2>
      <input id="scores" type="radio" name="view" checked><label for="scores">Метрики</label>
      <input id="errors" class="second" type="radio" name="view"><label for="errors">Матрица ошибок</label>
      <div class="first">
        <table><thead><tr><th>Метрика</th><th>A</th><th>B</th><th class="diff"></th><th>B − A</th></tr></thead>
        <tbody>{"".join(rows)}</tbody></table>
        <p class="metric note"><b>A</b> · {num(a["n"])} прогнозов &nbsp; &nbsp; <b>B</b> · {num(b["n"])} прогнозов</p>
      </div>
      <div class="alt">
        <table><thead><tr><th>Исход</th><th>A</th><th>B</th><th>Δ на 1 000</th></tr></thead>
        <tbody>{"".join(errors)}</tbody></table>
        <p class="note">В столбцах A и B указано число исходов. Последний столбец показывает разницу B − A на тысячу прогнозов в каждой группе.</p>
      </div>
    </article>"""


def checks(d, a, b):
    rules = d["policy"]
    info = {
        "sample_size": (
            "Достаточно участников",
            f"Минимум {num(rules['min_per_arm'])} в каждой группе",
        ),
        "allocation": (
            "Распределение трафика",
            f"SRM · p = {num(d['srm']['p_value'], 4)} при пороге {num(rules['srm_alpha'], 2)}",
        ),
        "value": (
            "Рост средней полезности",
            f"Тест Уэлча · p = {num(d['primary']['p_value'], 4)} при α = {num(rules['alpha'], 2)}",
        ),
        "accuracy": (
            "Accuracy B ≥ Accuracy A",
            f"{percent(b['accuracy'])} у B против {percent(a['accuracy'])} у A",
        ),
        "recall": (
            "Recall B ≥ Recall A",
            f"{percent(b['recall'])} у B против {percent(a['recall'])} у A",
        ),
    }
    passed = sum(d["checks"].values())
    output = [
        f'<article><div class="heading"><h2>Условия выпуска</h2><span class="tag">{passed} из {len(info)}</span></div>'
    ]
    for key, (title, text) in info.items():
        valid = d["checks"][key]
        color, mark = ("better", "✓") if valid else ("worse", "×")
        output.append(
            f'<div class="guard {color}"><i>{mark}</i><div><b>{title}</b><small>{text}</small></div></div>'
        )
    return "".join(output) + "</article>"


def drift(monitor):
    windows = monitor["windows"]
    scale = (
        max(
            windows[k][metric]
            for k in ("current", "stable")
            for metric in ("threshold", "max_psi")
        )
        * 1.05
    )
    panes = []
    for key, css in [("current", "first"), ("stable", "alt")]:
        window = windows[key]
        threshold = window["threshold"]
        bars = []
        for feature, name in NAMES.items():
            psi = window["psi"][feature]
            color = "worse" if psi > threshold else "better"
            bars.append(f"""<tr><td>{name}</td>
                <td class="psi {color}"><span class="track"><i style="left:0;width:{100 * psi / scale:.3f}%"></i></span></td>
                <td class="{color}"><b>{num(psi, 4)}</b></td></tr>""")
        outcome = "Есть сигнал дрейфа" if window["drift"] else "Сигнала дрейфа нет"
        panes.append(f"""
        <div class="{css}" style="--threshold:{100 * threshold / scale:.3f}%">
        <table><thead><tr><th>Признак</th><th></th><th>PSI</th></tr></thead><tbody>{"".join(bars)}</tbody></table>
        <p class="note"><b>{outcome}.</b> В окне {num(window["n"])} участников.
        Максимальный PSI равен {num(window["max_psi"], 4)}. Вертикальная линия показывает порог {num(threshold, 2)}.</p>
        </div>""")
    return f"""
    <section class="switch">
      <h2>Что запустило переобучение</h2>
      <p class="note">Индекс стабильности популяции (PSI) показывает, насколько изменилось распределение каждого признака
      относительно Бостона 2021–2022 годов ({num(windows["reference"]["n"])} финишёров).
      Для запуска достаточно одного превышения порога в новом окне.</p>
      <input id="current" type="radio" name="window" checked><label for="current">Нью-Йорк 2025</label>
      <input id="stable" type="radio" name="window" class="second"><label for="stable">Бостон 2024</label>
      {"".join(panes)}
    </section>"""


def routing(http):
    if not http:
        return ""
    rows = []
    for request in http["routes"]:
        rows.append(f"""<tr><td>{percent(request["share_b"])}</td>
        <td>{escape(request["arm"])}</td><td>{num(request["probability"], 4)}</td>
        <td>{num(request["threshold"], 4)}</td><td>{int(request["prediction"])}</td></tr>""")
    return f"""
    <details><summary>Как Flask распределяет запросы</summary>
    <p class="note">Отдельная проверка API с одним тестовым идентификатором.
    При смене доли трафика B запрос может перейти к другой версии. В самом эксперименте доля фиксирована.</p>
    <table><thead><tr><th>Доля B</th><th>Группа</th><th>Оценка</th><th>Порог</th><th>Класс</th></tr></thead>
    <tbody>{"".join(rows)}</tbody></table></details>"""


def render(d, monitor, http=None):
    if d["data"]["sha256"] != monitor["data"]["sha256"]:
        raise ValueError("Decision and drift report must use the same data")
    a, b = d["arms"]["A"], d["arms"]["B"]
    title = (
        "Модель B переходит в Production"
        if d["promote"]
        else "Модель A остаётся в Production"
    )
    diff = num(100 * (b["accuracy"] - a["accuracy"]), 2, signed=True)
    recall = num(100 * (b["recall"] - a["recall"]), 2, signed=True)
    if d["checks"]["accuracy"] and not d["checks"]["recall"]:
        headline = f"У B выше доля верных ответов ({diff} п. п.), но ниже полнота обнаружения замедлений ({recall} п. п.)."
    else:
        headline = f"Изменение доли верных ответов у B составило {diff} п. п., изменение полноты — {recall} п. п."
    primary = d["primary"]
    lo, hi = primary["ci95"]
    model = d["candidate"]
    winner = (
        "Gradient Boosting" if model["winner"] == "gbc" else escape(model["winner"])
    )
    threshold_a, threshold_b = num(a["threshold"], 4), num(b["threshold"], 4)
    state_a, state_b = (escape(d["after"][arm["version"]]) for arm in (a, b))
    return f"""<!DOCTYPE html>
<html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>PaceGuard ML · Результаты A/B</title><style>{STYLE}</style></head>
<body>
<main id="comparison">
<header>
<nav><strong>PaceGuard ML</strong><span>Нью-Йорк 2025 &nbsp; / &nbsp; {num(d["n"])} финишёров &nbsp; / &nbsp; A/B по историческим данным</span></nav>
<h1>{title}</h1>
<p>{headline}</p>
</header>
<div class="grid">{comparison(a, b)}{checks(d, a, b)}</div>
<section class="band">
  <div><span>Полезность B − A на 1 000 прогнозов</span>
    <b>{num(primary["delta_per_1000"], 2, signed=True)} у. е.</b>
    <p>95% ДИ от {num(1000 * lo, 2, signed=True)} до {num(1000 * hi, 2, signed=True)}</p></div>
  <div><span>A &nbsp; / &nbsp; {state_a}</span><b>CatBoost</b><p>Бостон · порог {threshold_a}</p></div>
  <div><span>B &nbsp; / &nbsp; {state_b}</span><b>{winner}</b><p>Нью-Йорк · порог {threshold_b}</p></div>
</section>
</main>
<div class="details" style="padding-top:0">
{drift(monitor)}
<section>
<h2>Как модель B дошла до A/B-проверки</h2>
<div class="flow">
<div><h3>1. Отбор в PyCaret</h3><p>На {num(monitor["windows"]["current"]["n"])} записях сравнили {num(model["models_logged"])} моделей по средней ROC AUC на пяти фолдах. Выбрали {winner}.</p></div>
<div><h3>2. Независимая проверка</h3><p>На {num(monitor["windows"]["holdout"]["n"])} других участниках ROC AUC составила {num(model["metrics"]["auc"], 4)} при минимуме {num(model["gate"]["min_auc"], 2)}, а полнота — {percent(model["metrics"]["recall"])} при минимуме {percent(model["gate"]["min_recall"])}.</p></div>
<div><h3>3. Назначение группы</h3><p>В эксперименте каждый участник попал в одну группу. Доля B по плану {percent(d["share_b"])}, фактически {percent(b["n"] / d["n"])}. Для выпуска нужны все пять условий.</p></div>
</div>
{routing(http)}
</section>
<footer class="small">На 15-м километре прогнозируем, займёт ли вторая половина марафона более чем на 15% больше времени, чем первая. Правильный сигнал даёт +1, ложный сигнал или пропуск — −1, верное отсутствие сигнала — 0. Полезность измеряется в условных единицах. Предупреждения участникам не отправлялись, влияние на поведение и выручку не измерялось.</footer>
</div></body></html>"""


def main():
    def read(name):
        return json.loads((REPORTS / name).read_text(encoding="utf-8"))

    http = read("http.json") if (REPORTS / "http.json").is_file() else None
    document = render(read("decision.json"), read("monitor.json"), http)
    cleaned = "\n".join(line.rstrip() for line in document.splitlines()) + "\n"
    (REPORTS / "index.html").write_text(cleaned, encoding="utf-8")


if __name__ == "__main__":
    main()
