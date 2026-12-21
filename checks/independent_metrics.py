"""Run with the project's Python from its root after paceguard.experiment.

Read the raw files and saved CatBoost model without using the package's feature
or metric implementations. Compare to the published or extended summary.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance
from sklearn import metrics as sk

report = json.loads(Path("reports/summary.json").read_text(encoding="utf-8"))
model = CatBoostClassifier().load_model("models/paceguard.cbm")
cols = ["age", "pace_5", "pace_10", "pace_15", "pace_change"]
assert model.feature_names_ == cols == report["features"]
clock = ["5K", "10K", "15K", "HALF", "finish"]


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-11)


def prep(df):
    t = df[clock]
    take = (
        df.age.between(18, 100)
        & (t.iloc[:, 0] > 0)
        & (np.diff(t.to_numpy(), axis=1) > 0).all(axis=1)
    )
    result = df.loc[take].copy()
    result["sex"] = result.sex.replace({"W": "F"}).fillna("Unknown")
    times = result[["5K", "10K", "15K"]].to_numpy()
    result[cols[1:4]] = np.diff(times, axis=1, prepend=0) / 5
    result["pace_change"] = (result["15K"] - result["10K"]) / result["5K"] - 1
    result["target"] = ((result.finish - result.HALF) * 20 > result.HALF * 23).astype(
        int
    )
    return result


bos = prep(
    pd.read_csv(
        "data/raw/boston.csv.gz",
        usecols=["Age", "M/F", "Year", *clock[:4], "Finish Net", "40K"],
    ).rename(columns={"Age": "age", "M/F": "sex", "Finish Net": "finish"})
)
assert bos.Year.isin([2021, 2022]).sum() == report["train_rows"]
assert (bos.Year == 2023).sum() == report["validation_rows"]
bad = bos[bos["40K"] > bos.finish]
ny = pd.read_csv(
    "data/raw/nyc.csv",
    usecols=["Age", "RunnerID", "Gender", "time", "splitCode", "OverallTime"],
)
end = (
    ny[ny.splitCode == "MAR"]
    .set_index("RunnerID", verify_integrity=True)
    .rename(columns={"Age": "age", "Gender": "sex"})
)
assert (end["time"] == end.OverallTime).all()
splits = (
    ny[ny["splitCode"].isin(clock[:4] + ["MAR"])]
    .pivot(index="RunnerID", columns="splitCode", values="time")
    .rename(columns={"MAR": "finish"})
)
times = splits.apply(lambda s: pd.to_timedelta(s, errors="coerce").dt.total_seconds())
nyc = prep(end[["age", "sex"]].join(times))
assert len(nyc) == report["nyc_valid_rows"]
control = nyc.loc[nyc.index % 2 == 0].copy()
assert len(control) + report["reserved"] == len(nyc)
subset = control[control.target == 1].sample(frac=0.2, random_state=42)
balance = pd.concat([control[control.target == 0], subset]).sort_index()
data = {
    "boston_2024": bos[bos.Year == 2024],
    "reference": control,
    "age_only": control.assign(age=control.age + 5),
    "labels_only": balance,
    "current": balance.assign(age=balance.age + 5),
}


def prob(frame):
    return model.predict_proba(frame[cols])[:, 1]


def optimal(x):
    p, r, t = sk.precision_recall_curve(x.target, prob(x))
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    k = f[:-1].argmax()
    return float(t[k]), float(f[k])


threshold, val_f1 = optimal(bos[bos.Year == 2023])
close(threshold, report["decision_threshold"])
val_filtered = optimal(bos[(bos.Year == 2023) & ~bos.index.isin(bad.index)])
result = {
    "boston_years": bos.Year.value_counts().sort_index().to_dict(),
    "threshold": threshold,
    "val_f1": val_f1,
    "inconsistent_40km": len(bad),
    "filtered_threshold_and_f1": val_filtered,
    "nyc_before": len(end),
    "nyc_after": len(nyc),
    "scenarios": {},
}
preds = {}
for k, x in data.items():
    expected = report[k]
    y = x.target.to_numpy()
    score = prob(x)
    a = preds[k] = (score >= threshold).astype(int)
    cm = sk.confusion_matrix(y, a, labels=[0, 1]).ravel()
    close(cm, [expected["confusion"][name] for name in ("tn", "fp", "fn", "tp")])
    for name, value in {
        "rows": len(y),
        "positive_rate": y.mean(),
        "accuracy": sk.accuracy_score(y, a),
        "precision": sk.precision_score(y, a),
        "recall": sk.recall_score(y, a),
        "f1": sk.f1_score(y, a),
        "roc_auc": sk.roc_auc_score(y, score),
    }.items():
        close(value, expected[name])
    rates = {}
    for sex, vals in expected["by_sex"].items():
        selected = x.sex.to_numpy() == sex
        yt, at = y[selected], a[selected]
        rates[sex] = np.array(
            [
                at.mean(),
                sk.recall_score(yt, at),
                1 - sk.recall_score(yt, at, pos_label=0),
            ]
        )
        close(rates[sex], [vals[q] for q in ["selection_rate", "tpr", "fpr"]])
        close(
            [len(yt), yt.sum(), sk.f1_score(yt, at)],
            [vals["rows"], vals["positives"], vals["f1"]],
        )
    gap = abs(rates["F"] - rates["M"])
    close(
        [*gap, max(gap[1:])],
        [expected[n] for n in ["dp_gap", "tpr_gap", "fpr_gap", "equalized_odds_gap"]],
    )
    ok = x.finish.to_numpy() >= 7200
    result["scenarios"][k] = {
        "f1": sk.f1_score(y, a),
        "below_2h": int((~ok).sum()),
        "f1_at_least_2h": sk.f1_score(y[ok], a[ok]),
        "all_positive_f1": sk.f1_score(y, np.ones_like(a)),
        "warnings": int(a.sum()),
    }
diff = preds["age_only"] - preds["reference"]
result["age_decision_changes"] = {
    "added": int(sum(diff > 0)),
    "removed": int(sum(diff < 0)),
}
if "age_decision_changes" in report:
    assert result["age_decision_changes"] == report["age_decision_changes"]
for key, left, right in [
    ("drift", control, data["current"]),
    ("external_drift", data["boston_2024"], control),
    ("labels_only_shift", control, balance),
]:
    result[key] = {
        c: float(wasserstein_distance(left[c], right[c]) / max(np.std(left[c]), 0.001))
        for c in cols
    }
    result[key]["target"] = float(
        jensenshannon(np.bincount(left.target), np.bincount(right.target))
    )
    for c, v in report.get(key, {}).items():
        close(result[key][c], v["score"])
        assert (v["score"] >= v["threshold"]) == v["detected"]
print(json.dumps(result, indent=2, allow_nan=False))
