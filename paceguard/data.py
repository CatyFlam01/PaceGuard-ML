"""One record per race finisher, with a strict prediction cutoff at 15 km."""

import pandas as pd

from paceguard.download import DATA, RAW, verify

SPLITS = ["5K", "10K", "15K", "HALF", "finish"]
FEATURES = ["age", "pace_5", "pace_10", "pace_15", "pace_change"]
SEED = 42


def features(frame: pd.DataFrame) -> pd.DataFrame:
    """Only times already observed at 15 km. Pace is in seconds per kilometre."""
    result = frame[["age"]].copy()
    result["pace_5"] = frame["5K"] / 5
    result["pace_10"] = (frame["10K"] - frame["5K"]) / 5
    result["pace_15"] = (frame["15K"] - frame["10K"]) / 5
    result["pace_change"] = result["pace_15"] / result["pace_5"] - 1
    return result


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    # Age 0 and missing splits occur in the public files. Keep only adult finishers.
    times = frame[SPLITS]
    valid = (
        frame["age"].between(18, 100)
        & times.notna().all(axis=1)
        & (times["5K"] > 0)
        & (times.diff(axis=1).iloc[:, 1:] > 0).all(axis=1)
    )
    kept = frame.loc[valid]
    result = features(kept)
    result["sex"] = kept["sex"].replace({"W": "F"}).fillna("Unknown")
    # Integer arithmetic makes the strict 15% boundary unambiguous.
    result["target"] = (
        (kept["finish"] - kept["HALF"]) * 100 > kept["HALF"] * 115
    ).astype(int)
    return result


def load_boston() -> pd.DataFrame:
    path = RAW / "boston.csv.gz"
    verify(path, DATA[path.name][1])
    raw = pd.read_csv(path, usecols=["Age", "M/F", "Year", *SPLITS[:-1], "Finish Net"])
    raw = raw.rename(columns={"Age": "age", "M/F": "sex", "Finish Net": "finish"})
    return clean(raw).join(raw["Year"])


def load_nyc() -> pd.DataFrame:
    path = RAW / "nyc.csv"
    verify(path, DATA[path.name][1])
    fields = ["RunnerID", "Age", "Gender", "splitCode", "time", "OverallTime"]
    data = pd.read_csv(path, usecols=fields)
    finish = data.loc[
        data.splitCode == "MAR", ["RunnerID", "Age", "Gender", "OverallTime"]
    ]
    finish = finish.set_index("RunnerID", verify_integrity=True)
    finish["finish"] = pd.to_timedelta(
        finish["OverallTime"], errors="coerce"
    ).dt.total_seconds()
    splits = data.loc[data.splitCode.isin(SPLITS[:-1])].copy()
    splits["time"] = pd.to_timedelta(splits["time"], errors="coerce").dt.total_seconds()
    wide = splits.pivot(index="RunnerID", columns="splitCode", values="time")
    return clean(finish.join(wide).rename(columns={"Gender": "sex", "Age": "age"}))


def simulate(
    reference: pd.DataFrame, *, shift_age: bool, shift_labels: bool
) -> pd.DataFrame:
    """Demonstrate covariate and label shifts independently or together."""
    current = reference.copy()
    if shift_labels:
        positive = current[current["target"] == 1].sample(frac=0.2, random_state=SEED)
        current = pd.concat([current[current["target"] == 0], positive]).sort_index()
    if shift_age:
        current["age"] += 5
    return current
