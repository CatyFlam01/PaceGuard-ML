"""Prepare immutable numeric windows for the experiment. No runner identifiers on disk."""

import hashlib
import sys
from functools import lru_cache

import numpy as np
import pandas as pd

from .config import DATA, ROOT, SEED, read_json, write_json

FEATURES = ["age", "pace_5", "pace_10", "pace_15", "pace_change"]
MANIFEST = DATA.with_name("windows.json")


def to_features(df):
    if df.empty or set(df.columns) != set(FEATURES) or not df.columns.is_unique:
        raise ValueError("Expected five features available at km 15")
    values = df[FEATURES].to_numpy(dtype=float)
    age, first, _second, third, change = values.T
    if not (
        np.isfinite(values).all()
        and (age == np.floor(age)).all()
        and ((age >= 18) & (age <= 100)).all()
        and (values[:, 1:4] > 0).all()
        and np.allclose(change, third / first - 1, rtol=1e-8, atol=1e-8)
    ):
        raise ValueError("Inconsistent age, segment times or pace_change")
    return pd.DataFrame(values, columns=FEATURES, index=df.index)


def xy(frame):
    return to_features(frame[FEATURES]), frame.target.astype(int)


def digest():
    return hashlib.sha256(DATA.read_bytes()).hexdigest()


def prepare():
    # Use the same race filters, timing convention and checksums as the monitoring project.
    sys.path.insert(0, str(ROOT.parent))
    from paceguard.data import FEATURES as ORIGINAL
    from paceguard.data import load_boston, load_nyc
    from paceguard.download import DATA as SOURCES
    from paceguard.download import RAW, fetch

    if ORIGINAL != FEATURES:
        raise ValueError("Feature definitions changed")
    for name, metadata in SOURCES.items():
        fetch(RAW / name, *metadata)
    boston, ny = load_boston(), load_nyc()
    new = ny.loc[ny.index % 2 == 0].sample(frac=1, random_state=SEED)
    reserved = ny.loc[ny.index % 2 == 1].sample(frac=1, random_state=SEED + 1)
    if not new.index.intersection(reserved.index).empty or len(new) + len(
        reserved
    ) != len(ny):
        raise ValueError("Overlapping samples")
    parts = {
        "reference": boston[boston.Year <= 2022],
        "calibration": boston[boston.Year == 2023],
        "stable": boston[boston.Year == 2024],
        "current": new.iloc[:20000],
        "holdout": new.iloc[20000:],
        "replay": reserved,
    }
    dataset = pd.concat(
        [frame[FEATURES + ["target"]].assign(window=k) for k, frame in parts.items()],
        ignore_index=True,
    )
    DATA.parent.mkdir(exist_ok=True)
    # mtime and newline are explicit so repeated runs can verify the same input.
    dataset.to_csv(
        DATA,
        index=False,
        lineterminator="\n",
        compression={"method": "gzip", "mtime": 0},
    )
    metadata = {
        "sha256": digest(),
        "counts": {k: len(v) for k, v in parts.items()},
        "sources": {k: v[1] for k, v in SOURCES.items()},
        "seed": SEED,
    }
    write_json(MANIFEST, metadata)
    windows.cache_clear()
    print("Prepared:", windows()[1])


@lru_cache(maxsize=1)
def windows():
    if not MANIFEST.is_file() or not DATA.is_file():
        raise FileNotFoundError(
            "Run python run.py prepare from retraining before training."
        )
    metadata = read_json(MANIFEST)
    if digest() != metadata["sha256"]:
        raise ValueError("Window checksum mismatch")
    rows = pd.read_csv(DATA, float_precision="round_trip")
    if not rows.target.isin([0, 1]).all() or set(rows.columns) != set(
        FEATURES + ["target", "window"]
    ):
        raise ValueError("Unexpected columns or target")
    to_features(rows[FEATURES])
    groups = {
        k: v.drop(columns="window").reset_index(drop=True)
        for k, v in rows.groupby("window")
    }
    if {k: len(v) for k, v in groups.items()} != metadata["counts"] or len(rows) != sum(
        metadata["counts"].values()
    ):
        raise ValueError("Mismatch in window sizes")
    return groups, metadata
