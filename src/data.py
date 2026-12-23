"""
Data loading and preprocessing.

Design notes
------------
1.  *Deduplication happens before anything else.*  The raw BRFSS extract
    contains 18,078 exactly-duplicated rows (5.7%).  In the original pipeline
    these were counted but the processed file was written from a freshly loaded
    (still duplicated) frame, so identical records could land on both sides of
    the train/test split.  That inflates every metric for high-capacity models,
    which can memorise a duplicated row.  We drop duplicates once, at load time,
    and every downstream experiment inherits the clean frame.

2.  *Ordinal variables keep their order.*  AgeCategory and GenHealth are
    genuinely ordered, so integer codes carry real information and cost one
    column instead of thirteen.  Diabetic is only partly ordered ("Yes (during
    pregnancy)" is not simply "more diabetic" than borderline), so we keep the
    original project's ordinal code for continuity but also expose a binary
    collapse for sensitivity checks.

3.  *Scaling is NOT applied here.*  It belongs inside the model pipeline so the
    scaler is re-fit on each CV training fold only.  Fitting a scaler on the
    full dataset before cross-validation leaks the test folds' means and
    variances into training -- a small leak, but a leak, and trivially avoided.

4.  *Protected attributes are carried alongside, never silently dropped.*
    `load_dataset` returns a `meta` frame holding the raw Race / AgeCategory /
    Sex labels aligned to X, so the fairness audit can group by the human-
    readable category rather than reverse-engineering one-hot columns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config

# --------------------------------------------------------------------------
# Encoding dictionaries (kept identical to notebooks 01-03 for continuity)
# --------------------------------------------------------------------------
BINARY_COLS = [
    "Smoking",
    "AlcoholDrinking",
    "Stroke",
    "DiffWalking",
    "PhysicalActivity",
    "Asthma",
    "KidneyDisease",
    "SkinCancer",
]

AGE_MAPPING = {
    "18-24": 0, "25-29": 1, "30-34": 2, "35-39": 3, "40-44": 4,
    "45-49": 5, "50-54": 6, "55-59": 7, "60-64": 8, "65-69": 9,
    "70-74": 10, "75-79": 11, "80 or older": 12,
}

GENHEALTH_MAPPING = {"Poor": 0, "Fair": 1, "Good": 2, "Very good": 3, "Excellent": 4}

DIABETIC_MAPPING = {
    "No": 0,
    "No, borderline diabetes": 1,
    "Yes (during pregnancy)": 2,
    "Yes": 3,
}

CONTINUOUS_COLS = ["BMI", "PhysicalHealth", "MentalHealth", "SleepTime"]


@dataclass
class Dataset:
    """Container returned by :func:`load_dataset`."""

    X: pd.DataFrame          # model design matrix (numeric, named columns)
    y: pd.Series             # binary target, 1 = heart disease
    meta: pd.DataFrame       # protected / grouping attributes, aligned to X
    feature_names: list[str]

    def __len__(self) -> int:  # pragma: no cover - convenience only
        return len(self.y)


def load_raw(path=None) -> pd.DataFrame:
    """Read the raw CSV and drop exact duplicate records (see module docstring)."""
    path = path or config.RAW_DATA
    df = pd.read_csv(path)
    n_before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    df.attrs["n_duplicates_removed"] = n_before - len(df)
    return df


def encode(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the target / binary / ordinal / one-hot encodings."""
    df = df.copy()

    df["HeartDisease"] = df["HeartDisease"].map({"Yes": 1, "No": 0}).astype(np.int8)
    for col in BINARY_COLS:
        df[col] = df[col].map({"Yes": 1, "No": 0}).astype(np.int8)
    df["Sex"] = df["Sex"].map({"Male": 1, "Female": 0}).astype(np.int8)
    df["AgeCategory"] = df["AgeCategory"].map(AGE_MAPPING).astype(np.int8)
    df["GenHealth"] = df["GenHealth"].map(GENHEALTH_MAPPING).astype(np.int8)
    df["Diabetic"] = df["Diabetic"].map(DIABETIC_MAPPING).astype(np.int8)

    # drop_first=True: the dropped level (American Indian/Alaskan Native) becomes
    # the reference category.  It is still representable -- all race dummies zero
    # -- so no subgroup is excluded from the fairness audit.
    df = pd.get_dummies(df, columns=["Race"], drop_first=True, dtype=np.int8)
    return df


def load_dataset(path=None) -> Dataset:
    """Full load -> dedupe -> encode, returning X / y / protected attributes."""
    raw = load_raw(path)

    meta = pd.DataFrame(
        {
            "Race": raw["Race"].astype("category"),
            "AgeCategory": raw["AgeCategory"].astype("category"),
            "Sex": raw["Sex"].astype("category"),
        }
    )

    df = encode(raw)
    y = df["HeartDisease"].astype(np.int8)
    X = df.drop(columns=["HeartDisease"])

    # float32 keeps memory modest (300k x 21) without affecting results.
    X = X.astype(np.float32)

    meta.attrs["n_duplicates_removed"] = raw.attrs.get("n_duplicates_removed", 0)
    return Dataset(X=X, y=y, meta=meta, feature_names=list(X.columns))


def dataset_summary(ds: Dataset) -> pd.DataFrame:
    """Small descriptive table used in the notebook and the README."""
    pos = int(ds.y.sum())
    n = len(ds.y)
    return pd.DataFrame(
        {
            "value": [
                n,
                ds.X.shape[1],
                pos,
                n - pos,
                f"{pos / n:.4f}",
                f"{(n - pos) / pos:.1f} : 1",
                ds.meta.attrs.get("n_duplicates_removed", 0),
            ]
        },
        index=[
            "Observations (after dedupe)",
            "Features",
            "Positive cases (HeartDisease = 1)",
            "Negative cases",
            "Positive prevalence",
            "Imbalance ratio",
            "Duplicate rows removed",
        ],
    )
