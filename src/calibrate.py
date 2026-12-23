"""
Probability calibration.

Why this matters for this project specifically: the deliverable of a risk model
is not a label, it is a *risk*.  A clinician acting on "this patient has a 12%
ten-year risk" needs that 12% to mean something.  Two of the interventions used
here actively destroy calibration:

  * class weighting and SMOTE/ADASYN change the effective prior, so the model
    outputs probabilities for a re-balanced population that does not exist;
  * threshold-moving is fine for labels but says nothing about probabilities.

So we measure calibration explicitly (Brier score + expected calibration error
+ reliability diagram) and then correct it with two standard post-hoc maps:

  * **Platt scaling** -- a 1-D logistic regression on the log-odds.  Two
    parameters, so it is stable on small calibration sets, but it can only apply
    a monotone sigmoid correction.
  * **Isotonic regression** -- a free monotone step function.  Strictly more
    flexible, and with ~36k calibration points here there is ample data for it,
    but it cannot extrapolate beyond the calibration range and can over-fit on
    sparse tails.

Both are fitted on the SELECT slice held out inside each training fold (the same
slice used for threshold selection), never on the evaluation fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import config


def _logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


class PlattScaler:
    """Sigmoid (Platt) calibration fitted on held-out log-odds."""

    def __init__(self) -> None:
        self.lr = LogisticRegression(C=1e10, solver="lbfgs", max_iter=1000)

    def fit(self, p: np.ndarray, y: np.ndarray) -> "PlattScaler":
        self.lr.fit(_logit(p).reshape(-1, 1), np.asarray(y))
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        return self.lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


class IsotonicScaler:
    """Isotonic calibration; clipped to [0, 1] and monotone by construction."""

    def __init__(self) -> None:
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    def fit(self, p: np.ndarray, y: np.ndarray) -> "IsotonicScaler":
        self.iso.fit(np.asarray(p, dtype=float), np.asarray(y, dtype=float))
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        return np.clip(self.iso.predict(np.asarray(p, dtype=float)), 0.0, 1.0)


def expected_calibration_error(y_true, y_prob, n_bins: int = 20, strategy: str = "quantile"):
    """ECE: mean |observed - predicted| across bins, weighted by bin size.

    Quantile bins by default: with 91% of predictions squeezed into the low-risk
    region, uniform-width bins leave most bins nearly empty and the resulting
    ECE is dominated by noise from a handful of points.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)

    if strategy == "quantile":
        edges = np.unique(np.quantile(y_prob, np.linspace(0, 1, n_bins + 1)))
    else:
        edges = np.linspace(0, 1, n_bins + 1)
    if len(edges) < 2:
        return 0.0
    idx = np.clip(np.digitize(y_prob, edges[1:-1], right=False), 0, len(edges) - 2)

    ece, n = 0.0, len(y_prob)
    for b in range(len(edges) - 1):
        m = idx == b
        if not m.any():
            continue
        ece += m.sum() / n * abs(y_true[m].mean() - y_prob[m].mean())
    return float(ece)


def reliability_points(y_true, y_prob, n_bins: int = 15):
    """(mean predicted, observed frequency, count) per quantile bin."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.unique(np.quantile(y_prob, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.digitize(y_prob, edges[1:-1], right=False), 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() < 10:
            continue
        rows.append(
            {"predicted": y_prob[m].mean(), "observed": y_true[m].mean(), "count": int(m.sum())}
        )
    return pd.DataFrame(rows)


def cross_validated_calibration(
    factory,
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = config.N_SPLITS,
    verbose: bool = True,
) -> dict:
    """Produce out-of-fold probabilities raw / Platt-scaled / isotonic.

    One pass of the same outer CV used for the main results, so the calibration
    numbers are directly comparable to the headline metrics.
    """
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y)).reset_index(drop=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)

    out = {k: np.zeros(len(y)) for k in ("raw", "platt", "isotonic")}

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_fit, X_cal, y_fit, y_cal = train_test_split(
            X_tr,
            y_tr,
            test_size=config.INNER_HOLDOUT_FRACTION,
            stratify=y_tr,
            random_state=config.RANDOM_STATE,
        )
        est = factory()
        est.fit(X_fit, y_fit)

        p_cal = est.predict_proba(X_cal)[:, 1]
        p_va = est.predict_proba(X.iloc[va_idx])[:, 1]

        out["raw"][va_idx] = p_va
        out["platt"][va_idx] = PlattScaler().fit(p_cal, y_cal).transform(p_va)
        out["isotonic"][va_idx] = IsotonicScaler().fit(p_cal, y_cal).transform(p_va)
        if verbose:
            print(f"    [calibration] fold {fold + 1}/{n_splits} done", flush=True)

    summary = pd.DataFrame(
        [
            {
                "variant": k,
                "brier": brier_score_loss(y, v),
                "ece": expected_calibration_error(y, v),
                "mean_predicted_risk": float(np.mean(v)),
            }
            for k, v in out.items()
        ]
    )
    summary["observed_prevalence"] = float(np.mean(y))
    return {"probabilities": out, "summary": summary, "y": np.asarray(y)}
