"""
Evaluation protocol: stratified K-fold CV, threshold selection, aggregation,
and paired significance testing.

Protocol (identical for every model, including the baselines):

    for each of the K stratified outer folds:
        1. split the training part into FIT (80%) and SELECT (20%), stratified
        2. fit the pipeline on FIT only
        3. choose the operating threshold on SELECT by maximising F1 along the
           precision-recall curve
        4. score the untouched validation fold at that threshold

Why step 1-3 rather than choosing the threshold on the training predictions:
a threshold picked on data the model was fitted on is chosen against in-sample
probabilities, which are systematically sharper than out-of-sample ones.  The
resulting threshold is biased and the reported F1 inherits that bias.  The
SELECT slice costs 16% of the data and removes the bias entirely.  The same
slice is later reused to fit the probability calibrator (see `calibrate.py`),
for the same reason.

Threshold-free metrics (PR-AUC, ROC-AUC, Brier) are unaffected by step 3 and
are reported alongside, so the reader can separate "how well does the model
rank patients" from "where did we put the cut-off".
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import config

METRIC_ORDER = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "specificity",
    "pr_auc",
    "roc_auc",
    "brier",
    "threshold",
]


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def compute_metrics(y_true, y_prob, threshold: float) -> dict[str, float]:
    """All reported metrics for one (y_true, y_prob, threshold) triple."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        # average_precision_score is the step-wise (non-interpolated) PR-AUC and
        # is the appropriate estimator here; the trapezoidal `auc(recall, precision)`
        # is optimistically biased on imbalanced data.
        "pr_auc": average_precision_score(y_true, y_prob),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "brier": brier_score_loss(y_true, y_prob),
        "threshold": float(threshold),
    }


def select_threshold(y_true, y_prob, objective: str = "f1", beta: float = 1.0) -> float:
    """Pick the operating point from the precision-recall curve.

    `objective='f1'`  -> maximise F1 (balanced view of the minority class)
    `objective='fbeta'` with beta=2 -> weight recall 2x precision, which is the
    defensible choice for a screening tool where a missed case costs far more
    than a false alarm.  We report F1-selected thresholds in the main table and
    use F2 in the sensitivity analysis so the cost asymmetry is explicit rather
    than smuggled in.
    """
    y_prob = np.asarray(y_prob, dtype=float)
    # A constant predictor (the majority-class baseline) has no PR curve to
    # optimise over; anything but the default cut-off would silently turn it
    # into a "predict everyone positive" rule and report recall = 1.0.
    if np.unique(y_prob).size < 2:
        return 0.5

    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns len(thresholds) == len(precision) - 1
    precision, recall = precision[:-1], recall[:-1]
    if objective == "fbeta":
        b2 = beta**2
        denom = (b2 * precision) + recall
        score = np.where(denom > 0, (1 + b2) * precision * recall / np.maximum(denom, 1e-12), 0.0)
    else:
        denom = precision + recall
        score = np.where(denom > 0, 2 * precision * recall / np.maximum(denom, 1e-12), 0.0)
    if len(thresholds) == 0:
        return 0.5
    return float(thresholds[int(np.argmax(score))])


# --------------------------------------------------------------------------
# Cross-validation
# --------------------------------------------------------------------------
@dataclass
class CVResult:
    """Everything one model produced across the K folds."""

    name: str
    fold_metrics: pd.DataFrame                  # K rows x metrics (tuned threshold)
    fold_metrics_at_half: pd.DataFrame          # K rows x metrics (threshold 0.5)
    oof_prob: np.ndarray                        # out-of-fold P(y=1), aligned to y
    oof_pred: np.ndarray                        # OOF labels at the fold threshold
    oof_fold: np.ndarray                        # fold index of each observation
    fit_seconds: float
    extra: dict = field(default_factory=dict)

    def summary(self) -> pd.Series:
        """mean +/- std over folds, formatted for the results table."""
        out = {}
        for m in METRIC_ORDER:
            out[m] = f"{self.fold_metrics[m].mean():.4f} ± {self.fold_metrics[m].std(ddof=1):.4f}"
        out["fit_time_s"] = f"{self.fit_seconds:.1f}"
        return pd.Series(out, name=self.name)

    def mean_metrics(self) -> pd.Series:
        return self.fold_metrics[METRIC_ORDER].mean().rename(self.name)


def cross_validate_model(
    name: str,
    factory: Callable[[], object],
    X: pd.DataFrame,
    y: pd.Series,
    n_splits: int = config.N_SPLITS,
    threshold_objective: str = "f1",
    verbose: bool = True,
) -> CVResult:
    """Run the protocol described in the module docstring for one model."""
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y)).reset_index(drop=True)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=config.RANDOM_STATE)
    rows, rows_half = [], []
    oof_prob = np.zeros(len(y), dtype=float)
    oof_pred = np.zeros(len(y), dtype=int)
    oof_fold = np.full(len(y), -1, dtype=int)
    t0 = time.perf_counter()

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X.iloc[tr_idx], y.iloc[tr_idx]
        X_va, y_va = X.iloc[va_idx], y.iloc[va_idx]

        # FIT / SELECT split inside the training fold (see module docstring).
        X_fit, X_sel, y_fit, y_sel = train_test_split(
            X_tr,
            y_tr,
            test_size=config.INNER_HOLDOUT_FRACTION,
            stratify=y_tr,
            random_state=config.RANDOM_STATE,
        )

        est = factory()
        est.fit(X_fit, y_fit)

        p_sel = est.predict_proba(X_sel)[:, 1]
        thr = select_threshold(y_sel, p_sel, objective=threshold_objective)

        p_va = est.predict_proba(X_va)[:, 1]
        rows.append(compute_metrics(y_va, p_va, thr))
        rows_half.append(compute_metrics(y_va, p_va, 0.5))

        oof_prob[va_idx] = p_va
        oof_pred[va_idx] = (p_va >= thr).astype(int)
        oof_fold[va_idx] = fold

        if verbose:
            print(
                f"    [{name}] fold {fold + 1}/{n_splits} "
                f"PR-AUC={rows[-1]['pr_auc']:.4f} F1={rows[-1]['f1']:.4f} "
                f"recall={rows[-1]['recall']:.4f} thr={thr:.3f}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    return CVResult(
        name=name,
        fold_metrics=pd.DataFrame(rows),
        fold_metrics_at_half=pd.DataFrame(rows_half),
        oof_prob=oof_prob,
        oof_pred=oof_pred,
        oof_fold=oof_fold,
        fit_seconds=elapsed,
    )


def results_table(results: list[CVResult]) -> pd.DataFrame:
    """model x metric table of 'mean ± std' strings, sorted by mean PR-AUC."""
    table = pd.DataFrame([r.summary() for r in results])
    order = np.argsort([-r.fold_metrics["pr_auc"].mean() for r in results])
    return table.iloc[order]


def numeric_table(results: list[CVResult], stat: str = "mean") -> pd.DataFrame:
    """Same table, numeric, for plotting / sorting."""
    if stat == "mean":
        frame = pd.DataFrame([r.fold_metrics[METRIC_ORDER].mean().rename(r.name) for r in results])
    else:
        frame = pd.DataFrame(
            [r.fold_metrics[METRIC_ORDER].std(ddof=1).rename(r.name) for r in results]
        )
    return frame.sort_values("pr_auc", ascending=False)


# --------------------------------------------------------------------------
# Paired significance testing
# --------------------------------------------------------------------------
def mcnemar_test(y_true, pred_a, pred_b, exact_threshold: int = 25) -> dict:
    """McNemar test on the paired errors of two classifiers.

    The two models are evaluated on exactly the same observations (the pooled
    out-of-fold predictions), so the samples are paired and an unpaired test
    would badly understate the evidence.  McNemar looks only at the discordant
    cells: n01 = A wrong / B right, n10 = A right / B wrong.

    With n01 + n10 small we use the exact binomial test; otherwise the
    chi-square approximation with Edwards continuity correction.
    """
    y_true = np.asarray(y_true)
    a_correct = np.asarray(pred_a) == y_true
    b_correct = np.asarray(pred_b) == y_true

    n01 = int(np.sum(~a_correct & b_correct))   # only B correct
    n10 = int(np.sum(a_correct & ~b_correct))   # only A correct
    n = n01 + n10

    if n == 0:
        return {"n01": n01, "n10": n10, "statistic": 0.0, "p_value": 1.0, "test": "degenerate"}

    if n < exact_threshold:
        p = float(stats.binomtest(min(n01, n10), n=n, p=0.5).pvalue)
        return {"n01": n01, "n10": n10, "statistic": float(min(n01, n10)), "p_value": p,
                "test": "exact binomial"}

    stat = (abs(n01 - n10) - 1.0) ** 2 / n
    p = float(stats.chi2.sf(stat, df=1))
    return {"n01": n01, "n10": n10, "statistic": float(stat), "p_value": p,
            "test": "chi2 (continuity corrected)"}


def paired_fold_test(scores_a: np.ndarray, scores_b: np.ndarray, metric: str = "pr_auc") -> dict:
    """Paired t-test and Wilcoxon signed-rank across the K folds.

    Caveat stated in the write-up: CV fold scores are not independent (training
    sets overlap by (K-2)/(K-1)), so the paired t-test over folds is known to be
    liberal -- it under-estimates the variance and over-rejects.  We therefore
    treat McNemar on the pooled out-of-fold predictions as the primary test and
    the fold-level tests as a secondary, directional check.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    diff = a - b
    t_stat, t_p = stats.ttest_rel(a, b)
    if np.allclose(diff, 0):
        w_stat, w_p = 0.0, 1.0
    else:
        w = stats.wilcoxon(a, b, zero_method="zsplit")
        w_stat, w_p = float(w.statistic), float(w.pvalue)
    return {
        "metric": metric,
        "mean_diff": float(diff.mean()),
        "t_statistic": float(t_stat),
        "t_p_value": float(t_p),
        "wilcoxon_statistic": w_stat,
        "wilcoxon_p_value": w_p,
    }


def pairwise_comparisons(y_true, results: list[CVResult], top_k: int = 3) -> pd.DataFrame:
    """Compare the top-`top_k` models (by mean PR-AUC) against each other."""
    ranked = sorted(results, key=lambda r: -r.fold_metrics["pr_auc"].mean())[:top_k]
    rows = []
    for i in range(len(ranked)):
        for j in range(i + 1, len(ranked)):
            a, b = ranked[i], ranked[j]
            mc = mcnemar_test(y_true, a.oof_pred, b.oof_pred)
            ft = paired_fold_test(a.fold_metrics["pr_auc"], b.fold_metrics["pr_auc"])
            rows.append(
                {
                    "model_A": a.name,
                    "model_B": b.name,
                    "PR-AUC A": a.fold_metrics["pr_auc"].mean(),
                    "PR-AUC B": b.fold_metrics["pr_auc"].mean(),
                    "mean diff (A-B)": ft["mean_diff"],
                    "McNemar n01": mc["n01"],
                    "McNemar n10": mc["n10"],
                    "McNemar stat": mc["statistic"],
                    "McNemar p": mc["p_value"],
                    "paired t p": ft["t_p_value"],
                    "Wilcoxon p": ft["wilcoxon_p_value"],
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        # Holm-Bonferroni over the family of McNemar tests.
        df = _holm(df, "McNemar p", "McNemar p (Holm)")
    return df


def _holm(df: pd.DataFrame, col: str, out_col: str) -> pd.DataFrame:
    """Holm-Bonferroni step-down adjustment of a column of p-values."""
    p = df[col].to_numpy(dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(running, 1.0)
    df = df.copy()
    df[out_col] = adj
    return df
