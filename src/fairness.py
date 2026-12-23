"""
Subgroup (fairness) audit.

The quantity that matters clinically is the **false-negative rate**: the share of
people who actually have heart disease whom the model tells to go home.  A model
can have excellent aggregate recall and still miss a specific subgroup at twice
the average rate, and aggregate metrics are structurally incapable of showing
that -- the subgroup is small, so its errors are averaged away.

Definitions used (all conditional on the true label, i.e. error-rate parity /
"equalised odds" style measures rather than demographic parity):

    FNR_g = FN_g / (TP_g + FN_g)      = 1 - recall_g
    FPR_g = FP_g / (FP_g + TN_g)      = 1 - specificity_g
    PPV_g = TP_g / (TP_g + FP_g)      = precision_g
    selection rate_g = predicted-positive_g / n_g

Demographic parity is deliberately *not* the target: true prevalence genuinely
differs across the age strata here (2% under 30 vs 25% over 80), so equal
selection rates would be the wrong goal.  Equal *error* rates are the right one.

Every rate is reported with a Wilson 95% confidence interval, because subgroup
denominators differ by two orders of magnitude (5,192 American Indian/Alaskan
Native respondents vs 227,724 White) and an uncertainty-free subgroup table
invites over-reading of small-group noise.  A disparity is flagged only when the
subgroup FNR interval lies entirely above the overall FNR.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def wilson_interval(successes: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred to the normal (Wald) interval because subgroup FNRs sit near 0.2-0.4
    with small denominators, where Wald intervals are badly miscalibrated and can
    even leave [0, 1].
    """
    if n == 0:
        return (np.nan, np.nan)
    p = successes / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def subgroup_report(
    y_true,
    y_pred,
    y_prob,
    groups,
    group_name: str = "group",
    min_size: int = 100,
) -> pd.DataFrame:
    """Per-subgroup performance table with Wilson CIs on FNR and recall."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    groups = pd.Series(np.asarray(groups)).astype(str).to_numpy()

    overall_fn = int(((y_true == 1) & (y_pred == 0)).sum())
    overall_pos = int((y_true == 1).sum())
    overall_fnr = overall_fn / overall_pos if overall_pos else np.nan

    rows = []
    for g in pd.unique(groups):
        m = groups == g
        n = int(m.sum())
        if n < min_size:
            continue
        yt, yp, pp = y_true[m], y_pred[m], y_prob[m]

        tp = int(((yt == 1) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        tn = int(((yt == 0) & (yp == 0)).sum())
        pos = tp + fn

        recall = tp / pos if pos else np.nan
        fnr = fn / pos if pos else np.nan
        fnr_lo, fnr_hi = wilson_interval(fn, pos) if pos else (np.nan, np.nan)
        rec_lo, rec_hi = wilson_interval(tp, pos) if pos else (np.nan, np.nan)

        rows.append(
            {
                group_name: g,
                "n": n,
                "positives": pos,
                "prevalence": pos / n,
                "precision": tp / (tp + fp) if (tp + fp) else np.nan,
                "recall": recall,
                "recall_lo": rec_lo,
                "recall_hi": rec_hi,
                "FNR": fnr,
                "FNR_lo": fnr_lo,
                "FNR_hi": fnr_hi,
                "FPR": fp / (fp + tn) if (fp + tn) else np.nan,
                "selection_rate": (tp + fp) / n,
                "PR-AUC": average_precision_score(yt, pp) if 0 < pos < n else np.nan,
                "ROC-AUC": roc_auc_score(yt, pp) if 0 < pos < n else np.nan,
            }
        )

    df = pd.DataFrame(rows).sort_values("FNR", ascending=False).reset_index(drop=True)
    df["FNR_ratio_vs_overall"] = df["FNR"] / overall_fnr
    # Flagged = the subgroup FNR is worse than the population FNR with the whole
    # 95% interval above it, i.e. the gap is not explained by subgroup size.
    df["flagged"] = df["FNR_lo"] > overall_fnr
    df.attrs["overall_FNR"] = overall_fnr
    df.attrs["overall_recall"] = 1 - overall_fnr if overall_pos else np.nan
    return df


def disparity_summary(report: pd.DataFrame, group_name: str) -> dict:
    """Headline numbers: max/min FNR gap and which subgroups are flagged."""
    valid = report.dropna(subset=["FNR"])
    if valid.empty:
        return {}
    worst = valid.iloc[valid["FNR"].argmax()]
    best = valid.iloc[valid["FNR"].argmin()]
    return {
        "attribute": group_name,
        "overall_FNR": report.attrs.get("overall_FNR"),
        "worst_group": worst[group_name],
        "worst_FNR": float(worst["FNR"]),
        "best_group": best[group_name],
        "best_FNR": float(best["FNR"]),
        "absolute_gap": float(worst["FNR"] - best["FNR"]),
        "ratio": float(worst["FNR"] / best["FNR"]) if best["FNR"] else np.nan,
        "flagged_groups": list(valid.loc[valid["flagged"], group_name]),
    }


def group_threshold_equalisation(y_true, y_prob, groups, target_recall: float = 0.80):
    """Per-subgroup thresholds that would equalise recall at `target_recall`.

    This is a *diagnostic*, not a deployment recommendation: group-conditional
    thresholds equalise error rates but make the same predicted probability mean
    different things for different people, and in several jurisdictions using a
    protected attribute directly in the decision rule is not permissible.  We
    report it to quantify how far apart the groups are in threshold terms.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    groups = pd.Series(np.asarray(groups)).astype(str).to_numpy()

    rows = []
    for g in pd.unique(groups):
        m = (groups == g) & (y_true == 1)
        if m.sum() < 30:
            continue
        # threshold at the (1 - target_recall) quantile of positives' scores
        thr = float(np.quantile(y_prob[m], 1 - target_recall))
        rows.append({"group": g, f"threshold_for_recall_{target_recall:.2f}": thr,
                     "n_positives": int(m.sum())})
    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)
