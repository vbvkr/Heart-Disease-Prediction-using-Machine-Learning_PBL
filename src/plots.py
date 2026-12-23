"""
Figure generation.

All figures share one style so the set reads as a single piece of work, and
every figure is written to `results/figures/` at publication DPI.  Colours come
from a colour-blind-safe qualitative palette (Okabe-Ito), which matters here
because several plots overlay six or seven model curves.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # headless: figures are written to disk, never shown

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from . import calibrate, config

# Okabe-Ito, colour-blind safe
PALETTE = [
    "#0072B2", "#D55E00", "#009E73", "#CC79A7",
    "#E69F00", "#56B4E9", "#F0E442", "#666666",
]

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": config.FIG_DPI,
        "savefig.bbox": "tight",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "-",
        "legend.frameon": False,
        "figure.facecolor": "white",
    }
)


def _save(fig, name: str) -> str:
    path = config.FIGURE_DIR / name
    fig.savefig(path)
    plt.close(fig)
    print(f"    figure -> {path.relative_to(config.PROJECT_ROOT)}", flush=True)
    return str(path)


# --------------------------------------------------------------------------
# Model comparison
# --------------------------------------------------------------------------
def plot_pr_curves(y_true, prob_by_model: dict[str, np.ndarray], prevalence: float,
                   name: str = "pr_curves.png"):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for i, (label, p) in enumerate(prob_by_model.items()):
        precision, recall, _ = precision_recall_curve(y_true, p)
        ax.plot(recall, precision, color=PALETTE[i % len(PALETTE)], lw=1.6, label=label)
    ax.axhline(prevalence, ls="--", c="grey", lw=1,
               label=f"No-skill baseline ({prevalence:.3f})")
    ax.set_xlabel("Recall (sensitivity)")
    ax.set_ylabel("Precision (PPV)")
    ax.set_title("Precision-recall curves (pooled out-of-fold predictions)")
    ax.set_ylim(0, 0.65)
    ax.legend(fontsize=8, loc="upper right")
    return _save(fig, name)


def plot_roc_curves(y_true, prob_by_model: dict[str, np.ndarray], name: str = "roc_curves.png"):
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for i, (label, p) in enumerate(prob_by_model.items()):
        fpr, tpr, _ = roc_curve(y_true, p)
        ax.plot(fpr, tpr, color=PALETTE[i % len(PALETTE)], lw=1.6, label=label)
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1, label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves (pooled out-of-fold predictions)")
    ax.legend(fontsize=8, loc="lower right")
    return _save(fig, name)


def plot_metric_comparison(numeric: pd.DataFrame, std: pd.DataFrame,
                           metrics=("pr_auc", "roc_auc", "recall", "f1"),
                           name: str = "model_comparison.png"):
    """Grouped bars with CV standard-deviation error bars."""
    models_ = list(numeric.index)
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4.6), sharey=False)
    for ax, metric in zip(np.atleast_1d(axes), metrics):
        vals = numeric[metric].to_numpy()
        errs = std[metric].reindex(numeric.index).to_numpy()
        ax.barh(range(len(models_)), vals, xerr=errs, color=PALETTE[0], alpha=0.85,
                error_kw=dict(ecolor="#333333", lw=1, capsize=3))
        ax.set_yticks(range(len(models_)))
        ax.set_yticklabels(models_, fontsize=8)
        ax.invert_yaxis()
        ax.set_title(metric.replace("_", "-").upper())
        ax.set_xlim(0, max(1.0, float(np.nanmax(vals)) * 1.15))
    fig.suptitle("Cross-validated performance (mean ± SD over 5 folds)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    return _save(fig, name)


def plot_imbalance_study(df: pd.DataFrame, name: str = "imbalance_strategies.png"):
    """PR-AUC and F1 by (learner, imbalance strategy, threshold rule)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, metric, title in zip(
        axes, ["pr_auc", "f1"], ["PR-AUC (threshold-free)", "F1 at the chosen threshold"]
    ):
        pivot = df.pivot_table(index="strategy", columns=["learner", "threshold_rule"],
                               values=metric)
        pivot.plot(kind="bar", ax=ax, color=PALETTE[: pivot.shape[1]], width=0.8, legend=False)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.set_ylabel(metric)
        ax.tick_params(axis="x", rotation=0)
    handles, labels = axes[0].get_legend_handles_labels()
    labels = [l.strip("()").replace("'", "").replace(", ", " / ") for l in labels]
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=8,
               bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    return _save(fig, name)


# --------------------------------------------------------------------------
# Threshold analysis
# --------------------------------------------------------------------------
def plot_threshold_analysis(y_true, y_prob, chosen_threshold: float,
                            name: str = "threshold_analysis.png"):
    """Precision / recall / F1 as a function of the cut-off."""
    precision, recall, thr = precision_recall_curve(y_true, y_prob)
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.where((precision + recall) > 0, 2 * precision * recall / (precision + recall), 0)

    fig, ax = plt.subplots(figsize=(7, 4.6))
    ax.plot(thr, precision, color=PALETTE[0], label="Precision (PPV)")
    ax.plot(thr, recall, color=PALETTE[1], label="Recall (sensitivity)")
    ax.plot(thr, f1, color=PALETTE[2], label="F1")
    ax.axvline(0.5, ls=":", c="grey", lw=1.2, label="Default cut-off (0.50)")
    ax.axvline(chosen_threshold, ls="--", c="#333333", lw=1.4,
               label=f"Selected cut-off ({chosen_threshold:.3f})")
    ax.set_xlabel("Decision threshold on P(heart disease)")
    ax.set_ylabel("Score")
    ax.set_xlim(0, 1)
    ax.set_title("Operating-point selection")
    ax.legend(fontsize=8)
    return _save(fig, name)


# --------------------------------------------------------------------------
# Calibration
# --------------------------------------------------------------------------
def plot_calibration(y_true, prob_variants: dict[str, np.ndarray], summary: pd.DataFrame,
                     name: str = "calibration.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5),
                             gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axes[0]
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1, label="Perfect calibration")
    for i, (label, p) in enumerate(prob_variants.items()):
        pts = calibrate.reliability_points(y_true, p, n_bins=15)
        brier = float(summary.loc[summary["variant"] == label, "brier"].iloc[0])
        ece = float(summary.loc[summary["variant"] == label, "ece"].iloc[0])
        ax.plot(pts["predicted"], pts["observed"], "o-", color=PALETTE[i], lw=1.6, ms=4,
                label=f"{label} (Brier={brier:.4f}, ECE={ece:.4f})")
    hi = max(0.35, float(max(np.quantile(p, 0.999) for p in prob_variants.values())))
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_title("Reliability diagram (quantile bins)")
    ax.legend(fontsize=8, loc="upper left")

    ax2 = axes[1]
    for i, (label, p) in enumerate(prob_variants.items()):
        ax2.hist(p, bins=60, histtype="step", lw=1.5, color=PALETTE[i], label=label)
    ax2.set_yscale("log")
    ax2.set_xlabel("Predicted probability")
    ax2.set_ylabel("Count (log scale)")
    ax2.set_title("Predicted-risk distribution")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, name)


# --------------------------------------------------------------------------
# Fairness
# --------------------------------------------------------------------------
def plot_subgroup_fnr(report: pd.DataFrame, group_col: str, title: str, name: str):
    """FNR per subgroup with Wilson 95% CIs and the population FNR as reference."""
    df = report.dropna(subset=["FNR"]).copy()
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(df) + 2.4))
    ypos = np.arange(len(df))
    # clip at 0: a Wilson bound can land a float-epsilon on the wrong side of the
    # point estimate when the rate is exactly 0 or 1, which matplotlib rejects.
    err = np.clip(
        np.vstack([df["FNR"] - df["FNR_lo"], df["FNR_hi"] - df["FNR"]]), 0.0, None
    )
    colors = [PALETTE[1] if f else PALETTE[0] for f in df["flagged"]]
    ax.barh(ypos, df["FNR"], xerr=err, color=colors, alpha=0.9,
            error_kw=dict(ecolor="#333333", lw=1, capsize=3))
    ax.axvline(report.attrs.get("overall_FNR", np.nan), ls="--", c="#333333", lw=1.3,
               label=f"Overall FNR = {report.attrs.get('overall_FNR', float('nan')):.3f}")
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{g}  (n={n:,})" for g, n in zip(df[group_col], df["n"])], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("False-negative rate (missed cases / true cases)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    return _save(fig, name)


def plot_subgroup_grid(report: pd.DataFrame, group_col: str, name: str):
    """Recall / precision / prevalence / selection-rate small multiples."""
    df = report.dropna(subset=["FNR"]).copy().sort_values("recall")
    fig, axes = plt.subplots(1, 4, figsize=(15, 0.42 * len(df) + 2.6), sharey=True)
    for ax, col, title in zip(
        axes,
        ["recall", "precision", "prevalence", "selection_rate"],
        ["Recall (sensitivity)", "Precision (PPV)", "True prevalence", "Selection rate"],
    ):
        ax.barh(np.arange(len(df)), df[col], color=PALETTE[0], alpha=0.85)
        ax.set_title(title, fontsize=11)
        ax.set_xlim(0, max(0.05, float(df[col].max()) * 1.2))
    axes[0].set_yticks(np.arange(len(df)))
    axes[0].set_yticklabels(df[group_col], fontsize=9)
    fig.tight_layout()
    return _save(fig, name)


# --------------------------------------------------------------------------
# SHAP
# --------------------------------------------------------------------------
def plot_shap_summary(shap_values, X_sample, name: str = "shap_summary.png",
                      max_display: int = 15):
    import shap

    fig = plt.figure(figsize=(8, 7))
    shap.summary_plot(shap_values, X_sample, max_display=max_display, show=False,
                      plot_size=None)
    plt.title("SHAP summary: per-patient feature attributions (log-odds)",
              fontsize=12, fontweight="bold")
    plt.tight_layout()
    return _save(fig, name)


def plot_shap_bar(importance: pd.DataFrame, name: str = "shap_global_importance.png",
                  top_n: int = 15):
    df = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.38 * len(df) + 1.6))
    colors = [PALETTE[1] if s > 0 else PALETTE[0] for s in df["mean_signed_shap"]]
    ax.barh(np.arange(len(df)), df["mean_abs_shap"], color=colors, alpha=0.9)
    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df["feature"], fontsize=9)
    ax.set_xlabel("Mean |SHAP value| (log-odds)")
    ax.set_title("Global feature importance\n(orange = raises risk on average, blue = lowers)")
    return _save(fig, name)


def plot_shap_dependence(shap_values, X_sample, features, name: str = "shap_dependence.png"):
    import shap

    n = len(features)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.0))
    for ax, feat in zip(np.atleast_1d(axes), features):
        shap.dependence_plot(
            feat, shap_values, X_sample, ax=ax, show=False, interaction_index=None,
            dot_size=6, alpha=0.35, color=PALETTE[0],
        )
        ax.set_title(feat, fontsize=11, fontweight="bold")
        ax.set_ylabel("SHAP value (log-odds)")
    fig.suptitle("SHAP dependence: how each top feature moves predicted risk",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    return _save(fig, name)


def plot_class_balance(y, name: str = "class_balance.png"):
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = pd.Series(y).value_counts().sort_index()
    ax.bar(["No heart disease", "Heart disease"], counts.to_numpy(),
           color=[PALETTE[0], PALETTE[1]], alpha=0.9)
    total = counts.sum()
    for i, v in enumerate(counts.to_numpy()):
        ax.text(i, v, f"{v:,}\n({v / total:.1%})", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Records")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_title("Class distribution after deduplication")
    return _save(fig, name)
