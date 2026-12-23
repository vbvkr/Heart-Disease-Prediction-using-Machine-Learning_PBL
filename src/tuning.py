"""
Optuna hyper-parameter search.

Leakage control
---------------
The whole search runs on a *disjoint tuning partition* `D_tune` (25% of the
deduplicated data, stratified).  The reported cross-validated results come from
`D_eval` (the other 75%), which no Optuna trial ever touches.  This gives the
same no-leakage guarantee as nested cross-validation at a fraction of the cost:
nested CV with K_outer=5, K_inner=3 and ~30 trials would require ~450 fits per
model family on 240k rows, which is not tractable here, whereas the partition
scheme needs ~90 fits per family on 75k rows.

The price is statistical efficiency: hyper-parameters are chosen on a quarter of
the data and may be mildly conservative for the final 75% fits (boosting models
generally want *more* capacity as n grows, so if anything we under-fit).  That
direction of bias is the safe one for a claim of the form "model A beats model
B", since it applies to every model equally.

Objective
---------
Average precision (PR-AUC), 3-fold stratified CV inside `D_tune`.  PR-AUC rather
than ROC-AUC because at 9% prevalence ROC-AUC is dominated by the ease of
ranking the majority class and barely moves between mediocre and good models.
Threshold-dependent objectives (F1, accuracy) are avoided at the tuning stage so
that hyper-parameter search and operating-point selection stay separable.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from . import config, models

optuna.logging.set_verbosity(optuna.logging.WARNING)


# --------------------------------------------------------------------------
# Search spaces.  Kept in one place so the notebook and the paper can print
# them verbatim -- an unlogged search space is an unreproducible experiment.
# --------------------------------------------------------------------------
SEARCH_SPACE_DESCRIPTION = {
    "Logistic Regression": {
        "C": "log-uniform [1e-3, 1e2]",
        "penalty": "{l2, l1}",
    },
    "Random Forest": {
        "n_estimators": "int [200, 600] step 100",
        "max_depth": "int [6, 24]",
        "min_samples_leaf": "int [1, 50] (log)",
        "max_features": "{sqrt, log2, 0.5}",
    },
    "XGBoost": {
        "n_estimators": "int [200, 800] step 100",
        "learning_rate": "log-uniform [0.01, 0.3]",
        "max_depth": "int [3, 10]",
        "subsample": "uniform [0.6, 1.0]",
        "colsample_bytree": "uniform [0.6, 1.0]",
        "min_child_weight": "log-uniform [1, 50]",
        "reg_lambda": "log-uniform [1e-2, 50]",
        "gamma": "uniform [0, 5]",
    },
    "LightGBM": {
        "n_estimators": "int [200, 900] step 100",
        "learning_rate": "log-uniform [0.01, 0.3]",
        "num_leaves": "int [15, 255] (log)",
        "min_child_samples": "int [10, 300] (log)",
        "subsample": "uniform [0.6, 1.0]",
        "colsample_bytree": "uniform [0.6, 1.0]",
        "reg_lambda": "log-uniform [1e-2, 50]",
    },
    "CatBoost": {
        "iterations": "int [300, 900] step 100",
        "learning_rate": "log-uniform [0.02, 0.3]",
        "depth": "int [4, 8]",
        "l2_leaf_reg": "log-uniform [1, 30]",
    },
    "MLP": {
        "hidden_layer_sizes": "{(32,), (64,), (64,32), (128,64), (128,64,32)}",
        "alpha": "log-uniform [1e-6, 1e-1]",
        "learning_rate_init": "log-uniform [1e-4, 1e-2]",
    },
}


def _suggest(trial: optuna.Trial, name: str) -> dict[str, Any]:
    if name == "Logistic Regression":
        return {
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
            "penalty": trial.suggest_categorical("penalty", ["l2", "l1"]),
        }
    if name == "Random Forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 600, step=100),
            "max_depth": trial.suggest_int("max_depth", 6, 24),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50, log=True),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
        }
    if name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 800, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 50.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        }
    if name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 900, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 300, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 50.0, log=True),
        }
    if name == "CatBoost":
        return {
            "iterations": trial.suggest_int("iterations", 300, 900, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
        }
    if name == "MLP":
        arch = trial.suggest_categorical(
            "architecture", ["32", "64", "64-32", "128-64", "128-64-32"]
        )
        return {
            "hidden_layer_sizes": tuple(int(x) for x in arch.split("-")),
            "alpha": trial.suggest_float("alpha", 1e-6, 1e-1, log=True),
            "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
        }
    raise KeyError(name)


def tune_model(
    name: str,
    X_tune: pd.DataFrame,
    y_tune: pd.Series,
    imbalance: str,
    n_trials: int | None = None,
    cv_folds: int = config.TUNE_CV_FOLDS,
    timeout: int | None = config.OPTUNA_TIMEOUT,
    verbose: bool = True,
) -> dict:
    """Run the Optuna study for one model family; return best params + history."""
    n_trials = n_trials or config.N_TRIALS.get(name, 20)
    pos_w = models.positive_weight(y_tune)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=config.RANDOM_STATE)

    def objective(trial: optuna.Trial) -> float:
        params = _suggest(trial, name)
        est = models.build_estimator(name, params, imbalance=imbalance, pos_weight=pos_w)
        scores = cross_val_score(
            est, X_tune, y_tune, scoring="average_precision", cv=cv, n_jobs=1
        )
        return float(np.mean(scores))

    sampler = optuna.samplers.TPESampler(seed=config.RANDOM_STATE)
    study = optuna.create_study(direction="maximize", sampler=sampler, study_name=name)
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)

    best = dict(study.best_params)
    if name == "MLP":
        arch = best.pop("architecture")
        best["hidden_layer_sizes"] = tuple(int(x) for x in arch.split("-"))

    if verbose:
        print(
            f"  [tune] {name}: best PR-AUC={study.best_value:.4f} "
            f"after {len(study.trials)} trials -> {best}",
            flush=True,
        )

    return {
        "model": name,
        "best_params": best,
        "best_value": float(study.best_value),
        "n_trials": len(study.trials),
        "search_space": SEARCH_SPACE_DESCRIPTION[name],
        "history": [
            {"trial": t.number, "value": t.value, "params": t.params}
            for t in study.trials
            if t.value is not None
        ],
    }


def save_studies(studies: dict[str, dict], path) -> None:
    """Persist search spaces, best parameters and full trial history as JSON."""
    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, tuple):
            return list(o)
        return str(o)

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(studies, fh, indent=2, default=_default)
