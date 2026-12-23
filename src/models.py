"""
Model zoo and imbalance-handling wrappers.

Two orthogonal choices are made explicit here, because in most tutorial
pipelines they are tangled together:

  * the *learner*  (Logistic Regression ... CatBoost, MLP, ensembles), and
  * the *imbalance strategy* ("none", "class_weight", "smote", "adasyn").

`build_estimator(name, params, imbalance)` returns an imbalanced-learn
``Pipeline``.  Using the imblearn pipeline rather than resampling the data up
front is not a stylistic preference: a resampler placed inside a pipeline is
applied to the *training* part of each CV fold only.  Resampling before
splitting copies synthetic points derived from a record into folds that also
contain the original record, which leaks and can inflate recall dramatically.

Scaling is likewise inside the pipeline, and only for the two learners that
need it (Logistic Regression, MLP).  Tree ensembles are invariant to monotone
feature transformations, so scaling them adds cost and nothing else.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    RandomForestClassifier,
    StackingClassifier,
    VotingClassifier,
)
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from . import config

# Learners for which we tune hyper-parameters and report full results.
BASE_MODELS = [
    "Logistic Regression",
    "Random Forest",
    "XGBoost",
    "LightGBM",
    "CatBoost",
    "MLP",
]

IMBALANCE_STRATEGIES = ["none", "class_weight", "smote", "adasyn"]

# Learners that are scale-sensitive and therefore get a StandardScaler step.
_NEEDS_SCALING = {"Logistic Regression", "MLP"}


# --------------------------------------------------------------------------
# Individual learner constructors
# --------------------------------------------------------------------------
def _logistic(params: dict, class_weight) -> Any:
    kw = dict(
        C=1.0,
        penalty="l2",
        solver="lbfgs",
        max_iter=2000,
        random_state=config.RANDOM_STATE,
        n_jobs=config.N_JOBS,
    )
    kw.update(params)
    kw["class_weight"] = class_weight
    if kw.get("penalty") == "l1":
        kw["solver"] = "liblinear"
        kw.pop("n_jobs", None)
    return LogisticRegression(**kw)


def _random_forest(params: dict, class_weight) -> Any:
    kw = dict(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=config.RANDOM_STATE,
        n_jobs=config.N_JOBS,
    )
    kw.update(params)
    kw["class_weight"] = "balanced_subsample" if class_weight == "balanced" else None
    return RandomForestClassifier(**kw)


def _xgboost(params: dict, class_weight, pos_weight: float) -> Any:
    from xgboost import XGBClassifier

    kw = dict(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1.0,
        reg_lambda=1.0,
        tree_method="hist",
        eval_metric="aucpr",
        random_state=config.RANDOM_STATE,
        n_jobs=config.N_JOBS,
    )
    kw.update(params)
    # XGBoost expresses class weighting through scale_pos_weight rather than a
    # class_weight argument; N_neg / N_pos is the standard "balanced" setting.
    kw["scale_pos_weight"] = pos_weight if class_weight == "balanced" else 1.0
    return XGBClassifier(**kw)


def _lightgbm(params: dict, class_weight) -> Any:
    from lightgbm import LGBMClassifier

    kw = dict(
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=config.RANDOM_STATE,
        n_jobs=config.N_JOBS,
        verbose=-1,
    )
    kw.update(params)
    kw["class_weight"] = "balanced" if class_weight == "balanced" else None
    return LGBMClassifier(**kw)


def _catboost(params: dict, class_weight) -> Any:
    from catboost import CatBoostClassifier

    kw = dict(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=3.0,
        random_seed=config.RANDOM_STATE,
        verbose=0,
        allow_writing_files=False,
        thread_count=-1,
    )
    kw.update(params)
    if class_weight == "balanced":
        kw["auto_class_weights"] = "Balanced"
    return CatBoostClassifier(**kw)


def _mlp(params: dict, class_weight) -> Any:
    # MLPClassifier has no class_weight / sample_weight support.  That is itself
    # a finding worth stating: the only way to rebalance an sklearn MLP is at the
    # data level (SMOTE/ADASYN) or at the decision threshold, which is one more
    # reason threshold-moving is evaluated as a first-class strategy below.
    kw = dict(
        hidden_layer_sizes=(64, 32),
        alpha=1e-4,
        learning_rate_init=1e-3,
        batch_size=1024,
        max_iter=60,
        early_stopping=True,
        n_iter_no_change=5,
        validation_fraction=0.1,
        random_state=config.RANDOM_STATE,
    )
    kw.update(params)
    return MLPClassifier(**kw)


def make_learner(name: str, params: dict | None, class_weight, pos_weight: float):
    """Return a bare (unpipelined) estimator for `name`."""
    params = dict(params or {})
    if name == "Logistic Regression":
        return _logistic(params, class_weight)
    if name == "Random Forest":
        return _random_forest(params, class_weight)
    if name == "XGBoost":
        return _xgboost(params, class_weight, pos_weight)
    if name == "LightGBM":
        return _lightgbm(params, class_weight)
    if name == "CatBoost":
        return _catboost(params, class_weight)
    if name == "MLP":
        return _mlp(params, class_weight)
    raise KeyError(f"Unknown model: {name!r}")


# --------------------------------------------------------------------------
# Pipeline assembly
# --------------------------------------------------------------------------
def _sampler(strategy: str):
    """Resampler for the training part of a fold, or None."""
    if strategy == "smote":
        # k_neighbors=5 is the SMOTE default; sampling_strategy=0.5 raises the
        # minority class to half the majority rather than to full parity.  Full
        # parity synthesises ~9x more minority points than actually exist, which
        # pushes the boundary into regions with no real support.
        return SMOTE(
            sampling_strategy=0.5,
            k_neighbors=5,
            random_state=config.RANDOM_STATE,
        )
    if strategy == "adasyn":
        # ADASYN concentrates synthetic points where the local neighbourhood is
        # dominated by the majority class, i.e. on the hard boundary cases.
        return ADASYN(
            sampling_strategy=0.5,
            n_neighbors=5,
            random_state=config.RANDOM_STATE,
        )
    return None


def build_estimator(
    name: str,
    params: dict | None = None,
    imbalance: str = "class_weight",
    pos_weight: float = 10.0,
):
    """Assemble the full pipeline: [scaler?] -> [resampler?] -> learner."""
    if imbalance not in IMBALANCE_STRATEGIES:
        raise ValueError(f"Unknown imbalance strategy {imbalance!r}")

    class_weight = "balanced" if imbalance == "class_weight" else None
    steps = []
    if name in _NEEDS_SCALING:
        steps.append(("scaler", StandardScaler()))
    sampler = _sampler(imbalance)
    if sampler is not None:
        steps.append(("resample", sampler))
    steps.append(("model", make_learner(name, params, class_weight, pos_weight)))
    return ImbPipeline(steps)


def build_dummy(strategy: str = "most_frequent"):
    """Majority-class baseline.

    Included in every results table on purpose.  At 9% prevalence a model that
    always predicts "no heart disease" scores 0.91 accuracy; without that number
    in view, a 0.75-accuracy model with 0.79 recall looks like a regression
    rather than a deliberate trade of specificity for sensitivity.
    """
    return DummyClassifier(strategy=strategy, random_state=config.RANDOM_STATE)


def build_age_only_baseline(column: str = "AgeCategory"):
    """Single-predictor clinical reference: logistic regression on age alone.

    A dummy classifier shows that accuracy is uninformative, but it does not
    answer the question a reviewer will actually ask -- does a 21-feature
    gradient-boosted ensemble beat the one variable every cardiovascular risk
    score already contains?  Age is by far the strongest single predictor of
    cardiovascular events, so this is the honest floor that any claim of
    "machine learning adds value here" has to clear.
    """
    return ImbPipeline(
        [
            ("select", ColumnTransformer([("age", "passthrough", [column])],
                                         remainder="drop")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                class_weight="balanced", max_iter=1000,
                random_state=config.RANDOM_STATE)),
        ]
    )


# Configurations reported in the original notebook 03, re-evaluated under the
# new protocol so the methodological upgrade can be read off the same table.
LEGACY_CONFIGS = {
    "Logistic Regression (notebook-03 config)": (
        "Logistic Regression",
        {"C": 1.0, "penalty": "l2"},
    ),
    "Random Forest (notebook-03 config)": (
        "Random Forest",
        {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 1,
         "max_features": "sqrt"},
    ),
}


def build_voting(members: list[tuple[str, Any]]):
    """Soft-voting ensemble: averages predicted probabilities.

    Soft voting is the right averaging rule here because every downstream
    quantity we care about (PR-AUC, Brier, the tuned threshold) is defined on
    probabilities, not on hard labels.
    """
    return VotingClassifier(estimators=members, voting="soft", n_jobs=1)


def build_stacking(members: list[tuple[str, Any]], cv: int = 3):
    """Stacking with a logistic meta-learner over out-of-fold probabilities.

    The meta-learner sees only predict_proba outputs, generated by internal
    `cv`-fold cross-validation so the meta-features are out-of-fold and the
    ensemble cannot simply echo an over-fit base learner.
    """
    meta = LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=config.RANDOM_STATE
    )
    return StackingClassifier(
        estimators=members,
        final_estimator=meta,
        stack_method="predict_proba",
        cv=cv,
        n_jobs=1,
        passthrough=False,
    )


def positive_weight(y) -> float:
    """N_negative / N_positive -- the 'balanced' scale_pos_weight for XGBoost."""
    y = np.asarray(y)
    pos = float((y == 1).sum())
    neg = float((y == 0).sum())
    return neg / max(pos, 1.0)
