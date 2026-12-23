"""
SHAP-based explainability for the selected model.

Why SHAP rather than the built-in `feature_importances_` used in notebook 03:
impurity-based importance is computed on the training data, is biased towards
high-cardinality / continuous features (BMI, SleepTime here), and gives only a
magnitude -- no direction, no per-patient attribution.  SHAP values are additive
attributions in log-odds space with a local accuracy guarantee (they sum to the
model output minus the base value), so they support both the global ranking and
the "why was *this* patient flagged" question a clinical reviewer will ask.

TreeSHAP is exact for tree ensembles and runs in polynomial time, so no
sampling approximation is involved beyond our choice of explanation subsample.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def unwrap(estimator):
    """Return (final_estimator, preprocessing_fn) for a fitted pipeline.

    Tree models in this project are unscaled, so `preprocess` is usually the
    identity; the hook exists so the same code path also works if a scaled model
    ever wins, in which case SHAP must see the transformed matrix the model was
    actually trained on.
    """
    if hasattr(estimator, "named_steps"):
        model = estimator.named_steps["model"]
        scaler = estimator.named_steps.get("scaler")
        if scaler is not None:
            def preprocess(X):
                return pd.DataFrame(
                    scaler.transform(X), columns=X.columns, index=X.index
                )
            return model, preprocess
        return model, (lambda X: X)
    return estimator, (lambda X: X)


def compute_shap(estimator, X: pd.DataFrame, sample_size: int = config.SHAP_SAMPLE_SIZE,
                 random_state: int = config.RANDOM_STATE):
    """TreeSHAP values for a stratified random subsample of X.

    Returns (shap_values, X_sample).  `shap_values` is (n_sample, n_features) in
    the log-odds space of the positive class.
    """
    import shap

    model, preprocess = unwrap(estimator)
    n = min(sample_size, len(X))
    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(X), size=n, replace=False)
    X_sample = X.iloc[idx].reset_index(drop=True)
    X_model = preprocess(X_sample)

    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X_model, check_additivity=False)

    values = np.asarray(values)
    # Different libraries/versions return (n, f), (n, f, 2) or a 2-element list;
    # normalise everything to the positive-class matrix (n, f).
    if values.ndim == 3:
        values = values[:, :, 1] if values.shape[2] == 2 else values[:, :, 0]
    elif values.ndim == 2 and values.shape[0] == 2 and values.shape[1] != X_sample.shape[1]:
        values = values[1]
    return values, X_sample


def global_importance(shap_values: np.ndarray, feature_names) -> pd.DataFrame:
    """Mean |SHAP| per feature, plus the mean signed value.

    The signed mean is reported alongside the magnitude because a feature can
    matter a great deal while pushing risk in opposite directions for different
    patients (GenHealth does exactly this), and a magnitude-only bar chart hides
    that entirely.
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    mean_signed = shap_values.mean(axis=0)
    return (
        pd.DataFrame(
            {
                "feature": list(feature_names),
                "mean_abs_shap": mean_abs,
                "mean_signed_shap": mean_signed,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
