"""
Central configuration for the heart-disease risk-prediction study.

Every experiment in this project imports its constants from here rather than
hard-coding them.  The motivation is reproducibility: a single seed and a
single set of protocol constants means the whole study can be re-derived from
raw data by running `scripts/run_pipeline.py`, and a reviewer can see the
entire experimental protocol on one screen.
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "dataset"
RAW_DATA = DATA_DIR / "data.csv"
PROCESSED_DATA = DATA_DIR / "data_processed.csv"

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURE_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
MODEL_DIR = RESULTS_DIR / "models"

for _d in (RESULTS_DIR, FIGURE_DIR, TABLE_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
# One seed, used for: the tuning/evaluation partition, every CV splitter, every
# estimator that exposes a random_state, every resampler, and Optuna's sampler.
RANDOM_STATE = 42

# --------------------------------------------------------------------------
# Evaluation protocol
# --------------------------------------------------------------------------
# 5-fold stratified CV.  Stratification is essential at ~9% prevalence: with
# unstratified folds the positive count per fold varies enough to add variance
# that has nothing to do with the model.  5 folds rather than 10 is a compute
# compromise -- at n ~= 300k the fold-to-fold standard error is already small
# (see the reported std columns), so the extra 5 folds buy little precision at
# double the cost.
N_SPLITS = 5

# Fraction of the data reserved *exclusively* for hyper-parameter search.
# Nested CV is the textbook answer to tuning leakage, but at n ~= 300k with
# seven model families and Optuna it is computationally out of reach.  A
# disjoint tuning partition gives the same guarantee -- no observation used to
# choose a hyper-parameter is ever used to report a score -- at 1/k the cost.
TUNE_FRACTION = 0.25

# Inside each outer training fold we hold out a slice that the model never sees
# during fitting.  It is used for two things that must not touch the evaluation
# fold: (a) choosing the operating threshold from the PR curve, and
# (b) fitting the probability calibrator.  Selecting a threshold on in-sample
# training predictions is optimistically biased; this split removes that bias.
INNER_HOLDOUT_FRACTION = 0.20

# Primary metric for model selection and for Optuna.  Average precision (PR-AUC)
# is preferred to ROC-AUC here because ROC-AUC is dominated by the 91% negative
# class and stays high even when the positive-class ranking is poor.
PRIMARY_METRIC = "pr_auc"

# --------------------------------------------------------------------------
# Optuna budget (per model family), on the tuning partition only.
# --------------------------------------------------------------------------
N_TRIALS = {
    "Logistic Regression": 20,
    "Random Forest": 20,
    "XGBoost": 30,
    "LightGBM": 30,
    "CatBoost": 20,
    "MLP": 12,
}
TUNE_CV_FOLDS = 3          # inner CV used by the Optuna objective
OPTUNA_TIMEOUT = 1200      # per-model wall-clock cap (seconds), safety valve

# --------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------
N_JOBS = -1
SHAP_SAMPLE_SIZE = 20_000   # rows sampled for SHAP; plots are stable well below this
FIG_DPI = 200
