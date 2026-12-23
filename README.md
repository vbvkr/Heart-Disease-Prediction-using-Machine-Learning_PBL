# Heart Disease Risk Prediction using Machine Learning

A research study on predicting heart disease from the CDC BRFSS *Personal Key Indicators of Heart Disease* dataset (301,717 respondents after deduplication, 9.0% prevalence). It covers model comparison, hyper-parameter tuning, explainability (SHAP), probability calibration and a subgroup fairness audit.

## Key Findings

- **Model choice matters little.** Eight model families reach almost the same score (PR-AUC 0.347–0.354). The differences between the top five are statistically detectable but have no practical effect.
- **Accuracy is misleading.** A majority-class dummy scores 0.910 accuracy, higher than every real model, so PR-AUC is the primary metric.
- **Class imbalance strategies barely matter.** Class weighting, SMOTE and ADASYN differ by less than 0.005 PR-AUC. Tuning the decision threshold matters far more.
- **Calibration:** the class-weighted model over-states risk about 3.9×. Platt scaling fixes this (ECE 0.265 → 0.002).
- **Fairness:** at a single global threshold the best model misses **70% of Asian and 63% of Hispanic** patients who have heart disease, against **46% of White** patients, and 96% of 25–29-year-olds against 29% of those aged 80+. Ranking quality (ROC-AUC) is similar across groups. The gap comes from applying one threshold to groups with different base rates.

## Results

Stratified 5-fold cross-validation on a held-out evaluation set (226,288 rows), mean ± SD.

| Model | PR-AUC | ROC-AUC | F1 | Recall | Precision |
|---|---|---|---|---|---|
| **CatBoost** | **0.354 ± 0.010** | 0.839 | 0.400 | 0.518 | 0.326 |
| Stacking Ensemble | 0.354 ± 0.011 | 0.839 | 0.401 | 0.523 | 0.325 |
| Soft-Voting Ensemble | 0.354 ± 0.010 | 0.839 | 0.399 | 0.515 | 0.325 |
| LightGBM | 0.354 ± 0.010 | 0.839 | 0.400 | 0.525 | 0.324 |
| XGBoost | 0.352 ± 0.010 | 0.838 | 0.400 | 0.520 | 0.325 |
| Logistic Regression | 0.348 ± 0.010 | 0.836 | 0.395 | 0.495 | 0.330 |
| MLP | 0.348 ± 0.011 | 0.836 | 0.395 | 0.501 | 0.327 |
| Random Forest | 0.347 ± 0.011 | 0.836 | 0.398 | 0.522 | 0.323 |
| Baseline (age only) | 0.183 ± 0.003 | 0.744 | 0.280 | 0.547 | 0.189 |
| Baseline (majority class) | 0.090 | 0.500 | 0.000 | 0.000 | 0.000 |

Top predictors (mean |SHAP|): **AgeCategory, GenHealth, Sex, Smoking, Diabetic**.

All tables are in [`results/tables/`](results/tables/) and all figures in [`results/figures/`](results/figures/).

## Methodology

- **Deduplication:** 18,078 exact duplicate rows are removed before splitting.
- **Leakage-free tuning:** a separate 25% tuning partition is used for the Optuna search and the imbalance study. Every reported number comes from the other 75%.
- **Threshold and calibrator** are fitted on a held-out slice inside each training fold.
- **Statistical tests:** McNemar (Holm-corrected), paired t-test and Wilcoxon.
- **Fairness audit:** false-negative rate by race, sex and age, with Wilson 95% confidence intervals.

## Project Structure

```
├── dataset/data.csv        # raw BRFSS extract
├── notebooks/              # 01 loading → 02 EDA → 03 training → 04 full study
├── src/                    # data, models, tuning, evaluation, calibration, SHAP, fairness
├── scripts/run_pipeline.py # end-to-end reproduction
├── results/                # tables, figures, summary.json
└── requirements.txt
```

## Reproducing

```bash
pip install -r requirements.txt
python scripts/run_pipeline.py          # full study (~20 min); add --quick for a smoke test
```

All randomness is seeded (`RANDOM_STATE = 42`) and the package versions are pinned.

## Limitations

- BRFSS is a cross-sectional, self-reported survey, so the results are associational, not causal. Some predictors (e.g. GenHealth, DiffWalking) may reflect existing disease.
- There are no clinical measurements (blood pressure, lipids, HbA1c), which likely explains the ~0.35 PR-AUC ceiling.
- The study uses a single dataset from one country and one year, with no external validation.

## Tech Stack

Python · scikit-learn · XGBoost · LightGBM · CatBoost · imbalanced-learn · Optuna · SHAP · pandas · matplotlib · seaborn
