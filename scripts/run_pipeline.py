"""
End-to-end reproduction of every reported result.

    python scripts/run_pipeline.py            # full study
    python scripts/run_pipeline.py --quick    # 15% subsample, tiny Optuna budget

Running this file from raw `dataset/data.csv` regenerates, in order:

    Stage 0  data load, deduplication, tune/eval partition
    Stage A  imbalance-strategy comparison           -> table + figure
    Stage B  Optuna hyper-parameter search           -> optuna_studies.json
    Stage C  stratified 5-fold CV of the full suite  -> main results table
    Stage D  paired significance tests (McNemar etc.)-> significance table
    Stage E  probability calibration                 -> calibration table + figure
    Stage F  SHAP explainability                     -> importance table + figures
    Stage G  subgroup fairness audit                 -> fairness tables + figures
    Stage H  final deployable artefact               -> results/models/

Everything is seeded from `src.config.RANDOM_STATE`.  Two runs on the same
machine and package versions produce byte-identical tables.

Order of operations is itself part of the protocol.  Stages A and B look only at
the tuning partition `D_tune`; every number reported in the paper comes from
Stage C onwards on the disjoint `D_eval`.  So neither the imbalance strategy nor
a single hyper-parameter was chosen using data that later produced a score.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import calibrate, config, data, evaluate, explain, fairness, models, plots, tuning  # noqa: E402

BANNER = "=" * 78


def log(msg: str = "") -> None:
    print(msg, flush=True)


def stage(title: str) -> None:
    log("\n" + BANNER)
    log(title)
    log(BANNER)


def save_table(df: pd.DataFrame, name: str, index: bool = True) -> None:
    path = config.TABLE_DIR / name
    df.to_csv(path, index=index)
    log(f"    table   -> {path.relative_to(config.PROJECT_ROOT)}")


# ==========================================================================
# Stage A -- imbalance strategy comparison
# ==========================================================================
def stage_a_imbalance(X_tune, y_tune, quick: bool) -> tuple[pd.DataFrame, str]:
    """Compare none / class_weight / SMOTE / ADASYN x {0.50 cut-off, PR-tuned cut-off}.

    Held on the tuning partition so the winner can be used downstream without
    contaminating the reported results.  Two learners are used -- one linear,
    one gradient-boosted -- because resampling interacts strongly with model
    class: it usually helps a high-bias linear model and usually does nothing (or
    harms calibration) for a boosted ensemble that can already fit the minority
    region.  A conclusion drawn from a single learner would not generalise.
    """
    learners = ["Logistic Regression", "LightGBM"]
    strategies = models.IMBALANCE_STRATEGIES
    pos_w = models.positive_weight(y_tune)
    rows = []

    for learner in learners:
        for strategy in strategies:
            log(f"  {learner} + {strategy}")
            factory = (
                lambda l=learner, s=strategy: models.build_estimator(
                    l, None, imbalance=s, pos_weight=pos_w
                )
            )
            res = evaluate.cross_validate_model(
                f"{learner} | {strategy}", factory, X_tune, y_tune,
                n_splits=3 if quick else config.N_SPLITS, verbose=False,
            )
            for rule, frame in (("PR-tuned", res.fold_metrics), ("0.50", res.fold_metrics_at_half)):
                m = frame.mean()
                s = frame.std(ddof=1)
                rows.append(
                    {
                        "learner": learner,
                        "strategy": strategy,
                        "threshold_rule": rule,
                        **{k: m[k] for k in evaluate.METRIC_ORDER},
                        "f1_sd": s["f1"],
                        "recall_sd": s["recall"],
                        "pr_auc_sd": s["pr_auc"],
                        "fit_seconds": res.fit_seconds,
                    }
                )
            log(
                f"      PR-AUC={rows[-1]['pr_auc']:.4f}  "
                f"F1@0.50={rows[-1]['f1']:.4f}  "
                f"F1@tuned={rows[-2]['f1']:.4f}  recall@tuned={rows[-2]['recall']:.4f}"
            )

    df = pd.DataFrame(rows)
    save_table(df, "imbalance_strategy_comparison.csv", index=False)
    try:
        plots.plot_imbalance_study(df[df["threshold_rule"] == "PR-tuned"])
    except Exception as exc:  # plotting must never abort the study
        log(f"    (imbalance figure skipped: {exc})")

    # Selection rule, fixed in advance: mean PR-AUC across the two learners.
    # PR-AUC is threshold-free, so the winner is not an artefact of where the
    # cut-off happened to land for one particular learner.
    ranking = (
        df[df["threshold_rule"] == "PR-tuned"]
        .groupby("strategy")["pr_auc"].mean().sort_values(ascending=False)
    )
    log("\n  Mean PR-AUC by strategy (averaged over both learners):")
    for k, v in ranking.items():
        log(f"    {k:>13s}: {v:.4f}")
    best = str(ranking.index[0])
    log(f"\n  --> selected imbalance strategy for the main study: {best!r}")
    return df, best


# ==========================================================================
# Stage B -- Optuna
# ==========================================================================
def stage_b_tuning(X_tune, y_tune, strategy: str, quick: bool) -> dict:
    studies = {}
    for name in models.BASE_MODELS:
        n_trials = 3 if quick else config.N_TRIALS[name]
        t0 = time.perf_counter()
        studies[name] = tuning.tune_model(
            name, X_tune, y_tune, imbalance=strategy, n_trials=n_trials,
            cv_folds=2 if quick else config.TUNE_CV_FOLDS,
        )
        studies[name]["seconds"] = time.perf_counter() - t0
    tuning.save_studies(studies, config.TABLE_DIR / "optuna_studies.json")
    log(f"    tuning  -> {(config.TABLE_DIR / 'optuna_studies.json').relative_to(config.PROJECT_ROOT)}")

    best_params_table = pd.DataFrame(
        [
            {
                "model": n,
                "trials": s["n_trials"],
                "best CV PR-AUC (D_tune)": round(s["best_value"], 4),
                "search space": json.dumps(s["search_space"]),
                "best params": json.dumps(s["best_params"], default=str),
                "seconds": round(s["seconds"], 1),
            }
            for n, s in studies.items()
        ]
    )
    save_table(best_params_table, "hyperparameters.csv", index=False)
    return studies


# ==========================================================================
# Stage C -- main cross-validated comparison
# ==========================================================================
def stage_c_main(X_eval, y_eval, studies: dict, strategy: str, quick: bool):
    pos_w = models.positive_weight(y_eval)
    n_splits = 3 if quick else config.N_SPLITS
    factories: dict = {}
    results: list[evaluate.CVResult] = []

    # --- baselines -------------------------------------------------------
    # Two references, answering two different questions:
    #   * the majority-class dummy shows the accuracy trap (0.91 accuracy,
    #     0.00 recall) and pins the no-skill PR-AUC at the prevalence;
    #   * the age-only logistic regression shows how much of the signal is just
    #     age, which is the floor a "machine learning adds value" claim must clear.
    factories["Baseline (majority class)"] = lambda: models.build_dummy("most_frequent")
    factories["Baseline (age only)"] = lambda: models.build_age_only_baseline()

    # --- original notebook-03 configurations, re-run under the new protocol ---
    for label, (base, params) in models.LEGACY_CONFIGS.items():
        factories[label] = (
            lambda b=base, p=params: models.build_estimator(
                b, p, imbalance="class_weight", pos_weight=pos_w
            )
        )

    # --- tuned single learners ------------------------------------------
    for name in models.BASE_MODELS:
        params = studies[name]["best_params"]
        factories[name] = (
            lambda n=name, p=params: models.build_estimator(
                n, p, imbalance=strategy, pos_weight=pos_w
            )
        )

    for label, factory in factories.items():
        log(f"  {label}")
        results.append(
            evaluate.cross_validate_model(label, factory, X_eval, y_eval, n_splits=n_splits)
        )

    # --- ensembles over the three best single learners -------------------
    single = [r for r in results if r.name in models.BASE_MODELS]
    top3 = sorted(single, key=lambda r: -r.fold_metrics["pr_auc"].mean())[:3]
    top3_names = [r.name for r in top3]
    log(f"\n  Top-3 base learners for the ensembles: {top3_names}")

    def members():
        return [
            (n.lower().replace(" ", "_"),
             models.build_estimator(n, studies[n]["best_params"], imbalance=strategy,
                                    pos_weight=pos_w))
            for n in top3_names
        ]

    factories["Soft-Voting Ensemble"] = lambda: models.build_voting(members())
    factories["Stacking Ensemble"] = lambda: models.build_stacking(
        members(), cv=2 if quick else 3
    )

    for label in ["Soft-Voting Ensemble", "Stacking Ensemble"]:
        log(f"  {label}")
        results.append(
            evaluate.cross_validate_model(label, factories[label], X_eval, y_eval,
                                          n_splits=n_splits)
        )

    # --- persist ---------------------------------------------------------
    table = evaluate.results_table(results)
    numeric = evaluate.numeric_table(results, "mean")
    stds = evaluate.numeric_table(results, "std")

    save_table(table, "main_results.csv")
    save_table(numeric.round(5), "main_results_numeric.csv")

    half = pd.DataFrame(
        [r.fold_metrics_at_half[evaluate.METRIC_ORDER].mean().rename(r.name) for r in results]
    ).sort_values("pr_auc", ascending=False)
    save_table(half.round(5), "results_at_default_threshold.csv")

    per_fold = pd.concat(
        [r.fold_metrics.assign(model=r.name, fold=np.arange(len(r.fold_metrics))) for r in results]
    )
    save_table(per_fold.round(6), "per_fold_metrics.csv", index=False)

    log("\n" + table.to_string())

    plots.plot_metric_comparison(numeric, stds)
    ranked = sorted(results, key=lambda r: -r.fold_metrics["pr_auc"].mean())
    # Six curves plus the age-only reference: more than that and the plot stops
    # communicating, since the top models overlap almost exactly.
    curves = {r.name: r.oof_prob for r in ranked if r.name != "Baseline (majority class)"}
    curves = dict(list(curves.items())[:6])
    age_only = next((r for r in results if r.name == "Baseline (age only)"), None)
    if age_only is not None:
        curves["Baseline (age only)"] = age_only.oof_prob
    plots.plot_pr_curves(y_eval, curves, prevalence=float(np.mean(y_eval)))
    plots.plot_roc_curves(y_eval, curves)

    return results, factories, top3_names


# ==========================================================================
# main
# ==========================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="15%% subsample and a tiny search budget, for smoke tests")
    ap.add_argument("--skip-shap", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    summary: dict = {"random_state": config.RANDOM_STATE, "quick": args.quick}

    # ---------------- Stage 0 ----------------
    stage("STAGE 0  Data loading, deduplication and partitioning")
    ds = data.load_dataset()
    log(data.dataset_summary(ds).to_string())

    if args.quick:
        keep, _ = train_test_split(
            np.arange(len(ds.y)), train_size=0.15, stratify=ds.y,
            random_state=config.RANDOM_STATE,
        )
        ds = data.Dataset(
            X=ds.X.iloc[keep].reset_index(drop=True),
            y=ds.y.iloc[keep].reset_index(drop=True),
            meta=ds.meta.iloc[keep].reset_index(drop=True),
            feature_names=ds.feature_names,
        )
        log(f"  --quick: subsampled to {len(ds.y):,} rows")

    plots.plot_class_balance(ds.y)

    # Persist the deduplicated, encoded matrix so downstream users do not have
    # to re-run the encoding to reproduce a single table.
    clean = ds.X.copy()
    clean.insert(0, "HeartDisease", ds.y.to_numpy())
    clean.to_csv(config.DATA_DIR / "data_processed_dedup.csv", index=False)

    idx_tune, idx_eval = train_test_split(
        np.arange(len(ds.y)),
        train_size=config.TUNE_FRACTION,
        stratify=ds.y,
        random_state=config.RANDOM_STATE,
    )
    X_tune, y_tune = ds.X.iloc[idx_tune].reset_index(drop=True), ds.y.iloc[idx_tune].reset_index(drop=True)
    X_eval, y_eval = ds.X.iloc[idx_eval].reset_index(drop=True), ds.y.iloc[idx_eval].reset_index(drop=True)
    meta_eval = ds.meta.iloc[idx_eval].reset_index(drop=True)
    log(f"\n  D_tune : {len(y_tune):,} rows  ({y_tune.mean():.4f} positive)")
    log(f"  D_eval : {len(y_eval):,} rows  ({y_eval.mean():.4f} positive)")
    summary["n_total"] = int(len(ds.y))
    summary["n_tune"] = int(len(y_tune))
    summary["n_eval"] = int(len(y_eval))
    summary["prevalence"] = float(ds.y.mean())
    summary["duplicates_removed"] = int(ds.meta.attrs.get("n_duplicates_removed", 0))

    # ---------------- Stage A ----------------
    stage("STAGE A  Class-imbalance strategy comparison (tuning partition only)")
    imbalance_df, strategy = stage_a_imbalance(X_tune, y_tune, args.quick)
    summary["selected_imbalance_strategy"] = strategy

    # ---------------- Stage B ----------------
    stage(f"STAGE B  Optuna hyper-parameter search (strategy = {strategy})")
    studies = stage_b_tuning(X_tune, y_tune, strategy, args.quick)

    # ---------------- Stage C ----------------
    stage("STAGE C  Stratified cross-validation of the full model suite (D_eval)")
    results, factories, top3_names = stage_c_main(X_eval, y_eval, studies, strategy, args.quick)
    ranked = sorted(results, key=lambda r: -r.fold_metrics["pr_auc"].mean())
    best = ranked[0]
    summary["best_model"] = best.name
    summary["top3_base_learners"] = top3_names

    # ---------------- Stage D ----------------
    stage("STAGE D  Paired significance testing between the top models")
    sig = evaluate.pairwise_comparisons(y_eval, results, top_k=3)
    # p-values are NOT rounded on save: at this sample size they run to 1e-8 and
    # below, and rounding to 6 decimals would write them out as exactly zero.
    save_table(sig, "significance_tests.csv", index=False)
    log(sig.to_string(index=False))

    # ---------------- Stage E ----------------
    stage(f"STAGE E  Probability calibration ({best.name})")
    cal = calibrate.cross_validated_calibration(
        factories[best.name], X_eval, y_eval,
        n_splits=3 if args.quick else config.N_SPLITS,
    )
    save_table(cal["summary"].round(6), "calibration.csv", index=False)
    log(cal["summary"].to_string(index=False))
    plots.plot_calibration(cal["y"], cal["probabilities"], cal["summary"])

    best_thr = float(best.fold_metrics["threshold"].mean())
    plots.plot_threshold_analysis(y_eval, best.oof_prob, best_thr)
    summary["operating_threshold"] = best_thr
    summary["calibration"] = cal["summary"].to_dict(orient="records")

    # ---------------- Stage F ----------------
    if not args.skip_shap:
        stage(f"STAGE F  SHAP explainability ({best.name})")
        # SHAP needs a tree model; if an ensemble or the MLP wins overall we
        # explain the best *tree* learner instead and say so in the write-up.
        tree_models = {"Random Forest", "XGBoost", "LightGBM", "CatBoost"}
        shap_target = best.name if best.name in tree_models else next(
            r.name for r in ranked if r.name in tree_models
        )
        log(f"  explaining: {shap_target}")
        X_fit, X_hold, y_fit, _ = train_test_split(
            X_eval, y_eval, test_size=0.2, stratify=y_eval, random_state=config.RANDOM_STATE
        )
        est = factories[shap_target]()
        est.fit(X_fit, y_fit)
        shap_values, X_sample = explain.compute_shap(est, X_hold)
        imp = explain.global_importance(shap_values, X_sample.columns)
        save_table(imp.round(6), "shap_importance.csv", index=False)
        log(imp.head(10).to_string(index=False))

        plots.plot_shap_summary(shap_values, X_sample)
        plots.plot_shap_bar(imp)
        top5 = list(imp["feature"].head(5))
        plots.plot_shap_dependence(shap_values, X_sample, top5)
        summary["shap_model"] = shap_target
        summary["top5_features"] = top5

    # ---------------- Stage G ----------------
    stage(f"STAGE G  Subgroup fairness audit ({best.name})")
    audits = {}
    for attr, fname, title in [
        ("Race", "fairness_by_race", "False-negative rate by race/ethnicity"),
        ("AgeCategory", "fairness_by_age", "False-negative rate by age category"),
        ("Sex", "fairness_by_sex", "False-negative rate by sex"),
    ]:
        rep = fairness.subgroup_report(
            y_eval, best.oof_pred, best.oof_prob, meta_eval[attr], group_name=attr
        )
        save_table(rep.round(6), f"{fname}.csv", index=False)
        log(f"\n  --- {attr} ---")
        log(rep.round(4).to_string(index=False))
        plots.plot_subgroup_fnr(rep, attr, title, f"{fname}.png")
        if attr == "Race":
            plots.plot_subgroup_grid(rep, attr, "fairness_race_grid.png")
        audits[attr] = fairness.disparity_summary(rep, attr)
        log(f"  summary: {audits[attr]}")

    eq = fairness.group_threshold_equalisation(y_eval, best.oof_prob, meta_eval["Race"])
    save_table(eq.round(6), "fairness_equalised_thresholds.csv", index=False)
    summary["fairness"] = audits

    # ---------------- Stage H ----------------
    stage("STAGE H  Final deployable artefact")
    X_fit, X_cal, y_fit, y_cal = train_test_split(
        X_eval, y_eval, test_size=config.INNER_HOLDOUT_FRACTION,
        stratify=y_eval, random_state=config.RANDOM_STATE,
    )
    final = factories[best.name]()
    final.fit(X_fit, y_fit)
    p_cal = final.predict_proba(X_cal)[:, 1]
    calibrator = calibrate.IsotonicScaler().fit(p_cal, y_cal)
    thr = evaluate.select_threshold(y_cal, calibrator.transform(p_cal))
    bundle = {
        "model": final,
        "calibrator": calibrator,
        "threshold": thr,
        "feature_names": list(X_eval.columns),
        "imbalance_strategy": strategy,
        "random_state": config.RANDOM_STATE,
        "trained_on": "D_eval FIT partition (80% of 75% of the deduplicated data)",
    }
    out = config.MODEL_DIR / "final_model.joblib"
    joblib.dump(bundle, out)
    log(f"    model   -> {out.relative_to(config.PROJECT_ROOT)}  (threshold {thr:.4f})")

    summary["runtime_minutes"] = round((time.perf_counter() - t_start) / 60, 2)
    with open(config.RESULTS_DIR / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)

    np.savez_compressed(
        config.RESULTS_DIR / "oof_predictions.npz",
        y=np.asarray(y_eval),
        **{r.name: r.oof_prob for r in results},
        **{f"pred::{r.name}": r.oof_pred for r in results},
    )

    stage(f"DONE in {summary['runtime_minutes']} minutes -- best model: {best.name}")


if __name__ == "__main__":
    main()
