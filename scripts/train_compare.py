from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aqua_ponds.config import (  # noqa: E402
    DEFAULT_THRESHOLD,
    FIGURES_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    SAMPLE_SUBMISSION_PATH,
    SUBMISSIONS_DIR,
    TARGET_COLUMN,
    TEST_PATH,
    TRAIN_PATH,
)
from aqua_ponds.evaluation import create_diagnostic_reports  # noqa: E402
from aqua_ponds.explain import compute_shap_reports  # noqa: E402
from aqua_ponds.modeling import (  # noqa: E402
    cross_validate_model,
    fit_final_ensemble,
    fit_final_pipeline,
    log_step,
    optimize_oof_blend,
    predict_submission,
    save_pipeline_artifacts,
    tune_model,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Tune, compare, explain, and save aquaculture pond models.")
    parser.add_argument("--train-path", type=Path, default=TRAIN_PATH)
    parser.add_argument("--test-path", type=Path, default=TEST_PATH)
    parser.add_argument("--sample-submission-path", type=Path, default=SAMPLE_SUBMISSION_PATH)
    parser.add_argument("--models", nargs="+", default=["lightgbm", "xgboost"], choices=["lightgbm", "xgboost"])
    parser.add_argument("--n-trials", type=int, default=40)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--shap-sample", type=int, default=500)
    parser.add_argument("--skip-shap", action="store_true")
    parser.add_argument("--no-blend", action="store_true", help="Disable OOF probability blending.")
    parser.add_argument("--blend-step", type=float, default=0.01, help="Grid step for two-model blend weights.")
    parser.add_argument("--quiet", action="store_true", help="Reduce progress output.")
    parser.add_argument("--verbose-folds", action="store_true", help="Print fold progress inside every Optuna trial.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    verbose = not args.quiet
    log_step("Loading train, test, and sample submission files", verbose)
    train = pd.read_csv(args.train_path)
    test = pd.read_csv(args.test_path)
    sample_submission = pd.read_csv(args.sample_submission_path)
    log_step(f"Loaded train={train.shape}, test={test.shape}, sample_submission={sample_submission.shape}", verbose)

    X = train.drop(columns=[TARGET_COLUMN])
    y = train[TARGET_COLUMN].astype(int)
    log_step(f"Prepared modeling matrix with {len(X)} rows and {X.shape[1]} source columns", verbose)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)

    comparison_rows = []
    studies = {}
    best_params_by_model = {}
    oof_frames = []

    for model_name in args.models:
        log_step(f"Tuning {model_name} with {args.n_trials} Optuna trials", verbose)
        best_params, study = tune_model(
            X=X,
            y=y,
            model_name=model_name,
            n_trials=args.n_trials,
            folds=args.folds,
            random_state=args.random_state,
            n_jobs=args.n_jobs,
            verbose=verbose,
            verbose_folds=args.verbose_folds,
        )
        studies[model_name] = study
        best_params_by_model[model_name] = best_params

        trials = study.trials_dataframe()
        trials.to_csv(REPORTS_DIR / f"optuna_trials_{model_name}.csv", index=False)
        log_step(f"Wrote Optuna trials for {model_name}", verbose)

        log_step(f"Running final OOF validation for {model_name} with best parameters", verbose)
        metrics, oof = cross_validate_model(
            X=X,
            y=y,
            model_name=model_name,
            params=best_params,
            folds=args.folds,
            random_state=args.random_state,
            n_jobs=args.n_jobs,
            verbose=verbose,
            log_prefix="best-param CV",
        )
        metrics["best_params"] = best_params
        comparison_rows.append(metrics)
        oof_frames.append(oof.drop(columns=["label"]))
        log_step(
            f"{model_name}: score={metrics['challenge_score']:.5f}, "
            f"f1={metrics['f1']:.5f}, auc={metrics['roc_auc']:.5f}",
            verbose,
        )

    log_step("Combining OOF predictions", verbose)
    oof_output = pd.concat([pd.DataFrame({"label": y}), *oof_frames], axis=1)

    blend_weights = None
    if not args.no_blend and len(args.models) == 2:
        log_step("Searching OOF probability blend weights", verbose)
        blend_weights, blend_metrics, blend_probabilities = optimize_oof_blend(
            oof_predictions=oof_output,
            model_names=args.models,
            step=args.blend_step,
            threshold=DEFAULT_THRESHOLD,
        )
        blend_metrics["best_params"] = {"weights": blend_weights}
        blend_column = f"{blend_metrics['model']}_oof_probability"
        oof_output[blend_column] = blend_probabilities
        comparison_rows.append(blend_metrics)
        log_step(
            f"{blend_metrics['model']}: score={blend_metrics['challenge_score']:.5f}, "
            f"f1={blend_metrics['f1']:.5f}, auc={blend_metrics['roc_auc']:.5f}, "
            f"weights={blend_weights}",
            verbose,
        )

    log_step("Writing model comparison and OOF prediction reports", verbose)
    comparison = pd.DataFrame(comparison_rows).sort_values("challenge_score", ascending=False)
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    oof_output.to_csv(REPORTS_DIR / "oof_predictions.csv", index=False)
    log_step("Generating classification diagnostics and curves", verbose)
    diagnostics = create_diagnostic_reports(oof_output, REPORTS_DIR, threshold=DEFAULT_THRESHOLD)
    diagnostics.to_csv(REPORTS_DIR / "diagnostics_summary.csv", index=False)

    best_row = comparison.iloc[0].to_dict()
    best_model = str(best_row["model"])
    if best_model.startswith("blend_"):
        best_params = {"weights": blend_weights}
    else:
        best_params = best_params_by_model[best_model]
    log_step(f"Best model selected: {best_model}", verbose)

    if best_model.startswith("blend_"):
        final_pipeline = fit_final_ensemble(
            X=X,
            y=y,
            best_params_by_model=best_params_by_model,
            weights=blend_weights,
            random_state=args.random_state,
            n_jobs=args.n_jobs,
            verbose=verbose,
        )
        shap_pipeline = final_pipeline.primary_pipeline()
    else:
        final_pipeline = fit_final_pipeline(
            X=X,
            y=y,
            model_name=best_model,
            params=best_params,
            random_state=args.random_state,
            n_jobs=args.n_jobs,
            verbose=verbose,
        )
        shap_pipeline = final_pipeline

    comparison_public = comparison.drop(columns=["best_params"])
    comparison_public = comparison_public.astype(object).where(pd.notna(comparison_public), None)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "best_model": best_model,
        "best_params": best_params,
        "comparison": comparison_public.to_dict(orient="records"),
        "threshold": DEFAULT_THRESHOLD,
        "coordinate_policy": "lon and lat are excluded from model features by SatelliteFeatureEngineer.",
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "blend_weights": blend_weights,
    }
    log_step("Saving final pipeline and preprocessor artifacts", verbose)
    save_pipeline_artifacts(final_pipeline, MODELS_DIR, metadata)

    log_step("Scoring test set for submission", verbose)
    submission = predict_submission(final_pipeline, test, sample_submission, threshold=DEFAULT_THRESHOLD)
    submission_path = SUBMISSIONS_DIR / "submission.csv"
    submission.to_csv(submission_path, index=False)
    log_step(f"Wrote {submission_path}", verbose)

    if not args.skip_shap:
        log_step("Computing SHAP reports", verbose)
        try:
            importance = compute_shap_reports(
                shap_pipeline,
                X,
                output_dir=REPORTS_DIR,
                sample_size=args.shap_sample,
                random_state=args.random_state,
            )
            metadata["top_shap_features"] = importance.head(25).to_dict(orient="records")
        except Exception as exc:
            metadata["shap_error"] = repr(exc)
            log_step(f"SHAP failed, but training artifacts were saved: {exc!r}", verbose)

    log_step("Writing training summary and parameter artifacts", verbose)
    write_json(REPORTS_DIR / "training_summary.json", metadata)
    joblib.dump(best_params_by_model, MODELS_DIR / "best_params_by_model.joblib")
    log_step(f"Wrote {REPORTS_DIR / 'model_comparison.csv'}", verbose)
    log_step(f"Wrote {MODELS_DIR / 'best_pipeline.joblib'}", verbose)
    log_step(f"Wrote {MODELS_DIR / 'preprocessor.joblib'}", verbose)
    log_step("Training workflow complete", verbose)


if __name__ == "__main__":
    main()
