from __future__ import annotations

import argparse
import ast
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
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-evaluate and refit models using hyperparameters from a previous comparison report."
    )
    parser.add_argument("--params-report", type=Path, default=REPORTS_DIR / "model_comparison.csv")
    parser.add_argument("--train-path", type=Path, default=TRAIN_PATH)
    parser.add_argument("--test-path", type=Path, default=TEST_PATH)
    parser.add_argument("--sample-submission-path", type=Path, default=SAMPLE_SUBMISSION_PATH)
    parser.add_argument("--models", nargs="+", default=["lightgbm", "xgboost"], choices=["lightgbm", "xgboost"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--blend-step", type=float, default=0.01)
    parser.add_argument("--no-blend", action="store_true")
    parser.add_argument("--shap-sample", type=int, default=250)
    parser.add_argument("--skip-shap", action="store_true")
    parser.add_argument("--quiet", action="store_true", help="Reduce progress output.")
    return parser.parse_args()


def load_params(report_path: Path, model_names: list[str]) -> dict[str, dict]:
    report = pd.read_csv(report_path)
    params = {}
    for model_name in model_names:
        rows = report[report["model"] == model_name]
        if rows.empty:
            raise ValueError(f"No row for model '{model_name}' in {report_path}")
        params[model_name] = ast.literal_eval(rows.iloc[0]["best_params"])
    return params


def main() -> None:
    args = parse_args()
    verbose = not args.quiet
    log_step("Loading data and saved parameter report", verbose)
    train = pd.read_csv(args.train_path)
    test = pd.read_csv(args.test_path)
    sample_submission = pd.read_csv(args.sample_submission_path)
    best_params_by_model = load_params(args.params_report, args.models)
    log_step(f"Loaded train={train.shape}, test={test.shape}, params for models={args.models}", verbose)

    X = train.drop(columns=[TARGET_COLUMN])
    y = train[TARGET_COLUMN].astype(int)
    log_step(f"Prepared modeling matrix with {len(X)} rows and {X.shape[1]} source columns", verbose)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    SUBMISSIONS_DIR.mkdir(parents=True, exist_ok=True)

    comparison_rows = []
    oof_frames = []
    for model_name in args.models:
        log_step(f"Evaluating {model_name} with saved Optuna params on {args.folds} folds", verbose)
        metrics, oof = cross_validate_model(
            X=X,
            y=y,
            model_name=model_name,
            params=best_params_by_model[model_name],
            folds=args.folds,
            random_state=args.random_state,
            n_jobs=args.n_jobs,
            verbose=verbose,
            log_prefix="saved-param CV",
        )
        metrics["best_params"] = best_params_by_model[model_name]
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
        oof_output[f"{blend_metrics['model']}_oof_probability"] = blend_probabilities
        comparison_rows.append(blend_metrics)
        log_step(
            f"{blend_metrics['model']}: score={blend_metrics['challenge_score']:.5f}, "
            f"f1={blend_metrics['f1']:.5f}, auc={blend_metrics['roc_auc']:.5f}, "
            f"weights={blend_weights}",
            verbose,
        )

    log_step("Writing comparison and OOF reports", verbose)
    comparison = pd.DataFrame(comparison_rows).sort_values("challenge_score", ascending=False)
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    oof_output.to_csv(REPORTS_DIR / "oof_predictions.csv", index=False)
    log_step("Generating classification diagnostics and curves", verbose)
    create_diagnostic_reports(oof_output, REPORTS_DIR, threshold=DEFAULT_THRESHOLD)

    best_row = comparison.iloc[0].to_dict()
    best_model = str(best_row["model"])
    log_step(f"Best model selected: {best_model}", verbose)
    if best_model.startswith("blend_"):
        best_params = {"weights": blend_weights}
        final_model = fit_final_ensemble(
            X=X,
            y=y,
            best_params_by_model=best_params_by_model,
            weights=blend_weights,
            random_state=args.random_state,
            n_jobs=args.n_jobs,
            verbose=verbose,
        )
        shap_model = final_model.primary_pipeline()
    else:
        best_params = best_params_by_model[best_model]
        final_model = fit_final_pipeline(
            X=X,
            y=y,
            model_name=best_model,
            params=best_params,
            random_state=args.random_state,
            n_jobs=args.n_jobs,
            verbose=verbose,
        )
        shap_model = final_model

    metadata_comparison = comparison.drop(columns=["best_params"])
    metadata_comparison = metadata_comparison.astype(object).where(pd.notna(metadata_comparison), None)
    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "refit_from_report",
        "params_report": str(args.params_report),
        "best_model": best_model,
        "best_params": best_params,
        "comparison": metadata_comparison.to_dict(orient="records"),
        "threshold": DEFAULT_THRESHOLD,
        "coordinate_policy": "lon and lat are excluded from model features by SatelliteFeatureEngineer.",
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "blend_weights": blend_weights,
    }
    log_step("Saving final pipeline and preprocessor artifacts", verbose)
    save_pipeline_artifacts(final_model, MODELS_DIR, metadata)

    log_step("Scoring test set for submission", verbose)
    submission = predict_submission(final_model, test, sample_submission, threshold=DEFAULT_THRESHOLD)
    submission.to_csv(SUBMISSIONS_DIR / "submission.csv", index=False)

    if not args.skip_shap:
        log_step("Computing SHAP reports", verbose)
        try:
            importance = compute_shap_reports(
                shap_model,
                X,
                output_dir=REPORTS_DIR,
                sample_size=args.shap_sample,
                random_state=args.random_state,
            )
            metadata["top_shap_features"] = importance.head(25).to_dict(orient="records")
        except Exception as exc:
            metadata["shap_error"] = repr(exc)
            log_step(f"SHAP failed, but artifacts were saved: {exc!r}", verbose)

    log_step("Writing training summary and parameter artifacts", verbose)
    write_json(REPORTS_DIR / "training_summary.json", metadata)
    joblib.dump(best_params_by_model, MODELS_DIR / "best_params_by_model.joblib")
    log_step(f"Best model: {best_model}", verbose)
    log_step(f"Wrote {SUBMISSIONS_DIR / 'submission.csv'}", verbose)
    log_step(f"Wrote {REPORTS_DIR / 'model_comparison.csv'}", verbose)
    log_step("Refit workflow complete", verbose)


if __name__ == "__main__":
    main()
