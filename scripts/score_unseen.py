from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aqua_ponds.config import (  # noqa: E402
    DEFAULT_THRESHOLD,
    MODELS_DIR,
    REPORTS_DIR,
    TARGET_COLUMN,
    TEST_PATH,
    TRAIN_PATH,
)
from aqua_ponds.monitoring import create_monitoring_artifacts, load_baseline_metrics  # noqa: E402
from aqua_ponds.modeling import log_step  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score unseen data and produce model monitoring artifacts.")
    parser.add_argument("--input-path", type=Path, default=TEST_PATH, help="CSV file to score.")
    parser.add_argument("--reference-path", type=Path, default=TRAIN_PATH, help="Reference training CSV for drift checks.")
    parser.add_argument("--model-path", type=Path, default=MODELS_DIR / "best_pipeline.joblib")
    parser.add_argument("--output-dir", type=Path, default=REPORTS_DIR / "scoring_monitor")
    parser.add_argument("--label-column", type=str, default=None, help="Optional label column for true degradation metrics.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--shap-sample", type=int, default=250)
    parser.add_argument("--skip-shap", action="store_true")
    parser.add_argument("--baseline-summary", type=Path, default=REPORTS_DIR / "training_summary.json")
    parser.add_argument("--reference-probabilities", type=Path, default=REPORTS_DIR / "oof_predictions.csv")
    parser.add_argument("--baseline-shap", type=Path, default=REPORTS_DIR / "shap_feature_importance.csv")
    parser.add_argument("--shap-top-n", type=int, default=10)
    parser.add_argument("--quiet", action="store_true", help="Reduce progress output.")
    return parser.parse_args()


def reference_probabilities(path: Path, best_model: str | None = None):
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    probability_columns = [col for col in frame.columns if col.endswith("_oof_probability")]
    if not probability_columns:
        return None
    if best_model:
        preferred = f"{best_model}_oof_probability"
        if preferred in frame:
            return frame[preferred]
    return frame[probability_columns[0]]


def best_model_name(summary_path: Path) -> str | None:
    if not summary_path.exists():
        return None
    import json

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    return payload.get("best_model")


def main() -> None:
    args = parse_args()
    verbose = not args.quiet
    log_step(f"Loading model from {args.model_path}", verbose)
    model = joblib.load(args.model_path)
    log_step(f"Loading current data from {args.input_path}", verbose)
    current_data = pd.read_csv(args.input_path)
    log_step(f"Loading reference data from {args.reference_path}", verbose)
    reference_data = pd.read_csv(args.reference_path)
    log_step(f"Loaded current={current_data.shape}, reference={reference_data.shape}", verbose)

    label_column = args.label_column
    if label_column is None and TARGET_COLUMN in current_data.columns:
        label_column = TARGET_COLUMN
    if label_column:
        log_step(f"Using label column '{label_column}' for labeled monitoring", verbose)
    else:
        log_step("No label column supplied; running unlabeled drift monitoring", verbose)

    log_step("Loading baseline training metrics", verbose)
    baseline_metrics = load_baseline_metrics(args.baseline_summary)
    log_step("Loading reference probability distribution", verbose)
    ref_prob = reference_probabilities(args.reference_probabilities, best_model=best_model_name(args.baseline_summary))

    predictions = create_monitoring_artifacts(
        model=model,
        current_data=current_data,
        reference_data=reference_data,
        output_dir=args.output_dir,
        label_column=label_column,
        reference_probabilities=ref_prob,
        baseline_metrics=baseline_metrics,
        threshold=args.threshold,
        shap_sample=args.shap_sample,
        skip_shap=args.skip_shap,
        verbose=verbose,
        baseline_shap_path=args.baseline_shap,
        shap_top_n=args.shap_top_n,
    )
    log_step(f"Wrote predictions: {args.output_dir / 'predictions.csv'}", verbose)
    log_step(f"Wrote monitoring report: {args.output_dir / 'monitoring_report.md'}", verbose)
    log_step(f"Rows scored: {len(predictions)}", verbose)
    log_step(f"Positive predictions: {int(predictions['TargetF1'].sum())}", verbose)


if __name__ == "__main__":
    main()
