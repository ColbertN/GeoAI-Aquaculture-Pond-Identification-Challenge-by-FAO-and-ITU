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

from aqua_ponds.config import DEFAULT_THRESHOLD, MODELS_DIR, SAMPLE_SUBMISSION_PATH, SUBMISSIONS_DIR, TEST_PATH
from aqua_ponds.modeling import log_step, predict_submission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create challenge submission from a saved pipeline.")
    parser.add_argument("--model-path", type=Path, default=MODELS_DIR / "best_pipeline.joblib")
    parser.add_argument("--test-path", type=Path, default=TEST_PATH)
    parser.add_argument("--sample-submission-path", type=Path, default=SAMPLE_SUBMISSION_PATH)
    parser.add_argument("--output-path", type=Path, default=SUBMISSIONS_DIR / "submission.csv")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--quiet", action="store_true", help="Reduce progress output.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    verbose = not args.quiet
    log_step(f"Loading model from {args.model_path}", verbose)
    pipeline = joblib.load(args.model_path)
    log_step(f"Loading test data from {args.test_path}", verbose)
    test = pd.read_csv(args.test_path)
    log_step(f"Loading sample submission from {args.sample_submission_path}", verbose)
    sample_submission = pd.read_csv(args.sample_submission_path)
    log_step(f"Scoring {len(test)} rows for submission", verbose)
    submission = predict_submission(pipeline, test, sample_submission, threshold=args.threshold)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output_path, index=False)
    log_step(f"Wrote {args.output_path}", verbose)


if __name__ == "__main__":
    main()
