from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aqua_ponds.config import REPORTS_DIR
from aqua_ponds.modeling import log_step
from aqua_ponds.monitoring import compare_shap_importance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare training-baseline SHAP importance with scoring SHAP.")
    parser.add_argument("--baseline-shap", type=Path, default=REPORTS_DIR / "shap_feature_importance.csv")
    parser.add_argument("--current-shap", type=Path, default=REPORTS_DIR / "scoring_monitor_test" / "shap_feature_importance.csv")
    parser.add_argument("--output-dir", type=Path, default=REPORTS_DIR / "scoring_monitor_test")
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    verbose = not args.quiet
    log_step(f"Comparing baseline SHAP {args.baseline_shap}", verbose)
    log_step(f"Against current SHAP {args.current_shap}", verbose)
    summary = compare_shap_importance(
        baseline_path=args.baseline_shap,
        current_path=args.current_shap,
        output_dir=args.output_dir,
        top_n=args.top_n,
    )
    if summary is None:
        raise SystemExit("Could not compare SHAP files. Check that both files exist and contain feature/mean_abs_shap.")
    log_step(f"Top-{args.top_n} overlap: {summary['top_n_overlap_count']}/{summary['top_n']}", verbose)
    log_step(f"Training #1: {summary['baseline_number_1_feature']}", verbose)
    log_step(f"Scoring #1: {summary['current_number_1_feature']}", verbose)
    log_step(f"Wrote comparison tables and figures to {args.output_dir}", verbose)


if __name__ == "__main__":
    main()

