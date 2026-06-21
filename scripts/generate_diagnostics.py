from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aqua_ponds.config import DEFAULT_THRESHOLD, REPORTS_DIR
from aqua_ponds.evaluation import create_diagnostic_reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate diagnostic reports from OOF predictions.")
    parser.add_argument("--oof-path", type=Path, default=REPORTS_DIR / "oof_predictions.csv")
    parser.add_argument("--output-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    oof_predictions = pd.read_csv(args.oof_path)
    summary = create_diagnostic_reports(oof_predictions, args.output_dir, threshold=args.threshold)
    print(f"Wrote {args.output_dir / 'model_diagnostics.md'}")
    print(f"Wrote {args.output_dir / 'diagnostics_summary.csv'}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

