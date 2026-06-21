from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aqua_ponds.config import REPORTS_DIR, SAMPLE_SUBMISSION_PATH, TARGET_COLUMN, TEST_PATH, TRAIN_PATH


def standardized_mean_difference(train: pd.DataFrame, test: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        train_values = train[col].astype(float)
        test_values = test[col].astype(float)
        pooled_std = np.sqrt((train_values.var(ddof=1) + test_values.var(ddof=1)) / 2.0)
        smd = abs(train_values.mean() - test_values.mean()) / pooled_std if pooled_std else 0.0
        rows.append(
            {
                "feature": col,
                "standardized_mean_difference": smd,
                "train_mean": train_values.mean(),
                "test_mean": test_values.mean(),
                "train_std": train_values.std(),
                "test_std": test_values.std(),
            }
        )
    return pd.DataFrame(rows).sort_values("standardized_mean_difference", ascending=False)


def markdown_table(frame: pd.DataFrame) -> str:
    headers = list(frame.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in frame.iterrows():
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append(f"{value:.4f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sample = pd.read_csv(SAMPLE_SUBMISSION_PATH)

    feature_columns = [c for c in train.columns if c not in ["ID", TARGET_COLUMN, "lon", "lat"]]
    months = sorted({c.rsplit("_", 1)[1] for c in feature_columns if "_" in c})
    bands = sorted({c.rsplit("_", 1)[0] for c in feature_columns if "_" in c})
    drift = standardized_mean_difference(train, test, feature_columns)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    drift.to_csv(REPORTS_DIR / "train_test_drift.csv", index=False)

    lines = [
        "# Data Profile",
        "",
        f"- Train shape: `{train.shape}`",
        f"- Test shape: `{test.shape}`",
        f"- Sample submission shape: `{sample.shape}`",
        f"- Positive class ratio: `{train[TARGET_COLUMN].mean():.4f}`",
        f"- Label counts: `{train[TARGET_COLUMN].value_counts().sort_index().to_dict()}`",
        f"- Missing values in train: `{int(train.isna().sum().sum())}`",
        f"- Missing values in test: `{int(test.isna().sum().sum())}`",
        f"- Duplicate train IDs: `{int(train['ID'].duplicated().sum())}`",
        f"- Duplicate test IDs: `{int(test['ID'].duplicated().sum())}`",
        f"- Raw non-geographic features: `{len(feature_columns)}`",
        f"- Months: `{months}`",
        f"- Bands: `{bands}`",
        "",
        "## Top Train/Test Drift Features",
        "",
        markdown_table(drift.head(20)),
        "",
        "## Modeling Implications",
        "",
        "- Latitude and longitude are not used as model features.",
        "- Late-season optical drift makes temporal summaries and stability features important.",
        "- Water indices such as NDWI, MNDWI, NDMI, AWEI, and low-NDVI counts are included in the training pipeline.",
        "- SAR contrast features are included to help when optical reflectance shifts across seasons.",
    ]
    (REPORTS_DIR / "data_profile.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {REPORTS_DIR / 'data_profile.md'}")
    print(f"Wrote {REPORTS_DIR / 'train_test_drift.csv'}")


if __name__ == "__main__":
    main()
