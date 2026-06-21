# GeoAI Aquaculture Pond Identification

This project builds a reproducible machine learning pipeline for the FAO/ITU GeoAI aquaculture pond identification challenge.

The task is binary classification for 10m x 10m locations using 12 monthly satellite composites. The model predicts:

- `TargetF1`: class prediction using the required default probability threshold of `0.5`
- `TargetRAUC`: aquaculture pond probability

Latitude and longitude are intentionally excluded from model features, as required by the challenge notes.

## Project Structure

```text
data/
  raw/                 Original challenge files
models/                Saved fitted pipeline and preprocessor
reports/
  figures/             SHAP plots and other figures
scripts/               Command line workflows
src/aqua_ponds/        Reusable modeling package
submissions/           Generated submission CSVs
```

## Setup

```powershell
python -m pip install -r requirements.txt
```

## Data Profile

```powershell
python scripts/profile_data.py
```

This writes:

- `reports/data_profile.md`
- `reports/train_test_drift.csv`

## Train, Tune, Compare, Explain

For a fast smoke run:

```powershell
python scripts/train_compare.py --n-trials 2 --folds 3 --shap-sample 200
```

For a stronger run:

```powershell
python scripts/train_compare.py --n-trials 50 --folds 5 --shap-sample 500
```

The training scripts print timestamped progress by default. For very detailed fold-level progress inside Optuna trials, add `--verbose-folds`; for minimal output, add `--quiet`.

The training script:

- engineers temporal SAR, optical, water, vegetation, and red-edge features
- adds advanced sequence features inspired by winning tabular time-series workflows: recency-weighted summaries, late-vs-prior windows, anomaly z-scores, lag autocorrelation, momentum/acceleration ratios, SAR linear-power features, and water/SAR interactions
- tunes LightGBM and XGBoost with Optuna
- compares models using the challenge score: `0.6 * F1 + 0.4 * ROC-AUC`
- uses the required default `0.5` threshold for F1
- checks whether a LightGBM/XGBoost probability blend improves OOF validation
- saves the best full sklearn pipeline to `models/best_pipeline.joblib`
- saves the fitted preprocessing part to `models/preprocessor.joblib`
- creates SHAP importance outputs under `reports/`
- writes a submission file to `submissions/submission.csv`

## Refit Current Feature Set With Existing Optuna Params

When feature engineering changes but you do not want to rerun full Optuna immediately:

```powershell
python scripts/refit_from_report.py --folds 5 --shap-sample 250
```

This reuses the saved Optuna parameters in `reports/model_comparison.csv`, evaluates the current feature set, refreshes diagnostics/SHAP, refits the best model, and writes a new `submissions/submission.csv`.

## Recreate Submission From Saved Model

```powershell
python scripts/create_submission.py
```

## Score Unseen Data And Monitor Drift

Use the saved model without retraining:

```powershell
python scripts/score_unseen.py --input-path data/raw/Test.csv --output-dir reports/scoring_monitor_test
```

For routine monitoring where SHAP is too slow:

```powershell
python scripts/score_unseen.py --input-path path/to/new_data.csv --output-dir reports/scoring_monitor_new --skip-shap
```

Scoring also prints timestamped progress by default. Add `--quiet` for minimal output.

If labels are available, pass the label column so the report can measure real model degradation:

```powershell
python scripts/score_unseen.py --input-path path/to/labeled_data.csv --label-column label --output-dir reports/scoring_monitor_labeled
```

The scoring report writes predictions, data drift, prediction drift, optional labeled performance diagnostics, and SHAP feature importance to the selected output folder.
When `reports/shap_feature_importance.csv` exists, scoring also compares training-baseline SHAP importance against the scoring-batch SHAP importance and writes `shap_stability_report.md`, side-by-side CSV tables, and rank/importance stability figures. Use `--baseline-shap path/to/file.csv` to compare against a different baseline.

## Notes From The Challenge Files

- Actual local training rows: 963. The text brief says 953, so the code trusts the CSV.
- Test rows: 858.
- Raw model features: 144 monthly satellite features.
- No missing values were present in the supplied CSVs.
- Late-season optical bands showed the largest train/test distribution drift during profiling, so temporal summary and water-index stability features are included.

## Current 5-Fold OOF Result

After adding the advanced feature set and refitting with saved Optuna parameters:

- LightGBM: F1 `0.98721`, ROC-AUC `0.99866`, weighted score `0.99179`
- XGBoost: F1 `0.97812`, ROC-AUC `0.99822`, weighted score `0.98616`
- Blend check selected 100% LightGBM, so `submissions/submission.csv` is the current best file.
