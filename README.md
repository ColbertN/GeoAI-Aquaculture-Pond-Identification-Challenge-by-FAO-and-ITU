# GeoAI Aquaculture Pond Identification

<p align="center">
  <strong>Mapping aquaculture ponds from monthly satellite observations</strong><br>
  A reproducible, explainable machine-learning study for the FAO/ITU GeoAI challenge.
</p>

<p align="center">
  <a href="#results"><img alt="Five-fold validation" src="https://img.shields.io/badge/validation-5--fold%20OOF-167d8d"></a>
  <a href="#results"><img alt="Best model LightGBM" src="https://img.shields.io/badge/best%20model-LightGBM-2f855a"></a>
  <a href="#results"><img alt="Challenge score 0.99352" src="https://img.shields.io/badge/challenge%20score-0.99352-2367a8"></a>
</p>

<p align="center">
  <a href="#research-purpose">Purpose</a> |
  <a href="#data-and-eda">Data &amp; EDA</a> |
  <a href="#methodology">Methodology</a> |
  <a href="#results">Results</a> |
  <a href="#interpretability">Interpretability</a> |
  <a href="#conclusion">Conclusion</a> |
  <a href="#reproduce-the-work">Reproduce</a>
</p>

> **Headline result:** LightGBM reached a five-fold out-of-fold challenge score of **0.99352**, with **0.98980 F1** and **0.99909 ROC-AUC** at the challenge-required probability threshold of `0.50`.

## Contents

- [Research purpose](#research-purpose)
- [Data and EDA](#data-and-eda)
- [Methodology](#methodology)
- [Results](#results)
- [Interpretability](#interpretability)
- [Conclusion and limitations](#conclusion-and-limitations)
- [Reproduce the work](#reproduce-the-work)
- [Project structure](#project-structure)

## Research purpose

Aquaculture ponds can be difficult to map consistently across regions and seasons. This project investigates whether monthly optical and radar satellite observations can identify pond locations using their water, vegetation, and seasonal signals.

**Research question:** How well can temporal, multi-sensor satellite features distinguish aquaculture ponds from other locations, while avoiding direct dependence on latitude and longitude?

The task is binary classification of 10 m x 10 m locations. The supplied data contains twelve monthly composites with twelve satellite bands per month. The submission provides both the required class prediction (`TargetF1`) and pond probability (`TargetRAUC`).

## Data and EDA

### Dataset at a glance

| Item | Training data | Test data |
| --- | ---: | ---: |
| Locations | 963 | 858 |
| Monthly satellite inputs | 144 | 144 |
| Monthly observations | 12 | 12 |
| Satellite bands per month | 12 | 12 |
| Missing values | 0 | 0 |
| Duplicate IDs | 0 | 0 |

The training set contains **570 non-pond locations (59.19%)** and **393 pond locations (40.81%)**. This is a moderate class imbalance, so validation preserves the class ratio and model selection considers pond-class F1 alongside ranking quality rather than accuracy alone.

### What the exploratory analysis found

The initial profile checked dataset shape, label balance, missing values, duplicate IDs, monthly band coverage, and train/test feature distributions. The largest train/test differences were concentrated in several late-season optical measurements.

| Satellite feature | Month | Train mean | Test mean | Standardized mean difference |
| --- | ---: | ---: | ---: | ---: |
| `red_08` | 08 | 1,793 | 2,073 | 0.492 |
| `red_09` | 09 | 1,711 | 1,950 | 0.485 |
| `blue_08` | 08 | 1,623 | 1,788 | 0.460 |
| `blue_09` | 09 | 1,547 | 1,696 | 0.455 |
| `green_08` | 08 | 1,955 | 2,121 | 0.412 |

The standardized mean difference (SMD) expresses the train/test mean gap relative to feature variability; larger absolute values indicate a larger distribution shift. These values show why a model relying on one optical band or one month could be fragile. The pipeline therefore represents seasonal behavior across months and includes radar-derived features alongside optical signals. This is a mitigation strategy, not proof that the shift has been eliminated.

<details>
<summary>EDA interpretation and modeling decisions</summary>

- **Labels are not perfectly balanced.** Stratified folds keep both classes represented in each validation fold; F1 and ROC-AUC are reported alongside accuracy.
- **Monthly observations carry temporal information.** Water indices, vegetation indices, red-edge measures, and month-to-month changes let the model use spectral relationships and seasonal patterns rather than isolated bands.
- **Late-season optical values shift between train and test.** Temporal summaries, anomaly and stability features, and complementary SAR signals were engineered to reduce dependence on a single optical observation.
- **Coordinates are deliberately excluded from model predictors.** Latitude and longitude can act as shortcuts for memorizing the sampled locations. Excluding them encourages the model to learn remotely sensed evidence instead.
- **No missing values or duplicate IDs were detected.** The profile did not identify a need for imputation or ID deduplication.

The full profile is available in [`reports/data_profile.md`](reports/data_profile.md), with per-feature drift measurements in [`reports/train_test_drift.csv`](reports/train_test_drift.csv).
</details>

## Methodology

The workflow turns the monthly sensor stack into a tabular feature set, tunes two tree-boosting models, compares their out-of-fold predictions using the challenge objective, and explains the selected model with SHAP.

```mermaid
flowchart LR
    A[12 monthly optical and SAR bands] --> B[EDA and train/test drift profiling]
    B --> C[Temporal and spectral feature engineering]
    C --> D[Optuna tuning: LightGBM and XGBoost]
    D --> E[Stratified 5-fold OOF evaluation]
    E --> F[Model and blend comparison]
    F --> G[SHAP explanation and diagnostics]
    G --> H[Refit and create submission]
```

| Step | What was done | Why |
| --- | --- | --- |
| Feature engineering | Added water and vegetation indices, red-edge and SWIR ratios, SAR linear-power features, and optical/radar interactions. | Pond surfaces have complementary optical and radar signatures; relationships can be more informative than raw bands alone. |
| Temporal features | Added monthly summaries, quantiles, recency-weighted values, early/late contrasts, volatility, autocorrelation, and last-month anomaly scores. | Ponds can persist through time, while seasonal changes and isolated observations can be misleading. |
| Model tuning | Tuned LightGBM and XGBoost with Optuna against the challenge score. | Both are strong tabular tree models and provide a useful comparison on a small, nonlinear dataset. |
| Validation | Generated out-of-fold predictions with shuffled, stratified five-fold cross-validation. | Every training row receives a prediction from a model that did not train on that row, while folds retain the class ratio. |
| Threshold and objective | Used the fixed `0.50` threshold for class metrics and optimized `0.60 x F1 + 0.40 x ROC-AUC`. | The threshold and weighted objective follow the challenge requirements; the score rewards both class decisions and probability ranking. |
| Model explanation | Calculated SHAP feature importance and produced summary plots. | This provides a global view of which engineered signals contribute to model predictions. |

The feature set includes more than 3,000 engineered features generated from the 144 monthly inputs. A detailed summary of the temporal feature additions is in [`reports/feature_engineering_notes.md`](reports/feature_engineering_notes.md).

## Results

### Model comparison

All scores below are based on out-of-fold predictions for the 963 labeled training locations. F1 is for the pond class (`1`) at threshold `0.50`. The challenge score is calculated from the aggregate OOF F1 and ROC-AUC.

| Model | F1 | ROC-AUC | Challenge score | Accuracy | Mean fold challenge score |
| --- | ---: | ---: | ---: | ---: | ---: |
| **LightGBM** | **0.98980** | **0.99909** | **0.99352** | **0.99169** | **0.99355** |
| XGBoost | 0.98848 | 0.99804 | 0.99230 | 0.99065 | 0.99237 |
| Blend check | 0.98980 | 0.99909 | 0.99352 | 0.99169 | n/a |

The blend check selected **100% LightGBM and 0% XGBoost**, so blending did not improve on LightGBM alone. The resulting best pipeline and fitted preprocessor are saved under `models/`.

### Selected model diagnostics

| Metric | LightGBM OOF |
| --- | ---: |
| Challenge score (`0.60 x F1 + 0.40 x ROC-AUC`) | **0.99352** |
| Pond precision | 0.99233 |
| Pond recall | 0.98728 |
| Pond F1 | **0.98980** |
| ROC-AUC | **0.99909** |
| Average precision | 0.99873 |
| Accuracy | 0.99169 |
| Balanced accuracy | 0.99101 |
| Decision threshold | 0.50 |

The OOF confusion matrix shows **567** correctly rejected non-ponds, **388** correctly identified ponds, **3** false pond predictions, and **5** missed ponds.

| Actual / predicted | Other (0) | Pond (1) |
| --- | ---: | ---: |
| Other (0) | 567 | 3 |
| Pond (1) | 5 | 388 |

<p align="center">
  <a href="reports/figures/confusion_matrix_lightgbm.png"><img src="reports/figures/confusion_matrix_lightgbm.png" alt="LightGBM out-of-fold confusion matrix" width="720"></a>
</p>

<details>
<summary>ROC and precision-recall curves</summary>

The ROC curve shows how true-positive rate changes against false-positive rate across thresholds. The precision-recall curve focuses on pond detection and the trade-off between precision and recall. These curves summarize ranking behavior across thresholds; the reported class metrics above use the required fixed threshold of `0.50`.

<p align="center">
  <a href="reports/figures/roc_curve_comparison.png"><img src="reports/figures/roc_curve_comparison.png" alt="ROC curve comparison for LightGBM, XGBoost, and the blend check" width="720"></a>
</p>

<p align="center">
  <a href="reports/figures/precision_recall_curve_comparison.png"><img src="reports/figures/precision_recall_curve_comparison.png" alt="Precision-recall curve comparison for LightGBM, XGBoost, and the blend check" width="720"></a>
</p>
</details>

The full classification reports, confusion matrices, and curves are in [`reports/model_diagnostics.md`](reports/model_diagnostics.md). Machine-readable comparison scores are in [`reports/model_comparison.csv`](reports/model_comparison.csv).

## Interpretability

The SHAP summary ranks features by their average absolute contribution to model output. The leading features combine water-index and SAR interactions, optical ratios, and temporal anomalies, which is consistent with the physical motivation for using multiple sensors and months. SHAP importance describes model behavior; it does not establish that a feature causes pond presence.

| Rank | Feature | Mean absolute SHAP |
| ---: | --- | ---: |
| 1 | `ndwi_sar_power_interaction_q90` | 1.7234 |
| 2 | `ndwi_sar_power_interaction_max` | 0.7010 |
| 3 | `green_swir1_ratio_q90_q10_range` | 0.4111 |
| 4 | `awei_shadow_last_z_vs_prev3` | 0.4086 |
| 5 | `awei_shadow_last_z_vs_prev6` | 0.2802 |

<p align="center">
  <a href="reports/figures/shap_summary_bar.png"><img src="reports/figures/shap_summary_bar.png" alt="Global SHAP feature importance for the selected model" width="800"></a>
</p>

<details>
<summary>SHAP beeswarm and feature-level detail</summary>

The beeswarm shows the distribution of SHAP values for individual observations. Points to the right increase the model output for the pond class and points to the left decrease it; color indicates whether a feature value is relatively high or low. Correlated features can share or redistribute importance, so interpret rankings as a group of signals rather than isolated causal effects.

<p align="center">
  <a href="reports/figures/shap_beeswarm.png"><img src="reports/figures/shap_beeswarm.png" alt="SHAP beeswarm showing per-observation feature contributions" width="800"></a>
</p>

The complete feature table is [`reports/shap_feature_importance.csv`](reports/shap_feature_importance.csv). Training-versus-scoring SHAP stability figures and tables are included in `reports/scoring_monitor_test/`.
</details>

## Conclusion and limitations

The experiments show that LightGBM can separate pond and non-pond labels very effectively on this small challenge dataset. Temporal and cross-sensor features improved the earlier five-fold OOF result, and the selected features emphasize water/SAR interactions and optical/seasonal behavior. LightGBM was the strongest individual model, and the blend check correctly left its prediction weight at 100%.

These results should be read as **internal cross-validation performance**, not as confirmed accuracy on new regions or future seasons. Optuna selected parameters using cross-validation on this same training set, which can make the reported score optimistic. The official test labels are unavailable, train and test distributions differ in some late-season bands, and the current folds are stratified rather than spatially grouped. A spatial or region-held-out evaluation with new labels would be the next step before operational use.

## Reproduce the work

### Environment

```powershell
python -m pip install -r requirements.txt
```

### Profile the data

```powershell
python scripts/profile_data.py
```

### Tune, compare, explain, and create the submission

Quick smoke run:

```powershell
python scripts/train_compare.py --n-trials 2 --folds 3 --shap-sample 200
```

Fuller tuning run:

```powershell
python scripts/train_compare.py --n-trials 50 --folds 5 --shap-sample 500
```

To evaluate the current feature set using saved Optuna parameters without repeating the full search:

```powershell
python scripts/refit_from_report.py --folds 5 --shap-sample 250
```

Regenerate the submission from the saved model:

```powershell
python scripts/create_submission.py
```

The submission contains `ID`, `TargetF1` (class prediction at `0.50`), and `TargetRAUC` (pond probability).

### Score unseen data and monitor it

Score a new batch without retraining:

```powershell
python scripts/score_unseen.py --input-path path/to/new_data.csv --output-dir reports/scoring_monitor_new
```

When labels are available, provide the label column to report observed model performance:

```powershell
python scripts/score_unseen.py --input-path path/to/labeled_data.csv --label-column label --output-dir reports/scoring_monitor_labeled
```

The monitoring workflow reports prediction and feature drift, optional labeled metrics, and SHAP importance. When a training SHAP baseline is available, it also compares training and scoring feature rankings and importance values.

## Project structure

```text
data/raw/                 Challenge data and task documents
models/                   Saved pipeline, preprocessor, and model metadata
reports/                  EDA, validation metrics, SHAP, and monitoring outputs
reports/figures/          Evaluation and explainability figures
scripts/                  Training, scoring, profiling, and submission commands
src/aqua_ponds/           Feature engineering, modeling, evaluation, and monitoring
submissions/              Generated challenge submission files
```

<p align="center"><a href="#geoai-aquaculture-pond-identification">Back to top</a></p>
