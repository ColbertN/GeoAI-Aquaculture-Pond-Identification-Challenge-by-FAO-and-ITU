# Scoring Monitoring Report

## Status

- Data status: `major_drift`
- Model status: `labels_not_available`
- Recommendation: `investigate_and_consider_retraining`

## Schema Health

- Reference rows: `963`
- Current rows: `858`
- Missing columns: `[]`
- Extra columns: `[]`
- Current missing rate: `0.00000`

## Prediction Drift

| reference_probability_mean | current_probability_mean | reference_positive_rate_at_0_5 | current_positive_rate_at_0_5 | probability_psi | probability_psi_status |
| --- | --- | --- | --- | --- | --- |
| 0.40563 | 0.41110 | 0.40602 | 0.41026 | 0.16880 | moderate_drift |

![Prediction distribution](figures/prediction_distribution.png)

## Labeled Performance

Labels were not supplied, so true model degradation cannot be measured yet. This report evaluates data drift and prediction drift only.

## Top Feature Drift

| feature | psi | psi_status | standardized_mean_difference | reference_mean | current_mean | reference_std | current_std | reference_missing_rate | current_missing_rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ndwi_sar_power_interaction_08 | 1.59514 | major_drift | 0.49278 | -0.02816 | -0.01058 | 0.04766 | 0.01658 | 0.00000 | 0.00000 |
| ndwi_sar_power_interaction_last3_minus_prior3 | 1.48904 | major_drift | 0.56292 | 0.01250 | -0.00019 | 0.02892 | 0.01340 | 0.00000 | 0.00000 |
| bsi_08 | 1.47025 | major_drift | 0.61805 | -0.05342 | 0.00458 | 0.10945 | 0.07506 | 0.00000 | 0.00000 |
| ndwi_sar_power_interaction_prior3_mean | 0.91013 | major_drift | 0.45104 | -0.02544 | -0.01112 | 0.04167 | 0.01673 | 0.00000 | 0.00000 |
| re3_08 | 0.88992 | major_drift | 0.17337 | 3051.64174 | 2798.46154 | 1736.77804 | 1117.52463 | 0.00000 | 0.00000 |
| ndwi_sar_power_interaction_09 | 0.88703 | major_drift | 0.47607 | -0.02795 | -0.01099 | 0.04735 | 0.01715 | 0.00000 | 0.00000 |
| nira_08 | 0.88529 | major_drift | 0.12343 | 3019.77985 | 2819.73310 | 1887.85716 | 1299.82202 | 0.00000 | 0.00000 |
| ndwi_sar_power_interaction_late_minus_early | 0.87141 | major_drift | 0.63833 | -0.01045 | 0.00024 | 0.02238 | 0.00774 | 0.00000 | 0.00000 |
| ndwi_sar_power_interaction_last6_minus_first6 | 0.87141 | major_drift | 0.63833 | -0.01045 | 0.00024 | 0.02238 | 0.00774 | 0.00000 | 0.00000 |
| nir_08 | 0.86624 | major_drift | 0.14655 | 2977.20353 | 2755.47669 | 1780.09118 | 1187.22100 | 0.00000 | 0.00000 |
| vh_linear_late_minus_early | 0.82914 | major_drift | 0.66263 | 0.00366 | -0.00006 | 0.00709 | 0.00359 | 0.00000 | 0.00000 |
| vh_linear_last6_minus_first6 | 0.82914 | major_drift | 0.66263 | 0.00366 | -0.00006 | 0.00709 | 0.00359 | 0.00000 | 0.00000 |
| nir_prior3_mean | 0.81076 | major_drift | 0.06717 | 2836.74247 | 2747.64375 | 1515.40247 | 1105.69030 | 0.00000 | 0.00000 |
| red_edge_slope_08 | 0.80353 | major_drift | 0.34980 | 398.43562 | 175.16492 | 794.09047 | 429.19722 | 0.00000 | 0.00000 |
| re3_prior3_mean | 0.78909 | major_drift | 0.08831 | 2896.45206 | 2784.61733 | 1461.87725 | 1034.48557 | 0.00000 | 0.00000 |
| ndwi_minus_ndvi_08 | 0.78487 | major_drift | 0.18360 | -0.27749 | -0.19142 | 0.53432 | 0.39248 | 0.00000 | 0.00000 |
| ndwi_08 | 0.77914 | major_drift | 0.13139 | -0.11721 | -0.08567 | 0.26844 | 0.20784 | 0.00000 | 0.00000 |
| nir_red_ratio_08 | 0.76918 | major_drift | 0.40614 | 1.78432 | 1.36709 | 1.30513 | 0.63818 | 0.00000 | 0.00000 |
| ndvi_08 | 0.76918 | major_drift | 0.23538 | 0.16028 | 0.10575 | 0.26804 | 0.18841 | 0.00000 | 0.00000 |
| ndwi_sar_power_interaction_late_mean | 0.76825 | major_drift | 0.35624 | -0.01919 | -0.01121 | 0.02851 | 0.01377 | 0.00000 | 0.00000 |
| ndwi_sar_power_interaction_last6_mean | 0.76825 | major_drift | 0.35624 | -0.01919 | -0.01121 | 0.02851 | 0.01377 | 0.00000 | 0.00000 |
| re2_08 | 0.75238 | major_drift | 0.13785 | 2797.27830 | 2626.78322 | 1443.13374 | 988.38857 | 0.00000 | 0.00000 |
| nira_prior3_mean | 0.73925 | major_drift | 0.04538 | 2867.11665 | 2802.13675 | 1618.99105 | 1216.05231 | 0.00000 | 0.00000 |
| vh_plus_vv_08 | 0.69409 | major_drift | 0.05883 | -41.89692 | -42.60481 | 13.26384 | 10.65997 | 0.00000 | 0.00000 |
| vh_linear_prior3_mean | 0.69225 | major_drift | 0.31303 | 0.00964 | 0.00638 | 0.01259 | 0.00760 | 0.00000 | 0.00000 |

![Top feature drift](figures/top_feature_drift.png)

## Current Batch Feature Importance

SHAP importance for the scored batch was written to `shap_feature_importance.csv`.

![SHAP summary bar](figures/shap_summary_bar.png)

## SHAP Stability vs Training Baseline

- Top-10 overlap: `9/10`
- Training #1: `ndwi_sar_power_interaction_q90`
- Scoring #1: `ndwi_sar_power_interaction_q90`
- #1 unchanged: `True`

Side-by-side tables were written to `shap_baseline_vs_current.csv` and `shap_top10_baseline_vs_current.csv`.
A focused SHAP stability report was also written to `shap_stability_report.md`.

![SHAP side by side](figures/shap_top10_side_by_side.png)

![SHAP rank shift](figures/shap_top10_rank_shift.png)

![SHAP baseline current scatter](figures/shap_baseline_current_scatter.png)
