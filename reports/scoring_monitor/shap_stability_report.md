# SHAP Stability Report

Training SHAP importance is treated as the baseline. Current SHAP importance comes from the scoring batch.

## Summary

- Top-10 overlap: `9/10`
- Top-10 exact order matches: `7/10`
- Training #1 feature: `ndwi_sar_power_interaction_q90`
- Scoring #1 feature: `ndwi_sar_power_interaction_q90`
- #1 unchanged: `True`

## Side-by-Side Top Features

| feature | baseline_rank | current_rank | baseline_mean_abs_shap | current_mean_abs_shap | rank_delta_current_minus_baseline | shap_delta_current_minus_baseline | shap_pct_change | in_baseline_top_n | in_current_top_n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ndwi_sar_power_interaction_q90 | 1 | 1 | 1.72336 | 1.78110 | 0 | 0.05774 | 0.03350 | True | True |
| ndwi_sar_power_interaction_max | 2 | 2 | 0.70104 | 0.73936 | 0 | 0.03832 | 0.05466 | True | True |
| green_swir1_ratio_q90_q10_range | 3 | 3 | 0.41109 | 0.49733 | 0 | 0.08624 | 0.20978 | True | True |
| awei_shadow_last_z_vs_prev3 | 4 | 4 | 0.40863 | 0.41968 | 0 | 0.01105 | 0.02704 | True | True |
| awei_shadow_last_z_vs_prev6 | 5 | 5 | 0.28024 | 0.31208 | 0 | 0.03184 | 0.11363 | True | True |
| green_swir1_ratio_last_minus_previous_mean | 6 | 6 | 0.25103 | 0.26731 | 0 | 0.01628 | 0.06485 | True | True |
| swir1_volatility_to_mean | 7 | 8 | 0.23623 | 0.23802 | 1 | 0.00179 | 0.00759 | True | True |
| green_blue_ratio_first3_mean | 8 | 7 | 0.23087 | 0.24376 | -1 | 0.01289 | 0.05582 | True | True |
| sar_linear_sum_last3_minus_first3 | 9 | 9 | 0.20497 | 0.20809 | 0 | 0.00312 | 0.01524 | True | True |
| swir2_q75 | 10 | 13 | 0.19859 | 0.14039 | 3 | -0.05820 | -0.29309 | True | False |
| ndwi_04 | 12 | 10 | 0.15135 | 0.16169 | -2 | 0.01033 | 0.06827 | False | True |

## Figures

![SHAP side by side](figures/shap_top10_side_by_side.png)

![SHAP rank shift](figures/shap_top10_rank_shift.png)

![SHAP baseline current scatter](figures/shap_baseline_current_scatter.png)
