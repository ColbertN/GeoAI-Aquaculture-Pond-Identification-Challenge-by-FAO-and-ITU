# SHAP Stability Report

Training SHAP importance is treated as the baseline. Current SHAP importance comes from the scoring batch.

## Summary

- Top-10 overlap: `6/10`
- Top-10 exact order matches: `4/10`
- Training #1 feature: `ndwi_sar_power_interaction_q90`
- Scoring #1 feature: `ndwi_sar_power_interaction_q90`
- #1 unchanged: `True`

## Side-by-Side Top Features

| feature | baseline_rank | current_rank | baseline_mean_abs_shap | current_mean_abs_shap | rank_delta_current_minus_baseline | shap_delta_current_minus_baseline | shap_pct_change | in_baseline_top_n | in_current_top_n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ndwi_sar_power_interaction_q90 | 1 | 1 | 1.72336 | 1.43505 | 0 | -0.28831 | -0.16730 | True | True |
| ndwi_sar_power_interaction_max | 2 | 2 | 0.70104 | 0.67630 | 0 | -0.02473 | -0.03528 | True | True |
| green_swir1_ratio_q90_q10_range | 3 | 3 | 0.41109 | 0.58716 | 0 | 0.17607 | 0.42831 | True | True |
| awei_shadow_last_z_vs_prev3 | 4 | 4 | 0.40863 | 0.41710 | 0 | 0.00846 | 0.02071 | True | True |
| awei_shadow_last_z_vs_prev6 | 5 | 10 | 0.28024 | 0.16740 | 5 | -0.11284 | -0.40266 | True | True |
| green_swir1_ratio_last_minus_previous_mean | 6 | 25 | 0.25103 | 0.07417 | 19 | -0.17686 | -0.70454 | True | False |
| swir1_volatility_to_mean | 7 | 12 | 0.23623 | 0.13968 | 5 | -0.09655 | -0.40869 | True | False |
| green_blue_ratio_first3_mean | 8 | 5 | 0.23087 | 0.30798 | -3 | 0.07711 | 0.33400 | True | True |
| sar_linear_sum_last3_minus_first3 | 9 | 16 | 0.20497 | 0.10043 | 7 | -0.10454 | -0.51004 | True | False |
| swir2_q75 | 10 | 11 | 0.19859 | 0.15184 | 1 | -0.04675 | -0.23540 | True | False |
| mndwi_month_diff_std | 13 | 6 | 0.15035 | 0.26922 | -7 | 0.11888 | 0.79068 | False | True |
| ndre1_04 | 14 | 8 | 0.14133 | 0.22446 | -6 | 0.08313 | 0.58818 | False | True |
| ndwi_minus_ndvi_07 | 17 | 7 | 0.12732 | 0.22801 | -10 | 0.10069 | 0.79088 | False | True |
| mndwi_sar_rvi_interaction_08 | 125 | 9 | 0.02264 | 0.17627 | -116 | 0.15363 | 6.78475 | False | True |

## Figures

![SHAP side by side](figures/shap_top10_side_by_side.png)

![SHAP rank shift](figures/shap_top10_rank_shift.png)

![SHAP baseline current scatter](figures/shap_baseline_current_scatter.png)
