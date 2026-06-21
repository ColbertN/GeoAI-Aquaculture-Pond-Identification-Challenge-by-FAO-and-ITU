# Feature Engineering Notes

The first model already had water and vegetation indices, but the stronger 5-fold result came after adding features inspired by successful tabular time-series competition workflows.

## Added Feature Families

- Recency-weighted summaries with exponential half-lives and linear late-month weights.
- Late-vs-prior and last-vs-history ratios for each monthly band/index.
- Momentum and acceleration style features such as last-3-month mean vs prior-3-month mean.
- Anomaly z-scores comparing the final month to previous 3- and 6-month windows.
- Lag-1 autocorrelation and month-to-month volatility features.
- SAR linear-power features from dB bands, including SAR RVI and linear VH/VV ratios.
- Optical brightness, red-edge shape, SWIR/NIR ratios, and green/SWIR ratios.
- Persistent-water signatures combining water indices, low vegetation, and SAR interactions.

## Validation Effect

Using the same Optuna-selected LightGBM hyperparameters from the prior run, the advanced feature set improved 5-fold OOF performance:

- Before: F1 `0.98335`, ROC-AUC `0.99877`, weighted score `0.98952`
- After: F1 `0.98721`, ROC-AUC `0.99866`, weighted score `0.99179`

The improvement came mostly from fewer threshold errors at the required 0.5 cutoff: LightGBM moved to 3 false positives and 7 false negatives in OOF validation.

## SHAP Signal

The strongest new SHAP features are physically plausible:

- `ndwi_sar_power_interaction_q90`
- `ndwi_sar_power_interaction_max`
- `green_swir1_ratio_q90_q10_range`
- `awei_shadow_last_z_vs_prev3`
- `mndwi_month_diff_std`

This suggests the model is using water/SAR persistence, optical-water contrast, and temporal anomaly behavior rather than location shortcuts.

