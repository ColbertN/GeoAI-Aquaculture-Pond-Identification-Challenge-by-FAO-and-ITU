# Trustworthiness Notes

## 1. Data & Model Bias

The data is drawn from two pilot regions and train/test come from different time periods, so regional and seasonal bias are the main risks. I excluded latitude and longitude from model features to avoid learning location shortcuts. I profiled train/test drift with standardized mean differences and found the largest shift in late-season optical bands, which motivated temporal stability features and SAR features that are less sensitive to clouds and seasonal reflectance.

## 2. Model Transparency

The workflow generates SHAP feature importance for the selected tree model. The reports include `reports/shap_feature_importance.csv`, `reports/figures/shap_summary_bar.png`, and `reports/figures/shap_beeswarm.png`. These identify whether SAR contrast, water indices, vegetation indices, or temporal summaries drive pond detection.

## 3. Approach Reusability

The project uses a sklearn-compatible feature engineer and pipeline, so the same structure can be reused for other remote-sensing land-cover tasks by changing the target and available monthly bands. The feature code discovers month and band columns dynamically, while keeping challenge-specific constraints such as excluding coordinates.

## 4. Sustainability & Efficiency

Optuna tuning is bounded by `--n-trials`, cross-validation folds, and sample-limited SHAP to control compute. LightGBM and XGBoost are efficient tabular tree models for this dataset size, so the workflow balances leaderboard quality with modest training cost. For formal reporting, CodeCarbon can be added around `scripts/train_compare.py`.

