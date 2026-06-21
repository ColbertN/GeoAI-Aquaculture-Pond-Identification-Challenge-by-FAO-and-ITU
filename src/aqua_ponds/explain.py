from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pandas as pd


def compute_shap_reports(
    pipeline,
    X: pd.DataFrame,
    output_dir: Path,
    sample_size: int = 500,
    random_state: int = 42,
    max_display: int = 30,
) -> pd.DataFrame:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)

    warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
    warnings.filterwarnings("ignore", message="LightGBM binary classifier with TreeExplainer.*")

    if len(X) > sample_size:
        X_sample = X.sample(sample_size, random_state=random_state)
    else:
        X_sample = X.copy()

    feature_step = pipeline.named_steps["features"]
    imputer = pipeline.named_steps["imputer"]
    model = pipeline.named_steps["model"]

    engineered = feature_step.transform(X_sample)
    feature_names = list(feature_step.get_feature_names_out())
    imputed = imputer.transform(engineered)
    imputed_frame = pd.DataFrame(imputed, columns=feature_names, index=X_sample.index)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(imputed_frame)
    if isinstance(shap_values, list):
        shap_matrix = shap_values[1] if len(shap_values) > 1 else shap_values[0]
    else:
        shap_matrix = shap_values
        if getattr(shap_matrix, "ndim", 2) == 3:
            shap_matrix = shap_matrix[:, :, 1]

    importance = (
        pd.DataFrame(
            {
                "feature": feature_names,
                "mean_abs_shap": np.abs(shap_matrix).mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance.to_csv(output_dir / "shap_feature_importance.csv", index=False)

    top = importance.head(max_display).iloc[::-1]
    plt.figure(figsize=(10, max(6, 0.30 * len(top))))
    plt.barh(top["feature"], top["mean_abs_shap"], color="#2f6f73")
    plt.xlabel("Mean absolute SHAP value")
    plt.title("Top SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(output_dir / "figures" / "shap_summary_bar.png", dpi=180)
    plt.close()

    plt.figure(figsize=(11, 8))
    shap.summary_plot(shap_matrix, imputed_frame, show=False, max_display=max_display)
    plt.tight_layout()
    plt.savefig(output_dir / "figures" / "shap_beeswarm.png", dpi=180, bbox_inches="tight")
    plt.close()

    return importance
