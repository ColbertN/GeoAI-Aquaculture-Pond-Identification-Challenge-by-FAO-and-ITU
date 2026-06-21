from __future__ import annotations

import json
import math
import textwrap
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aqua_ponds.config import DEFAULT_THRESHOLD, ID_COLUMN, TARGET_COLUMN
from aqua_ponds.evaluation import create_diagnostic_reports
from aqua_ponds.explain import compute_shap_reports
from aqua_ponds.modeling import challenge_score, log_step


def primary_pipeline(model):
    if hasattr(model, "primary_pipeline"):
        return model.primary_pipeline()
    return model


def score_dataframe(model, data: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names.*")
        probabilities = model.predict_proba(data)[:, 1]
    output = pd.DataFrame(
        {
            "TargetF1": (probabilities >= threshold).astype(int),
            "TargetRAUC": probabilities,
        },
        index=data.index,
    )
    if ID_COLUMN in data:
        output.insert(0, ID_COLUMN, data[ID_COLUMN].to_numpy())
    else:
        output.insert(0, "row_id", np.arange(len(data)))
    return output


def engineered_feature_frame(model, data: pd.DataFrame) -> pd.DataFrame:
    pipeline = primary_pipeline(model)
    feature_step = pipeline.named_steps["features"]
    imputer = pipeline.named_steps["imputer"]
    engineered = feature_step.transform(data)
    imputed = imputer.transform(engineered)
    feature_names = list(feature_step.get_feature_names_out())
    return pd.DataFrame(imputed, columns=feature_names, index=data.index)


def population_stability_index(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    reference = pd.Series(reference).replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    current = pd.Series(current).replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if len(reference) == 0 or len(current) == 0:
        return math.nan

    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.nanquantile(reference, quantiles))
    if len(edges) < 3:
        min_value = min(reference.min(), current.min())
        max_value = max(reference.max(), current.max())
        if min_value == max_value:
            return 0.0
        edges = np.linspace(min_value, max_value, bins + 1)

    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts = np.histogram(reference, bins=edges)[0].astype(float)
    cur_counts = np.histogram(current, bins=edges)[0].astype(float)
    ref_pct = np.clip(ref_counts / max(ref_counts.sum(), 1.0), 1e-6, None)
    cur_pct = np.clip(cur_counts / max(cur_counts.sum(), 1.0), 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def psi_status(value: float) -> str:
    if pd.isna(value):
        return "unknown"
    if value >= 0.25:
        return "major_drift"
    if value >= 0.10:
        return "moderate_drift"
    return "stable"


def standardized_mean_difference(reference: pd.Series, current: pd.Series) -> float:
    reference = pd.Series(reference).replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    current = pd.Series(current).replace([np.inf, -np.inf], np.nan).dropna().astype(float)
    if len(reference) < 2 or len(current) < 2:
        return math.nan
    pooled_std = math.sqrt((reference.var(ddof=1) + current.var(ddof=1)) / 2.0)
    if pooled_std == 0:
        return 0.0
    return float(abs(reference.mean() - current.mean()) / pooled_std)


def feature_drift_report(
    reference_features: pd.DataFrame,
    current_features: pd.DataFrame,
    top_n: int = 60,
) -> pd.DataFrame:
    rows = []
    common_columns = [col for col in reference_features.columns if col in current_features.columns]
    for col in common_columns:
        psi = population_stability_index(reference_features[col], current_features[col])
        rows.append(
            {
                "feature": col,
                "psi": psi,
                "psi_status": psi_status(psi),
                "standardized_mean_difference": standardized_mean_difference(reference_features[col], current_features[col]),
                "reference_mean": float(reference_features[col].mean()),
                "current_mean": float(current_features[col].mean()),
                "reference_std": float(reference_features[col].std()),
                "current_std": float(current_features[col].std()),
                "reference_missing_rate": float(reference_features[col].isna().mean()),
                "current_missing_rate": float(current_features[col].isna().mean()),
            }
        )
    report = pd.DataFrame(rows).sort_values(["psi", "standardized_mean_difference"], ascending=False)
    return report.head(top_n).reset_index(drop=True)


def prediction_drift_report(reference_probabilities: pd.Series, current_probabilities: pd.Series) -> dict[str, Any]:
    ref = pd.Series(reference_probabilities).astype(float)
    cur = pd.Series(current_probabilities).astype(float)
    psi = population_stability_index(ref, cur)
    return {
        "reference_probability_mean": float(ref.mean()),
        "current_probability_mean": float(cur.mean()),
        "reference_positive_rate_at_0_5": float((ref >= DEFAULT_THRESHOLD).mean()),
        "current_positive_rate_at_0_5": float((cur >= DEFAULT_THRESHOLD).mean()),
        "probability_psi": psi,
        "probability_psi_status": psi_status(psi),
    }


def schema_report(reference: pd.DataFrame, current: pd.DataFrame, label_column: str | None = None) -> dict[str, Any]:
    ignored = {label_column} if label_column else set()
    reference_columns = set(reference.columns) - ignored
    current_columns = set(current.columns) - ignored
    return {
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "missing_columns": sorted(reference_columns - current_columns),
        "extra_columns": sorted(current_columns - reference_columns),
        "current_missing_values_total": int(current.isna().sum().sum()),
        "current_missing_rate": float(current.isna().sum().sum() / max(current.shape[0] * current.shape[1], 1)),
    }


def overall_status(
    feature_drift: pd.DataFrame,
    prediction_drift: dict[str, Any],
    labeled_metrics: dict[str, Any] | None,
    baseline_metrics: dict[str, float] | None,
) -> dict[str, Any]:
    major_feature_count = int((feature_drift["psi"] >= 0.25).sum()) if not feature_drift.empty else 0
    moderate_feature_count = int((feature_drift["psi"] >= 0.10).sum()) if not feature_drift.empty else 0
    probability_psi = prediction_drift.get("probability_psi", math.nan)

    data_status = "stable"
    if major_feature_count > 0 or (not pd.isna(probability_psi) and probability_psi >= 0.25):
        data_status = "major_drift"
    elif moderate_feature_count > 0 or (not pd.isna(probability_psi) and probability_psi >= 0.10):
        data_status = "moderate_drift"

    model_status = "labels_not_available"
    metric_drops = {}
    if labeled_metrics and baseline_metrics:
        for metric in ["f1", "roc_auc", "challenge_score"]:
            if metric in labeled_metrics and metric in baseline_metrics:
                metric_drops[f"{metric}_drop"] = float(baseline_metrics[metric] - labeled_metrics[metric])
        model_status = "stable"
        if metric_drops.get("f1_drop", 0) >= 0.05 or metric_drops.get("roc_auc_drop", 0) >= 0.03:
            model_status = "retraining_recommended"
        elif metric_drops.get("f1_drop", 0) >= 0.02 or metric_drops.get("roc_auc_drop", 0) >= 0.01:
            model_status = "watch"
    elif labeled_metrics:
        model_status = "measured_no_baseline"

    recommendation = "continue_monitoring"
    if data_status == "major_drift" or model_status == "retraining_recommended":
        recommendation = "investigate_and_consider_retraining"
    elif data_status == "moderate_drift" or model_status == "watch":
        recommendation = "watch_and_collect_labels"

    return {
        "data_status": data_status,
        "model_status": model_status,
        "recommendation": recommendation,
        "major_feature_drift_count_top_report": major_feature_count,
        "moderate_feature_drift_count_top_report": moderate_feature_count,
        **metric_drops,
    }


def load_baseline_metrics(training_summary_path: Path) -> dict[str, float] | None:
    if not training_summary_path.exists():
        return None
    payload = json.loads(training_summary_path.read_text(encoding="utf-8"))
    comparison = payload.get("comparison", [])
    best_model = payload.get("best_model")
    for row in comparison:
        if row.get("model") == best_model:
            return {
                "f1": float(row["f1"]),
                "roc_auc": float(row["roc_auc"]),
                "challenge_score": float(row["challenge_score"]),
            }
    return None


def markdown_table(frame: pd.DataFrame, max_rows: int = 20) -> str:
    display = frame.head(max_rows).copy()
    for col in display.columns:
        if pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda value: "" if pd.isna(value) else f"{value:.5f}")
    lines = [
        "| " + " | ".join(display.columns) + " |",
        "| " + " | ".join(["---"] * len(display.columns)) + " |",
    ]
    for _, row in display.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in display.columns) + " |")
    return "\n".join(lines)


def plot_feature_drift(feature_drift: pd.DataFrame, output_path: Path, top_n: int = 25) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    top = feature_drift.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, max(6, len(top) * 0.30)))
    ax.barh(top["feature"], top["psi"], color="#b55d4c")
    ax.axvline(0.10, color="gray", linestyle="--", linewidth=1, label="moderate")
    ax.axvline(0.25, color="black", linestyle="--", linewidth=1, label="major")
    ax.set_xlabel("Population Stability Index")
    ax.set_title("Top Feature Drift")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_prediction_distribution(
    reference_probabilities: pd.Series,
    current_probabilities: pd.Series,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.hist(reference_probabilities, bins=30, alpha=0.55, density=True, label="reference", color="#4c78a8")
    ax.hist(current_probabilities, bins=30, alpha=0.55, density=True, label="current", color="#f58518")
    ax.axvline(DEFAULT_THRESHOLD, color="black", linestyle="--", linewidth=1, label="0.5 threshold")
    ax.set_xlabel("Predicted pond probability")
    ax.set_ylabel("Density")
    ax.set_title("Prediction Distribution Drift")
    ax.legend()
    ax.grid(alpha=0.20)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def compare_shap_importance(
    baseline_path: Path,
    current_path: Path,
    output_dir: Path,
    top_n: int = 10,
) -> dict[str, Any] | None:
    if not baseline_path.exists() or not current_path.exists():
        return None

    baseline = pd.read_csv(baseline_path).rename(columns={"mean_abs_shap": "baseline_mean_abs_shap"})
    current = pd.read_csv(current_path).rename(columns={"mean_abs_shap": "current_mean_abs_shap"})
    if "feature" not in baseline or "feature" not in current:
        return None

    baseline = baseline.sort_values("baseline_mean_abs_shap", ascending=False).reset_index(drop=True)
    current = current.sort_values("current_mean_abs_shap", ascending=False).reset_index(drop=True)
    baseline["baseline_rank"] = np.arange(1, len(baseline) + 1)
    current["current_rank"] = np.arange(1, len(current) + 1)

    comparison = baseline.merge(current, on="feature", how="outer")
    comparison["baseline_mean_abs_shap"] = comparison["baseline_mean_abs_shap"].fillna(0.0)
    comparison["current_mean_abs_shap"] = comparison["current_mean_abs_shap"].fillna(0.0)
    missing_rank = max(len(baseline), len(current)) + 1
    comparison["baseline_rank"] = comparison["baseline_rank"].fillna(missing_rank).astype(int)
    comparison["current_rank"] = comparison["current_rank"].fillna(missing_rank).astype(int)
    comparison["rank_delta_current_minus_baseline"] = comparison["current_rank"] - comparison["baseline_rank"]
    comparison["abs_rank_delta"] = comparison["rank_delta_current_minus_baseline"].abs()
    comparison["shap_delta_current_minus_baseline"] = (
        comparison["current_mean_abs_shap"] - comparison["baseline_mean_abs_shap"]
    )
    comparison["shap_pct_change"] = np.divide(
        comparison["shap_delta_current_minus_baseline"],
        comparison["baseline_mean_abs_shap"].replace(0, np.nan),
    )
    comparison["in_baseline_top_n"] = comparison["baseline_rank"] <= top_n
    comparison["in_current_top_n"] = comparison["current_rank"] <= top_n
    comparison = comparison.sort_values(
        ["in_baseline_top_n", "baseline_rank", "current_rank"],
        ascending=[False, True, True],
    )
    comparison.to_csv(output_dir / "shap_baseline_vs_current.csv", index=False)

    baseline_top = set(baseline.head(top_n)["feature"])
    current_top = set(current.head(top_n)["feature"])
    top_features = baseline_top | current_top
    top_comparison = comparison[comparison["feature"].isin(top_features)].copy()
    top_comparison = top_comparison.sort_values(["baseline_rank", "current_rank"])
    top_comparison.to_csv(output_dir / f"shap_top{top_n}_baseline_vs_current.csv", index=False)

    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_shap_side_by_side(top_comparison, figures_dir / f"shap_top{top_n}_side_by_side.png")
    plot_shap_rank_shift(top_comparison, figures_dir / f"shap_top{top_n}_rank_shift.png", top_n=top_n)
    plot_shap_scatter(comparison, figures_dir / "shap_baseline_current_scatter.png", top_n=top_n)

    summary = {
        "baseline_path": str(baseline_path),
        "current_path": str(current_path),
        "top_n": top_n,
        "top_n_overlap_count": int(len(baseline_top & current_top)),
        "top_n_overlap_fraction": float(len(baseline_top & current_top) / max(top_n, 1)),
        "baseline_number_1_feature": baseline.iloc[0]["feature"] if len(baseline) else None,
        "current_number_1_feature": current.iloc[0]["feature"] if len(current) else None,
        "number_1_unchanged": bool(len(baseline) and len(current) and baseline.iloc[0]["feature"] == current.iloc[0]["feature"]),
        "top_n_exact_order_match_count": int(
            sum(
                baseline.head(top_n)["feature"].reset_index(drop=True)
                == current.head(top_n)["feature"].reset_index(drop=True)
            )
        ),
    }
    write_json(output_dir / "shap_stability_summary.json", summary)
    write_shap_stability_report(output_dir, summary, top_comparison, top_n=top_n)
    return summary


def write_shap_stability_report(
    output_dir: Path,
    summary: dict[str, Any],
    top_comparison: pd.DataFrame,
    top_n: int = 10,
) -> None:
    report_columns = [
        "feature",
        "baseline_rank",
        "current_rank",
        "baseline_mean_abs_shap",
        "current_mean_abs_shap",
        "rank_delta_current_minus_baseline",
        "shap_delta_current_minus_baseline",
        "shap_pct_change",
        "in_baseline_top_n",
        "in_current_top_n",
    ]
    lines = [
        "# SHAP Stability Report",
        "",
        "Training SHAP importance is treated as the baseline. Current SHAP importance comes from the scoring batch.",
        "",
        "## Summary",
        "",
        f"- Top-{top_n} overlap: `{summary['top_n_overlap_count']}/{top_n}`",
        f"- Top-{top_n} exact order matches: `{summary['top_n_exact_order_match_count']}/{top_n}`",
        f"- Training #1 feature: `{summary['baseline_number_1_feature']}`",
        f"- Scoring #1 feature: `{summary['current_number_1_feature']}`",
        f"- #1 unchanged: `{summary['number_1_unchanged']}`",
        "",
        "## Side-by-Side Top Features",
        "",
        markdown_table(top_comparison[report_columns], max_rows=len(top_comparison)),
        "",
        "## Figures",
        "",
        f"![SHAP side by side](figures/shap_top{top_n}_side_by_side.png)",
        "",
        f"![SHAP rank shift](figures/shap_top{top_n}_rank_shift.png)",
        "",
        "![SHAP baseline current scatter](figures/shap_baseline_current_scatter.png)",
        "",
    ]
    (output_dir / "shap_stability_report.md").write_text("\n".join(lines), encoding="utf-8")


def plot_shap_side_by_side(top_comparison: pd.DataFrame, output_path: Path) -> None:
    display = top_comparison.sort_values("baseline_rank").copy()
    labels = display["feature"].tolist()[::-1]
    baseline_values = display["baseline_mean_abs_shap"].to_numpy()[::-1]
    current_values = display["current_mean_abs_shap"].to_numpy()[::-1]
    y_pos = np.arange(len(labels))
    height = 0.38

    fig, ax = plt.subplots(figsize=(11, max(6, 0.38 * len(labels))))
    ax.barh(y_pos - height / 2, baseline_values, height=height, label="training baseline", color="#4c78a8")
    ax.barh(y_pos + height / 2, current_values, height=height, label="scoring batch", color="#f58518")
    ax.set_yticks(y_pos, labels=labels)
    ax.set_xlabel("Mean absolute SHAP value")
    ax.set_title("Training vs Scoring SHAP Importance")
    ax.legend()
    ax.grid(axis="x", alpha=0.20)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_shap_rank_shift(top_comparison: pd.DataFrame, output_path: Path, top_n: int = 10) -> None:
    display = top_comparison.sort_values("baseline_rank").copy()
    labels = [str(feature) for feature in display["feature"]]
    feature_codes = [f"F{i:02d}" for i in range(1, len(labels) + 1)]
    baseline_rank = display["baseline_rank"].to_numpy()
    current_rank = display["current_rank"].to_numpy()
    baseline_rank_plot = np.minimum(baseline_rank, top_n + 1)
    current_rank_plot = np.minimum(current_rank, top_n + 1)
    y_pos = np.arange(len(labels))
    train_layer = np.zeros(len(labels))
    scoring_layer = np.ones(len(labels))

    fig = plt.figure(figsize=(16, max(8, 0.55 * len(labels))))
    ax = fig.add_axes([0.03, 0.13, 0.67, 0.78], projection="3d")
    key_ax = fig.add_axes([0.72, 0.13, 0.26, 0.78])
    key_ax.axis("off")
    for y, left, right in zip(y_pos, baseline_rank_plot, current_rank_plot):
        ax.plot([left, right], [y, y], [0, 1], color="gray", alpha=0.45, linewidth=1.2)

    ax.scatter(
        baseline_rank_plot,
        y_pos,
        train_layer,
        label="training rank",
        color="#4c78a8",
        s=70,
        depthshade=False,
    )
    ax.scatter(
        current_rank_plot,
        y_pos,
        scoring_layer,
        label="scoring rank",
        color="#f58518",
        s=70,
        depthshade=False,
    )
    ax.set_yticks(y_pos, labels=feature_codes)
    ax.set_zticks([0, 1], labels=["training", "scoring"])
    ax.set_xticks(list(range(1, top_n + 1)) + [top_n + 1])
    ax.set_xticklabels([str(rank) for rank in range(1, top_n + 1)] + [f">{top_n}"])
    ax.set_xlim(top_n + 1.8, 0.2)
    ax.set_xlabel("Rank (1 is most important)")
    ax.set_ylabel("Feature")
    ax.set_zlabel("SHAP source")
    ax.set_title("3D SHAP Rank Shift")
    ax.view_init(elev=22, azim=-52)
    ax.legend()
    ax.grid(alpha=0.20)
    key_lines = ["Feature key"]
    for code, feature, base_rank, curr_rank in zip(feature_codes, labels, baseline_rank, current_rank):
        base_label = str(base_rank) if base_rank <= top_n else f">{top_n}"
        curr_label = str(curr_rank) if curr_rank <= top_n else f">{top_n}"
        rank_label = f"{code}: train {base_label} -> score {curr_label}"
        wrapped = textwrap.wrap(feature, width=38)
        key_lines.append(rank_label)
        key_lines.extend(f"    {part}" for part in wrapped)
    key_ax.text(
        0,
        1,
        "\n".join(key_lines),
        va="top",
        ha="left",
        fontsize=8,
        linespacing=1.15,
        family="monospace",
    )
    fig.text(
        0.02,
        0.02,
        f"Ranks outside the top {top_n} are plotted as >{top_n}. Exact ranks are in shap_top{top_n}_baseline_vs_current.csv.",
        fontsize=9,
    )
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_shap_scatter(comparison: pd.DataFrame, output_path: Path, top_n: int = 10) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 7))
    ax.scatter(
        comparison["baseline_mean_abs_shap"],
        comparison["current_mean_abs_shap"],
        alpha=0.45,
        s=18,
        color="#5f7f8f",
    )
    max_value = float(max(comparison["baseline_mean_abs_shap"].max(), comparison["current_mean_abs_shap"].max()))
    ax.plot([0, max_value], [0, max_value], linestyle="--", color="black", linewidth=1)
    label_rows = comparison[comparison["baseline_rank"] <= top_n].sort_values("baseline_rank")
    for _, row in label_rows.iterrows():
        ax.annotate(
            str(row["feature"]),
            (row["baseline_mean_abs_shap"], row["current_mean_abs_shap"]),
            fontsize=8,
            xytext=(4, 4),
            textcoords="offset points",
        )
    ax.set_xlabel("Training baseline mean abs SHAP")
    ax.set_ylabel("Scoring batch mean abs SHAP")
    ax.set_title("SHAP Importance Stability")
    ax.grid(alpha=0.20)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def write_monitoring_report(
    output_dir: Path,
    schema: dict[str, Any],
    prediction_drift: dict[str, Any],
    status: dict[str, Any],
    feature_drift: pd.DataFrame,
    labeled_metrics: dict[str, Any] | None,
    baseline_metrics: dict[str, float] | None,
    shap_written: bool,
    shap_stability: dict[str, Any] | None,
) -> None:
    lines = [
        "# Scoring Monitoring Report",
        "",
        "## Status",
        "",
        f"- Data status: `{status['data_status']}`",
        f"- Model status: `{status['model_status']}`",
        f"- Recommendation: `{status['recommendation']}`",
        "",
        "## Schema Health",
        "",
        f"- Reference rows: `{schema['reference_rows']}`",
        f"- Current rows: `{schema['current_rows']}`",
        f"- Missing columns: `{schema['missing_columns']}`",
        f"- Extra columns: `{schema['extra_columns']}`",
        f"- Current missing rate: `{schema['current_missing_rate']:.5f}`",
        "",
        "## Prediction Drift",
        "",
        markdown_table(pd.DataFrame([prediction_drift])),
        "",
        "![Prediction distribution](figures/prediction_distribution.png)",
        "",
    ]
    if labeled_metrics:
        lines.extend(
            [
                "## Labeled Performance",
                "",
                markdown_table(pd.DataFrame([labeled_metrics])),
                "",
                f"- Baseline metrics: `{baseline_metrics}`",
                "",
                "Detailed classification diagnostics were also written in this folder.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## Labeled Performance",
                "",
                "Labels were not supplied, so true model degradation cannot be measured yet. This report evaluates data drift and prediction drift only.",
                "",
            ]
        )

    lines.extend(
        [
            "## Top Feature Drift",
            "",
            markdown_table(feature_drift, max_rows=25),
            "",
            "![Top feature drift](figures/top_feature_drift.png)",
            "",
        ]
    )
    if shap_written:
        lines.extend(
            [
                "## Current Batch Feature Importance",
                "",
                "SHAP importance for the scored batch was written to `shap_feature_importance.csv`.",
                "",
                "![SHAP summary bar](figures/shap_summary_bar.png)",
                "",
            ]
        )
    if shap_stability:
        lines.extend(
            [
                "## SHAP Stability vs Training Baseline",
                "",
                f"- Top-{shap_stability['top_n']} overlap: `{shap_stability['top_n_overlap_count']}/{shap_stability['top_n']}`",
                f"- Training #1: `{shap_stability['baseline_number_1_feature']}`",
                f"- Scoring #1: `{shap_stability['current_number_1_feature']}`",
                f"- #1 unchanged: `{shap_stability['number_1_unchanged']}`",
                "",
                "Side-by-side tables were written to `shap_baseline_vs_current.csv` and `shap_top10_baseline_vs_current.csv`.",
                "A focused SHAP stability report was also written to `shap_stability_report.md`.",
                "",
                "![SHAP side by side](figures/shap_top10_side_by_side.png)",
                "",
                "![SHAP rank shift](figures/shap_top10_rank_shift.png)",
                "",
                "![SHAP baseline current scatter](figures/shap_baseline_current_scatter.png)",
                "",
            ]
        )

    (output_dir / "monitoring_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    def clean(value):
        if isinstance(value, float) and math.isnan(value):
            return None
        if isinstance(value, dict):
            return {key: clean(val) for key, val in value.items()}
        if isinstance(value, list):
            return [clean(item) for item in value]
        return value

    path.write_text(json.dumps(clean(payload), indent=2, allow_nan=False), encoding="utf-8")


def create_monitoring_artifacts(
    model,
    current_data: pd.DataFrame,
    reference_data: pd.DataFrame,
    output_dir: Path,
    label_column: str | None = None,
    reference_probabilities: pd.Series | None = None,
    baseline_metrics: dict[str, float] | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    shap_sample: int = 250,
    skip_shap: bool = False,
    verbose: bool = True,
    baseline_shap_path: Path | None = None,
    shap_top_n: int = 10,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    log_step("Preparing scoring input", verbose)
    score_input = current_data.drop(columns=[label_column], errors="ignore") if label_column else current_data
    reference_input = reference_data.drop(columns=[label_column, TARGET_COLUMN], errors="ignore")
    log_step(f"Scoring current batch with {len(score_input)} rows", verbose)
    predictions = score_dataframe(model, score_input, threshold=threshold)
    predictions.to_csv(output_dir / "predictions.csv", index=False)
    log_step(f"Wrote predictions to {output_dir / 'predictions.csv'}", verbose)

    current_probabilities = predictions["TargetRAUC"]
    if reference_probabilities is None:
        log_step("Reference probabilities not supplied; scoring reference data", verbose)
        reference_scores = score_dataframe(model, reference_input, threshold=threshold)
        reference_probabilities = reference_scores["TargetRAUC"]

    log_step("Engineering reference features for drift monitoring", verbose)
    reference_features = engineered_feature_frame(model, reference_input)
    log_step("Engineering current-batch features for drift monitoring", verbose)
    current_features = engineered_feature_frame(model, score_input)
    log_step(f"Computing feature drift across {current_features.shape[1]} engineered features", verbose)
    drift = feature_drift_report(reference_features, current_features)
    drift.to_csv(output_dir / "feature_drift.csv", index=False)
    log_step(f"Wrote feature drift report to {output_dir / 'feature_drift.csv'}", verbose)

    log_step("Computing prediction drift", verbose)
    pred_drift = prediction_drift_report(reference_probabilities, current_probabilities)
    pred_drift_frame = pd.DataFrame([pred_drift])
    pred_drift_frame.to_csv(output_dir / "prediction_drift.csv", index=False)
    log_step(f"Wrote prediction drift report to {output_dir / 'prediction_drift.csv'}", verbose)

    labeled_metrics = None
    if label_column and label_column in current_data:
        log_step(f"Labels found in column '{label_column}'; computing labeled performance", verbose)
        labels = current_data[label_column].astype(int)
        labeled_metrics = challenge_score(labels, current_probabilities, threshold=threshold)
        labeled_metrics["rows_with_labels"] = int(labels.notna().sum())
        diagnostic_frame = pd.DataFrame(
            {
                "label": labels,
                "scored_model_oof_probability": current_probabilities,
            }
        )
        create_diagnostic_reports(diagnostic_frame, output_dir, threshold=threshold)
    else:
        log_step("No labels supplied; skipping true model degradation metrics", verbose)

    log_step("Assessing schema health and monitoring status", verbose)
    schema = schema_report(reference_input, score_input, label_column=label_column)
    status = overall_status(drift, pred_drift, labeled_metrics, baseline_metrics)

    log_step("Writing monitoring figures", verbose)
    plot_feature_drift(drift, figures_dir / "top_feature_drift.png")
    plot_prediction_distribution(reference_probabilities, current_probabilities, figures_dir / "prediction_distribution.png")

    shap_written = False
    if not skip_shap:
        log_step(f"Computing SHAP importance for current batch (sample={shap_sample})", verbose)
        compute_shap_reports(
            primary_pipeline(model),
            score_input,
            output_dir=output_dir,
            sample_size=shap_sample,
        )
        shap_written = True
    else:
        log_step("Skipping SHAP importance because --skip-shap was set", verbose)

    shap_stability = None
    current_shap_path = output_dir / "shap_feature_importance.csv"
    if baseline_shap_path is not None and current_shap_path.exists():
        log_step("Comparing scoring SHAP importance against training baseline", verbose)
        shap_stability = compare_shap_importance(
            baseline_path=baseline_shap_path,
            current_path=current_shap_path,
            output_dir=output_dir,
            top_n=shap_top_n,
        )

    log_step("Writing monitoring summary and markdown report", verbose)
    write_json(output_dir / "monitoring_summary.json", {"schema": schema, "prediction_drift": pred_drift, "status": status, "labeled_metrics": labeled_metrics, "baseline_metrics": baseline_metrics, "shap_stability": shap_stability})
    write_monitoring_report(
        output_dir=output_dir,
        schema=schema,
        prediction_drift=pred_drift,
        status=status,
        feature_drift=drift,
        labeled_metrics=labeled_metrics,
        baseline_metrics=baseline_metrics,
        shap_written=shap_written,
        shap_stability=shap_stability,
    )
    log_step("Monitoring artifact generation complete", verbose)
    return predictions
