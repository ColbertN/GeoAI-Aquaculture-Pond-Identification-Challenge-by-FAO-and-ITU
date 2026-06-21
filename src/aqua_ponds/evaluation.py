from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from aqua_ponds.config import DEFAULT_THRESHOLD


def _probability_columns(oof_predictions: pd.DataFrame) -> list[str]:
    return [col for col in oof_predictions.columns if col.endswith("_oof_probability")]


def _model_name(probability_column: str) -> str:
    return probability_column.removesuffix("_oof_probability")


def _markdown_table(frame: pd.DataFrame) -> str:
    display = frame.copy()
    for col in display.columns:
        if pd.api.types.is_float_dtype(display[col]):
            display[col] = display[col].map(lambda value: f"{value:.5f}")
    headers = list(display.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in display.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in headers) + " |")
    return "\n".join(lines)


def plot_confusion_matrix(
    matrix: np.ndarray,
    output_path: Path,
    model_name: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row_totals = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_totals, out=np.zeros_like(matrix, dtype=float), where=row_totals != 0)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    labels = ["Other (0)", "Pond (1)"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(f"{model_name} Confusion Matrix")

    threshold = matrix.max() / 2.0 if matrix.size else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            color = "white" if matrix[i, j] > threshold else "black"
            ax.text(
                j,
                i,
                f"{matrix[i, j]}\n({normalized[i, j]:.1%})",
                ha="center",
                va="center",
                color=color,
                fontsize=12,
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_roc_curves(
    y_true: pd.Series,
    oof_predictions: pd.DataFrame,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 6))

    for probability_column in _probability_columns(oof_predictions):
        model_name = _model_name(probability_column)
        probabilities = oof_predictions[probability_column].astype(float)
        fpr, tpr, _ = roc_curve(y_true, probabilities)
        auc = roc_auc_score(y_true, probabilities)
        ax.plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC={auc:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Random")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC Curve Comparison")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_precision_recall_curves(
    y_true: pd.Series,
    oof_predictions: pd.DataFrame,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    positive_rate = float(pd.Series(y_true).mean())

    for probability_column in _probability_columns(oof_predictions):
        model_name = _model_name(probability_column)
        probabilities = oof_predictions[probability_column].astype(float)
        precision, recall, _ = precision_recall_curve(y_true, probabilities)
        ap = average_precision_score(y_true, probabilities)
        ax.plot(recall, precision, linewidth=2, label=f"{model_name} (AP={ap:.4f})")

    ax.axhline(positive_rate, linestyle="--", color="gray", linewidth=1, label=f"Baseline={positive_rate:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve Comparison")
    ax.legend(loc="lower left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def plot_probability_histogram(
    y_true: pd.Series,
    probabilities: pd.Series,
    output_path: Path,
    model_name: str,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    y_true = pd.Series(y_true).reset_index(drop=True)
    probabilities = pd.Series(probabilities).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.hist(
        probabilities[y_true == 0],
        bins=30,
        alpha=0.65,
        label="Other (0)",
        color="#4c78a8",
        density=True,
    )
    ax.hist(
        probabilities[y_true == 1],
        bins=30,
        alpha=0.65,
        label="Pond (1)",
        color="#f58518",
        density=True,
    )
    ax.axvline(DEFAULT_THRESHOLD, linestyle="--", color="black", linewidth=1.3, label="0.5 threshold")
    ax.set_xlabel("Predicted pond probability")
    ax.set_ylabel("Density")
    ax.set_title(f"{model_name} OOF Probability Distribution")
    ax.legend()
    ax.grid(alpha=0.20)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def create_diagnostic_reports(
    oof_predictions: pd.DataFrame,
    output_dir: Path,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    if "label" not in oof_predictions:
        raise ValueError("OOF predictions must include a 'label' column.")

    probability_columns = _probability_columns(oof_predictions)
    if not probability_columns:
        raise ValueError("No '*_oof_probability' columns found in OOF predictions.")

    y_true = oof_predictions["label"].astype(int)
    rows = []
    report_sections = [
        "# Model Diagnostics",
        "",
        f"All thresholded metrics use the challenge-required default threshold of `{threshold}`.",
        "",
    ]

    for probability_column in probability_columns:
        model_name = _model_name(probability_column)
        probabilities = oof_predictions[probability_column].astype(float)
        predictions = (probabilities >= threshold).astype(int)

        matrix = confusion_matrix(y_true, predictions, labels=[0, 1])
        report = pd.DataFrame(
            classification_report(
                y_true,
                predictions,
                labels=[0, 1],
                target_names=["other_0", "pond_1"],
                output_dict=True,
                zero_division=0,
            )
        ).T
        report.to_csv(output_dir / f"classification_report_{model_name}.csv")
        pd.DataFrame(
            matrix,
            index=["actual_other_0", "actual_pond_1"],
            columns=["pred_other_0", "pred_pond_1"],
        ).to_csv(output_dir / f"confusion_matrix_{model_name}.csv")

        plot_confusion_matrix(matrix, figures_dir / f"confusion_matrix_{model_name}.png", model_name)
        plot_probability_histogram(
            y_true,
            probabilities,
            figures_dir / f"probability_histogram_{model_name}.png",
            model_name,
        )

        rows.append(
            {
                "model": model_name,
                "threshold": threshold,
                "accuracy": accuracy_score(y_true, predictions),
                "balanced_accuracy": balanced_accuracy_score(y_true, predictions),
                "precision": precision_score(y_true, predictions, zero_division=0),
                "recall": recall_score(y_true, predictions, zero_division=0),
                "f1": f1_score(y_true, predictions, zero_division=0),
                "roc_auc": roc_auc_score(y_true, probabilities),
                "average_precision": average_precision_score(y_true, probabilities),
                "true_negatives": int(matrix[0, 0]),
                "false_positives": int(matrix[0, 1]),
                "false_negatives": int(matrix[1, 0]),
                "true_positives": int(matrix[1, 1]),
            }
        )

        report_sections.extend(
            [
                f"## {model_name}",
                "",
                "Classification report:",
                "",
                _markdown_table(report.reset_index().rename(columns={"index": "class"})),
                "",
                "Confusion matrix:",
                "",
                _markdown_table(
                    pd.DataFrame(
                        matrix,
                        index=["actual_other_0", "actual_pond_1"],
                        columns=["pred_other_0", "pred_pond_1"],
                    )
                    .reset_index()
                    .rename(columns={"index": "actual"}),
                ),
                "",
                f"![{model_name} confusion matrix](figures/confusion_matrix_{model_name}.png)",
                "",
                f"![{model_name} probability histogram](figures/probability_histogram_{model_name}.png)",
                "",
            ]
        )

    summary = pd.DataFrame(rows).sort_values("f1", ascending=False)
    summary.to_csv(output_dir / "diagnostics_summary.csv", index=False)
    plot_roc_curves(y_true, oof_predictions, figures_dir / "roc_curve_comparison.png")
    plot_precision_recall_curves(y_true, oof_predictions, figures_dir / "precision_recall_curve_comparison.png")

    report_sections.insert(4, "## Summary")
    report_sections.insert(5, "")
    report_sections.insert(6, _markdown_table(summary))
    report_sections.insert(7, "")
    report_sections.extend(
        [
            "## Curve Comparisons",
            "",
            "![ROC curve comparison](figures/roc_curve_comparison.png)",
            "",
            "![Precision-recall curve comparison](figures/precision_recall_curve_comparison.png)",
            "",
        ]
    )
    (output_dir / "model_diagnostics.md").write_text("\n".join(report_sections), encoding="utf-8")
    return summary

