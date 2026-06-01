"""Model evaluation and result visualization."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import EVALUATION_DIR, FIGURES_DIR, REPORTS_DIR
from src.utils import compute_regression_metrics, save_figure, save_json

logger = logging.getLogger("stock_market_prediction")


def evaluate_predictions(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    ticker: str,
) -> dict:
    metrics = compute_regression_metrics(np.asarray(y_true), np.asarray(y_pred))
    metrics["model"] = model_name
    metrics["ticker"] = ticker
    logger.info(
        "%s metrics | MAE: %.4f | RMSE: %.4f | R2: %.4f",
        model_name,
        metrics["MAE"],
        metrics["RMSE"],
        metrics["R2"],
    )
    return metrics


def plot_predictions(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray,
    model_name: str,
    ticker: str,
) -> Path:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(y_true, label="Actual", color="#1f77b4", linewidth=1.5)
    ax.plot(y_pred, label="Predicted", color="#d62728", linewidth=1.5, alpha=0.85)
    ax.set_title(f"{ticker} - {model_name.replace('_', ' ').title()} Forecast")
    ax.set_xlabel("Time Index")
    ax.set_ylabel("Close Price")
    ax.legend()
    ax.grid(alpha=0.3)

    output_path = FIGURES_DIR / f"{ticker}_{model_name}_predictions.png"
    save_figure(fig, output_path)
    return output_path


def compare_model_metrics(metrics_list: list[dict], ticker: str) -> Path:
    comparison = pd.DataFrame(metrics_list)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"{ticker} Model Comparison")

    for axis, metric in zip(axes, ["MAE", "RMSE", "R2"]):
        axis.bar(comparison["model"], comparison[metric], color="#4c72b0")
        axis.set_title(metric)
        axis.tick_params(axis="x", rotation=25)

    output_path = FIGURES_DIR / f"{ticker}_model_comparison.png"
    save_figure(fig, output_path)
    return output_path


def save_evaluation_results(metrics_list: list[dict], ticker: str) -> Path:
    output_path = EVALUATION_DIR / f"{ticker}_evaluation_metrics.json"
    save_json({"ticker": ticker, "models": metrics_list}, output_path)

    report_path = REPORTS_DIR / f"{ticker}_evaluation_report.md"
    lines = [
        f"# Evaluation Report - {ticker}",
        "",
        "| Model | MAE | RMSE | R² | MAPE (%) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for metrics in metrics_list:
        lines.append(
            f"| {metrics['model']} | {metrics['MAE']:.4f} | "
            f"{metrics['RMSE']:.4f} | {metrics['R2']:.4f} | {metrics['MAPE']:.2f} |"
        )

    best_model = min(metrics_list, key=lambda item: item["RMSE"])
    lines.extend(
        [
            "",
            "## Best Model",
            f"- **Model:** {best_model['model']}",
            f"- **RMSE:** {best_model['RMSE']:.4f}",
            f"- **R²:** {best_model['R2']:.4f}",
            "",
            "## Observations",
            "- Lower MAE and RMSE indicate better price forecasting accuracy.",
            "- R² close to 1.0 suggests strong explanatory power on the test set.",
            "- LSTM captures sequential patterns; tree-based models handle non-linear feature interactions.",
        ]
    )
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Saved evaluation report to %s", report_path)
    return output_path
