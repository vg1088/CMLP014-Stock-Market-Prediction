"""Exploratory data analysis and visualization."""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, TARGET_COLUMN
from src.utils import save_figure

logger = logging.getLogger("stock_market_prediction")


def run_eda(df: pd.DataFrame, ticker: str) -> dict:
    """Generate EDA summaries and plots."""
    summary = {
        "ticker": ticker,
        "rows": int(len(df)),
        "date_range": {
            "start": str(df["Date"].min()),
            "end": str(df["Date"].max()),
        },
        "missing_values": df.isna().sum().to_dict(),
        "price_stats": df[TARGET_COLUMN].describe().to_dict(),
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"{ticker} Stock Market Exploratory Analysis", fontsize=14)

    axes[0, 0].plot(df["Date"], df[TARGET_COLUMN], color="#1f77b4")
    axes[0, 0].set_title("Closing Price Trend")
    axes[0, 0].set_xlabel("Date")
    axes[0, 0].set_ylabel("Close Price")

    if "Volume" in df.columns:
        axes[0, 1].bar(df["Date"], df["Volume"], width=1.0, color="#ff7f0e", alpha=0.7)
        axes[0, 1].set_title("Trading Volume")
        axes[0, 1].set_xlabel("Date")
        axes[0, 1].set_ylabel("Volume")

    if "Return" in df.columns:
        axes[1, 0].hist(df["Return"].dropna(), bins=40, color="#2ca02c", alpha=0.8)
        axes[1, 0].set_title("Daily Return Distribution")
        axes[1, 0].set_xlabel("Return")
        axes[1, 0].set_ylabel("Frequency")

    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    corr_cols = [col for col in numeric_cols if col in df.columns][:8]
    corr = df[corr_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=axes[1, 1])
    axes[1, 1].set_title("Feature Correlation Heatmap")

    plt.tight_layout()
    save_figure(fig, FIGURES_DIR / f"{ticker}_eda.png")
    logger.info("Saved EDA figure to results/figures/%s_eda.png", ticker)
    return summary
