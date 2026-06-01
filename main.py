#!/usr/bin/env python3
"""Main entry point for the Stock Market Prediction ML project."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEFAULT_TICKER, FEATURE_COLUMNS
from src.data_loader import ensure_dataset, list_available_tickers, load_stock_data
from src.eda import run_eda
from src.evaluate import (
    compare_model_metrics,
    evaluate_predictions,
    plot_predictions,
    save_evaluation_results,
)
from src.feature_engineering import engineer_features
from src.preprocessing import chronological_split, clean_stock_data
from src.train import train_lstm_model, train_sklearn_models
from src.utils import save_json, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stock Market Prediction ML Pipeline",
    )
    parser.add_argument(
        "--ticker",
        type=str,
        default=DEFAULT_TICKER,
        help="Stock ticker symbol to forecast (default: AAPL)",
    )
    parser.add_argument(
        "--use-kaggle",
        action="store_true",
        help="Download dataset from Kaggle (requires Kaggle API credentials)",
    )
    parser.add_argument(
        "--skip-lstm",
        action="store_true",
        help="Skip LSTM training to reduce runtime",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logger = setup_logging()
    logger.info("Starting Stock Market Prediction pipeline")

    ensure_dataset(use_kaggle=args.use_kaggle)
    available_tickers = list_available_tickers()
    ticker = args.ticker.upper()

    if available_tickers and ticker not in available_tickers:
        logger.warning(
            "Ticker %s not found. Falling back to %s",
            ticker,
            available_tickers[0],
        )
        ticker = available_tickers[0]

    logger.info("Processing ticker: %s", ticker)
    raw_df = load_stock_data(ticker)
    cleaned_df = clean_stock_data(raw_df)
    featured_df = engineer_features(cleaned_df)
    eda_summary = run_eda(featured_df, ticker)

    feature_columns = [col for col in FEATURE_COLUMNS if col in featured_df.columns]
    X_train, X_test, y_train, y_test = chronological_split(featured_df, feature_columns)

    sklearn_results = train_sklearn_models(X_train, X_test, y_train, y_test, ticker)
    metrics_list = []

    for model_name, result in sklearn_results.items():
        metrics = evaluate_predictions(y_test, result["predictions"], model_name, ticker)
        metrics_list.append(metrics)
        plot_predictions(y_test.values, result["predictions"], model_name, ticker)

    if not args.skip_lstm:
        try:
            lstm_result = train_lstm_model(featured_df, feature_columns, ticker)
            lstm_metrics = evaluate_predictions(
                lstm_result["y_test"],
                lstm_result["predictions"],
                "lstm",
                ticker,
            )
            metrics_list.append(lstm_metrics)
            plot_predictions(
                lstm_result["y_test"],
                lstm_result["predictions"],
                "lstm",
                ticker,
            )
        except Exception as exc:
            logger.warning("LSTM training skipped due to error: %s", exc)

    compare_model_metrics(metrics_list, ticker)
    save_evaluation_results(metrics_list, ticker)
    save_json(eda_summary, Path("results/reports") / f"{ticker}_eda_summary.json")

    logger.info("Pipeline completed successfully.")
    logger.info("Results saved under results/ and models/")


if __name__ == "__main__":
    main()
