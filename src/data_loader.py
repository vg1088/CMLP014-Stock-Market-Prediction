"""Dataset download and loading utilities."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import pandas as pd
import yfinance as yf

from src.config import DATA_DIR, DEFAULT_TICKER, KAGGLE_DATASET

logger = logging.getLogger("stock_market_prediction")


def download_kaggle_dataset(output_dir: Path | None = None) -> Path:
    """Download the Kaggle stock market dataset."""
    output_dir = output_dir or DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        KAGGLE_DATASET,
        "-p",
        str(output_dir),
        "--unzip",
    ]
    logger.info("Downloading dataset from Kaggle: %s", KAGGLE_DATASET)
    subprocess.run(command, check=True)
    return output_dir


def download_sample_data(
    tickers: list[str] | None = None,
    start: str = "2015-01-01",
    end: str = "2020-12-31",
    output_dir: Path | None = None,
) -> Path:
    """Fetch representative Nasdaq stock data when Kaggle credentials are unavailable."""
    output_dir = output_dir or DATA_DIR
    stocks_dir = output_dir / "stocks"
    stocks_dir.mkdir(parents=True, exist_ok=True)
    tickers = tickers or ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA"]

    combined_frames: list[pd.DataFrame] = []
    for ticker in tickers:
        logger.info("Downloading sample data for %s via yfinance", ticker)
        history = yf.download(
            ticker,
            start=start,
            end=end,
            progress=False,
            auto_adjust=False,
            multi_level_index=False,
        )
        if history.empty:
            logger.warning("No data returned for %s", ticker)
            continue

        history = history.reset_index()
        if isinstance(history.columns, pd.MultiIndex):
            history.columns = [
                str(col[-1] if isinstance(col, tuple) and col[-1] else col[0]).strip()
                for col in history.columns
            ]
        history.columns = [
            str(col).replace(" ", "").replace("_", "")
            for col in history.columns
        ]
        rename_map = {
            "AdjClose": "AdjClose",
            "Adj Close": "AdjClose",
        }
        history = history.rename(columns={k: v for k, v in rename_map.items() if k in history.columns})

        history["Ticker"] = ticker
        history.to_csv(stocks_dir / f"{ticker}.csv", index=False)
        combined_frames.append(history)

    if not combined_frames:
        raise RuntimeError("Failed to download sample stock data.")

    combined = pd.concat(combined_frames, ignore_index=True)
    combined_path = output_dir / "stock_market_dataset.csv"
    combined.to_csv(combined_path, index=False)
    logger.info("Saved combined dataset to %s", combined_path)
    return output_dir


def ensure_dataset(data_dir: Path | None = None, use_kaggle: bool = False) -> Path:
    """Ensure dataset exists locally, downloading if needed."""
    data_dir = data_dir or DATA_DIR
    combined_path = data_dir / "stock_market_dataset.csv"
    stocks_dir = data_dir / "stocks"

    if combined_path.exists() or stocks_dir.exists():
        logger.info("Dataset already present in %s", data_dir)
        return data_dir

    if use_kaggle:
        return download_kaggle_dataset(data_dir)

    logger.warning(
        "Kaggle dataset not found. Using yfinance fallback for sample Nasdaq stocks."
    )
    return download_sample_data(output_dir=data_dir)


def list_available_tickers(data_dir: Path | None = None) -> list[str]:
    data_dir = data_dir or DATA_DIR
    stocks_dir = data_dir / "stocks"
    if stocks_dir.exists():
        return sorted(path.stem for path in stocks_dir.glob("*.csv"))
    return []


def load_stock_data(ticker: str, data_dir: Path | None = None) -> pd.DataFrame:
    """Load OHLCV data for a single ticker."""
    data_dir = data_dir or DATA_DIR
    stocks_dir = data_dir / "stocks"
    ticker_path = stocks_dir / f"{ticker}.csv"

    if ticker_path.exists():
        df = pd.read_csv(ticker_path)
    else:
        combined_path = data_dir / "stock_market_dataset.csv"
        if not combined_path.exists():
            raise FileNotFoundError(
                f"No data found for ticker {ticker}. Run data download first."
            )
        df = pd.read_csv(combined_path)
        if "Ticker" in df.columns:
            df = df[df["Ticker"] == ticker].copy()
        if df.empty:
            raise ValueError(f"Ticker {ticker} not found in dataset.")

    df.columns = [
        str(col).strip().replace(" ", "").replace("_", "")
        for col in df.columns
    ]
    if "AdjClose" not in df.columns and "Adj Close" in df.columns:
        df = df.rename(columns={"Adj Close": "AdjClose"})
    date_col = "Date" if "Date" in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)
    df = df.rename(columns={date_col: "Date"})
    return df
