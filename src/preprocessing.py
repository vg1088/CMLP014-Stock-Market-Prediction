"""Data cleaning and train/test splitting."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import FEATURE_COLUMNS, RANDOM_STATE, TARGET_COLUMN, TEST_SIZE

logger = logging.getLogger("stock_market_prediction")


def clean_stock_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values, duplicates, and invalid price records."""
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates(subset=["Date"])
    cleaned = cleaned.sort_values("Date").reset_index(drop=True)

    price_cols = [col for col in ["Open", "High", "Low", "Close", "AdjClose"] if col in cleaned.columns]
    for col in price_cols:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if "Volume" in cleaned.columns:
        cleaned["Volume"] = pd.to_numeric(cleaned["Volume"], errors="coerce")

    cleaned[price_cols] = cleaned[price_cols].ffill().bfill()
    if "Volume" in cleaned.columns:
        cleaned["Volume"] = cleaned["Volume"].fillna(cleaned["Volume"].median())

    cleaned = cleaned.dropna(subset=[TARGET_COLUMN])
    cleaned = cleaned[cleaned[TARGET_COLUMN] > 0]

    logger.info("Cleaned dataset shape: %s", cleaned.shape)
    return cleaned


def normalize_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )
    return X_train_scaled, X_test_scaled, scaler


def chronological_split(
    df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    test_size: float = TEST_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    feature_columns = feature_columns or FEATURE_COLUMNS
    available_features = [col for col in feature_columns if col in df.columns]
    dataset = df.dropna(subset=available_features + [TARGET_COLUMN]).copy()

    split_index = int(len(dataset) * (1 - test_size))
    train_df = dataset.iloc[:split_index]
    test_df = dataset.iloc[split_index:]

    X_train = train_df[available_features]
    X_test = test_df[available_features]
    y_train = train_df[TARGET_COLUMN]
    y_test = test_df[TARGET_COLUMN]

    logger.info(
        "Train size: %d | Test size: %d | Features: %d",
        len(X_train),
        len(X_test),
        len(available_features),
    )
    return X_train, X_test, y_train, y_test


def random_split(
    df: pd.DataFrame,
    feature_columns: list[str] | None = None,
    test_size: float = TEST_SIZE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    feature_columns = feature_columns or FEATURE_COLUMNS
    available_features = [col for col in feature_columns if col in df.columns]
    dataset = df.dropna(subset=available_features + [TARGET_COLUMN]).copy()

    X = dataset[available_features]
    y = dataset[TARGET_COLUMN]
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=RANDOM_STATE,
        shuffle=False,
    )


def build_lstm_sequences(
    features: np.ndarray,
    target: np.ndarray,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray]:
    X_seq, y_seq = [], []
    for index in range(lookback, len(features)):
        X_seq.append(features[index - lookback : index])
        y_seq.append(target[index])
    return np.array(X_seq), np.array(y_seq)
