"""Training pipeline for stock market forecasting models."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import LOOKBACK_WINDOW, MODELS_DIR
from src.models import LSTMForecastModel, build_sklearn_models
from src.preprocessing import build_lstm_sequences, normalize_features

logger = logging.getLogger("stock_market_prediction")


def train_sklearn_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    ticker: str,
) -> dict:
    X_train_scaled, X_test_scaled, scaler = normalize_features(X_train, X_test)
    joblib.dump(scaler, MODELS_DIR / f"{ticker}_scaler.joblib")

    trained_models: dict = {}
    for model in build_sklearn_models():
        logger.info("Training %s model", model.name)
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)
        model_path = MODELS_DIR / f"{ticker}_{model.name}.joblib"
        model.save(model_path)
        trained_models[model.name] = {
            "model": model,
            "predictions": predictions,
            "model_path": str(model_path),
        }
        logger.info("Saved %s to %s", model.name, model_path)

    return trained_models


def train_lstm_model(
    df: pd.DataFrame,
    feature_columns: list[str],
    ticker: str,
    lookback: int = LOOKBACK_WINDOW,
) -> dict:
    from src.config import TARGET_COLUMN

    dataset = df.dropna(subset=feature_columns + [TARGET_COLUMN]).copy()
    features = dataset[feature_columns].values
    target = dataset[TARGET_COLUMN].values

    split_index = int(len(features) * 0.8)
    train_features, test_features = features[:split_index], features[split_index:]
    train_target, test_target = target[:split_index], target[split_index:]

    X_train, y_train = build_lstm_sequences(train_features, train_target, lookback)
    X_test, y_test = build_lstm_sequences(test_features, test_target, lookback)

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Insufficient data to train LSTM sequences.")

    model = LSTMForecastModel(lookback=lookback)
    logger.info("Training LSTM model")
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    model_path = MODELS_DIR / f"{ticker}_lstm.keras"
    model.save(model_path)
    logger.info("Saved LSTM model to %s", model_path)

    return {
        "model": model,
        "predictions": predictions,
        "y_test": y_test,
        "model_path": str(model_path),
    }
