"""LSTM time-series forecasting model."""

from __future__ import annotations

from pathlib import Path

import numpy as np


class LSTMForecastModel:
    name = "lstm"

    def __init__(self, lookback: int = 30, epochs: int = 25, batch_size: int = 32) -> None:
        self.lookback = lookback
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None

    def _build_model(self, input_shape: tuple[int, int]):
        from tensorflow.keras import Sequential
        from tensorflow.keras.layers import Dense, Dropout, LSTM

        model = Sequential(
            [
                LSTM(64, return_sequences=True, input_shape=input_shape),
                Dropout(0.2),
                LSTM(32),
                Dropout(0.2),
                Dense(16, activation="relu"),
                Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mse", metrics=["mae"])
        return model

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "LSTMForecastModel":
        self.model = self._build_model((X_train.shape[1], X_train.shape[2]))
        self.model.fit(
            X_train,
            y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=0.1,
            verbose=0,
        )
        return self

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("LSTM model has not been trained.")
        return self.model.predict(X_test, verbose=0).ravel()

    def save(self, path: Path) -> None:
        if self.model is None:
            raise RuntimeError("LSTM model has not been trained.")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save(path)
