"""Model definitions for stock price forecasting."""

from __future__ import annotations

from abc import ABC, abstractmethod

import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor


class BaseForecastModel(ABC):
    name: str

    @abstractmethod
    def fit(self, X_train, y_train) -> "BaseForecastModel":
        raise NotImplementedError

    @abstractmethod
    def predict(self, X_test) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def save(self, path) -> None:
        raise NotImplementedError


class LinearRegressionModel(BaseForecastModel):
    name = "linear_regression"

    def __init__(self) -> None:
        self.model = LinearRegression()

    def fit(self, X_train, y_train) -> "LinearRegressionModel":
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X_test) -> np.ndarray:
        return self.model.predict(X_test)

    def save(self, path) -> None:
        joblib.dump(self.model, path)


class RandomForestModel(BaseForecastModel):
    name = "random_forest"

    def __init__(self, n_estimators: int = 200, random_state: int = 42) -> None:
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
        )

    def fit(self, X_train, y_train) -> "RandomForestModel":
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X_test) -> np.ndarray:
        return self.model.predict(X_test)

    def save(self, path) -> None:
        joblib.dump(self.model, path)


class XGBoostModel(BaseForecastModel):
    name = "xgboost"

    def __init__(self, random_state: int = 42) -> None:
        self.model = XGBRegressor(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="reg:squarederror",
            random_state=random_state,
            n_jobs=-1,
        )

    def fit(self, X_train, y_train) -> "XGBoostModel":
        self.model.fit(X_train, y_train)
        return self

    def predict(self, X_test) -> np.ndarray:
        return self.model.predict(X_test)

    def save(self, path) -> None:
        joblib.dump(self.model, path)


def build_sklearn_models() -> list[BaseForecastModel]:
    return [
        LinearRegressionModel(),
        RandomForestModel(),
        XGBoostModel(),
    ]
