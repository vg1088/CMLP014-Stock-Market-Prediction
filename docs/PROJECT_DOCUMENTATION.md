# Project Documentation

## Overview

This project implements an AI-powered stock market forecasting system for the **CMLP014 – Stock Market Prediction** assignment. It predicts future closing prices using historical OHLCV (Open, High, Low, Close, Volume) data and engineered time-series features.

## Dataset

- **Source:** [Kaggle Stock Market Dataset](https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset)
- **Content:** Historical daily prices of Nasdaq-traded stocks and ETFs
- **Location:** `data/` folder

## Methodology

### Preprocessing
- Remove duplicate records and handle missing values
- Forward/backward fill price columns
- Chronological train/test split (80/20) to respect time-series order

### Feature Engineering
- Daily returns
- Moving averages (5, 10, 20 days)
- 10-day volatility
- 14-day RSI
- Lag features (1–3 days)
- Calendar features (day of week, month, quarter)

### Models
| Model | Type | Use Case |
| --- | --- | --- |
| Linear Regression | Baseline | Linear price relationships |
| Random Forest | Ensemble | Non-linear feature interactions |
| XGBoost | Gradient Boosting | High-accuracy tabular forecasting |
| LSTM | Deep Learning | Sequential time-series patterns |

### Evaluation Metrics
- **MAE** — Mean Absolute Error
- **RMSE** — Root Mean Squared Error
- **R²** — Coefficient of determination
- **MAPE** — Mean Absolute Percentage Error

## Key Findings

- Tree-based models (Random Forest, XGBoost) typically outperform linear regression on non-linear market patterns.
- LSTM captures temporal dependencies but requires more data and training time.
- Feature engineering (moving averages, RSI, lags) significantly improves forecasting accuracy.
- Stock prices are inherently noisy; models should be used for analytical support, not guaranteed investment decisions.

## Limitations

- Does not incorporate external factors (news sentiment, macroeconomic indicators)
- Assumes historical patterns continue into the future
- Single-ticker forecasting; no portfolio-level modeling
- LSTM performance depends on sufficient sequential data

## Future Improvements

- Integrate real-time market APIs
- Add sentiment analysis from financial news
- Implement multi-stock portfolio forecasting
- Deploy as a web-based analytics dashboard
