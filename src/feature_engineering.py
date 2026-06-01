"""Feature engineering for stock price forecasting."""

import pandas as pd


def compute_rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window=window).mean()
    loss = (-delta.clip(upper=0)).rolling(window=window).mean()
    rs = gain / loss.replace(0, pd.NA)
    return 100 - (100 / (1 + rs))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create time-series and technical indicator features."""
    featured = df.copy()

    featured["Return"] = featured["Close"].pct_change()
    featured["MA_5"] = featured["Close"].rolling(window=5).mean()
    featured["MA_10"] = featured["Close"].rolling(window=10).mean()
    featured["MA_20"] = featured["Close"].rolling(window=20).mean()
    featured["Volatility_10"] = featured["Return"].rolling(window=10).std()
    featured["RSI_14"] = compute_rsi(featured["Close"], window=14)

    for lag in (1, 2, 3):
        featured[f"Lag_{lag}"] = featured["Close"].shift(lag)

    featured["DayOfWeek"] = featured["Date"].dt.dayofweek
    featured["Month"] = featured["Date"].dt.month
    featured["Quarter"] = featured["Date"].dt.quarter

    return featured
