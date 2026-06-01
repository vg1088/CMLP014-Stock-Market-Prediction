"""Project configuration and path management."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"
FIGURES_DIR = RESULTS_DIR / "figures"
EVALUATION_DIR = RESULTS_DIR / "evaluation"
REPORTS_DIR = RESULTS_DIR / "reports"

KAGGLE_DATASET = "jacksoncrow/stock-market-dataset"
DEFAULT_TICKER = "AAPL"
TARGET_COLUMN = "Close"
DATE_COLUMN = "Date"

FEATURE_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Volume",
    "Return",
    "MA_5",
    "MA_10",
    "MA_20",
    "Volatility_10",
    "RSI_14",
    "Lag_1",
    "Lag_2",
    "Lag_3",
]

TEST_SIZE = 0.2
RANDOM_STATE = 42
LOOKBACK_WINDOW = 30

MODEL_NAMES = ["linear_regression", "random_forest", "xgboost", "lstm"]

for directory in (
    DATA_DIR,
    RESULTS_DIR,
    FIGURES_DIR,
    EVALUATION_DIR,
    REPORTS_DIR,
    MODELS_DIR,
):
    directory.mkdir(parents=True, exist_ok=True)
