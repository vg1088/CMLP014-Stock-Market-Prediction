# How to Run the Stock Market Prediction Project

This guide explains how to set up the environment, download the dataset, and execute the full machine learning pipeline.

---

## 1. Prerequisites

- Python 3.10 or higher
- pip package manager
- (Optional) Kaggle account and API credentials for the official dataset

---

## 2. Clone the Repository

```bash
git clone <repository-url>
cd stock-market-prediction-ml
```

---

## 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

---

## 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 5. Download the Dataset

### Option A: Kaggle Dataset (Recommended)

1. Create a Kaggle account at https://www.kaggle.com
2. Go to **Account → Create New Token** to download `kaggle.json`
3. Place the file in:
   - Linux/macOS: `~/.kaggle/kaggle.json`
   - Windows: `C:\Users\<username>\.kaggle\kaggle.json`
4. Set permissions (Linux/macOS):

```bash
chmod 600 ~/.kaggle/kaggle.json
```

5. Run the pipeline with the Kaggle flag:

```bash
python main.py --use-kaggle
```

Dataset source: https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset

### Option B: Automatic Sample Data (No Kaggle Account)

If Kaggle credentials are not configured, the project automatically downloads representative Nasdaq stock data using `yfinance`:

```bash
python main.py
```

Sample data is saved under `data/stocks/` and combined into `data/stock_market_dataset.csv`.

---

## 6. Run the Full Pipeline

Execute the main script from the project root:

```bash
python main.py
```

### Optional Arguments

| Argument | Description | Default |
| --- | --- | --- |
| `--ticker AAPL` | Stock symbol to forecast | `AAPL` |
| `--use-kaggle` | Download from Kaggle instead of yfinance fallback | off |
| `--skip-lstm` | Skip LSTM training for faster runs | off |

Examples:

```bash
python main.py --ticker MSFT
python main.py --ticker GOOGL --skip-lstm
python main.py --use-kaggle --ticker AAPL
```

---

## 7. What the Pipeline Does

1. **Data loading** — Reads stock OHLCV data from `data/`
2. **Preprocessing** — Cleans missing values, duplicates, and invalid records
3. **Feature engineering** — Creates moving averages, RSI, lags, and volatility features
4. **EDA** — Generates exploratory plots in `results/figures/`
5. **Training** — Trains Linear Regression, Random Forest, XGBoost, and LSTM models
6. **Evaluation** — Computes MAE, RMSE, R², and MAPE metrics
7. **Output** — Saves models, metrics, and visualizations

---

## 8. Output Locations

| Output | Location |
| --- | --- |
| Trained models | `models/` |
| Prediction plots | `results/figures/` |
| Evaluation metrics (JSON) | `results/evaluation/` |
| Evaluation reports (Markdown) | `results/reports/` |
| EDA summary | `results/reports/` |

---

## 9. Run Exploratory Analysis Notebook (Optional)

```bash
jupyter notebook notebooks/exploratory_analysis.ipynb
```

---

## 10. Troubleshooting

| Issue | Solution |
| --- | --- |
| `kaggle: command not found` | Run `pip install kaggle` and ensure it is on your PATH |
| Kaggle authentication error | Verify `kaggle.json` path and permissions |
| TensorFlow import error | Install with `pip install tensorflow` |
| Out of memory during LSTM | Use `--skip-lstm` or reduce data range |
| Ticker not found | Check available tickers in `data/stocks/` |

---

## 11. Project Structure Reference

```text
stock-market-prediction-ml/
├── data/                  # Dataset storage
├── models/                # Saved model checkpoints
├── notebooks/             # Jupyter notebooks
├── results/
│   ├── figures/           # Output images
│   ├── evaluation/        # Metrics JSON files
│   └── reports/           # Generated reports
├── src/
│   ├── config.py          # Configuration
│   ├── data_loader.py     # Dataset download and loading
│   ├── preprocessing.py   # Cleaning and splitting
│   ├── feature_engineering.py
│   ├── eda.py             # Exploratory analysis
│   ├── train.py           # Model training
│   ├── evaluate.py        # Evaluation and visualization
│   └── models/            # Model definitions
├── docs/                  # Documentation
├── main.py                # Main execution file
├── requirements.txt
├── HOW_TO_RUN.md
└── README.md
```
