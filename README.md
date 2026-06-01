# CMLP014 – Stock Market Prediction

## Repository Name
`stock-market-prediction-ml`

## Dataset
Kaggle Dataset: https://www.kaggle.com/datasets/jacksoncrow/stock-market-dataset

## Project Objective

Develop a Machine Learning model to predict stock market prices and trends using historical stock data and time-series forecasting techniques to support financial analysis and investment decision-making.

---

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

For detailed setup and execution instructions, see **[HOW_TO_RUN.md](HOW_TO_RUN.md)**.

---

## Technologies Used

- Python
- Scikit-learn
- TensorFlow
- Pandas
- NumPy
- XGBoost
- Matplotlib
- Seaborn
- Jupyter Notebook

---

## Project Structure

```text
stock-market-prediction-ml/
│
├── data/                          # Dataset storage (Kaggle or sample data)
│   ├── stocks/                    # Individual ticker CSV files
│   └── stock_market_dataset.csv   # Combined dataset
│
├── models/                        # Saved trained model checkpoints
│
├── results/
│   ├── figures/                   # EDA and prediction visualizations
│   ├── evaluation/                # Evaluation metrics (JSON)
│   └── reports/                   # Evaluation and EDA reports
│
├── notebooks/
│   └── exploratory_analysis.ipynb # Interactive EDA notebook
│
├── src/
│   ├── config.py                  # Project configuration
│   ├── data_loader.py             # Dataset download and loading
│   ├── preprocessing.py           # Data cleaning and splitting
│   ├── feature_engineering.py     # Time-series feature creation
│   ├── eda.py                     # Exploratory data analysis
│   ├── train.py                   # Model training pipeline
│   ├── evaluate.py                # Model evaluation and visualization
│   ├── utils.py                   # Shared utilities
│   └── models/
│       ├── sklearn_models.py      # Linear Regression, RF, XGBoost
│       └── lstm_model.py          # LSTM deep learning model
│
├── docs/
│   └── PROJECT_DOCUMENTATION.md   # Detailed project documentation
│
├── main.py                        # Main execution file
├── requirements.txt               # Python dependencies
├── HOW_TO_RUN.md                  # Step-by-step run instructions
└── README.md
```

---

## Models Implemented

| Model | Algorithm | Saved To |
| --- | --- | --- |
| Linear Regression | Scikit-learn | `models/{ticker}_linear_regression.joblib` |
| Random Forest | Scikit-learn | `models/{ticker}_random_forest.joblib` |
| XGBoost | XGBoost | `models/{ticker}_xgboost.joblib` |
| LSTM | TensorFlow/Keras | `models/{ticker}_lstm.keras` |

---

## Evaluation Metrics

- **MAE** (Mean Absolute Error)
- **RMSE** (Root Mean Squared Error)
- **R² Score**
- **MAPE** (Mean Absolute Percentage Error)

Results are saved to `results/evaluation/` and `results/reports/`.

---

## Milestones Completed

- [x] Milestone 1: Project setup and dataset preparation
- [x] Milestone 2: Data preprocessing and exploratory analysis
- [x] Milestone 3: Model development and training
- [x] Milestone 4: Model evaluation and results analysis

---

## Future Improvements

- Improve forecasting accuracy with additional features
- Integrate real-time stock market APIs
- Add sentiment analysis from financial news
- Optimize time-series prediction models
- Deploy as a financial analytics application
