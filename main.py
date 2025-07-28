import os
import pandas as pd
from scripts.data_loader import load_data, fetch_etfs_prices_bulk
from scripts.features import add_rolling_features, calculate_returns
from scripts.model import prepare_labels, train_model, predict, test_model
from scripts.strategy import select_top_etfs
from scripts.utils import reformat_raw_data, create_data_path


# Config
MODEL_PATH = 'models/model.pkl'
HORIZON = 63  # Prediction horizon (ex weekends and holidays). Examples: 3 months = 63, 6 months = 126
WINDOWS = [5, 20, 60]
FEATURES = [f'roll_mean_{w}' for w in WINDOWS] + [f'roll_std_{w}' for w in WINDOWS]
THRESHOLD = 0 # Any row where horizon return > threshold (e.g. 0.5% use 0.005) will get a label of 1 in the model
MODEL_TYPE_LIST = ['random_forest', 'gradient_boosting', 'logistic_regression'] # Options: random_forest, gradient_boosting, logistic_regression

ETFS_TO_FETCH = [
    "SPY",  # S&P 500
    "IVV",  # S&P 500
    "VTI",  # Total US Market
    "QQQ",  # Nasdaq-100
    "DIA",  # Dow Jones Industrial Average
    "IWM",  # Russell 2000
    "EFA",  # EAFE (Europe, Australasia, Far East)
    "XLF",  # Financials
    "XLK",  # Technology
    "XLE",  # Energy
    "XLV",  # Healthcare
    "XLY"   # Consumer Discretionary
]
START_DATE = '2005-01-01'
END_DATE = '2025-01-01'

# Read from cache option
CACHE = True

# Create raw data path and file name based on the user input for config
DATA_PATH = create_data_path(ETFS_TO_FETCH, START_DATE, END_DATE, HORIZON, 'data/raw')

# Load data
if CACHE and os.path.exists(DATA_PATH):
    print("Reading data from cache.")
    df = load_data(DATA_PATH)
else:
    print("Pulling data from Yahoo Finance.")
    # Download data for multiple tickers at once to reduce number of requests
    df = fetch_etfs_prices_bulk(ETFS_TO_FETCH, START_DATE, END_DATE, DATA_PATH)

df_reformatted = reformat_raw_data(df)

df_returns = calculate_returns(df_reformatted, HORIZON)
df_returns = add_rolling_features(df_returns, WINDOWS)
df_returns = prepare_labels(df_returns, return_col='Return', threshold=THRESHOLD)

# Create a model
df_returns = df_returns.sort_values('Date')
min_date = df_returns['Date'].min()
max_date = df_returns['Date'].max()

# Setup manual split
# Sliding window: 10 years total = 8 train + 2 test
total_window_years = 10
train_years = 8
test_years = 2
shift_months = 12

current_start = min_date
results = []
backtest_inputs = []

while current_start + pd.DateOffset(years=total_window_years) <= max_date:

    train_end = current_start + pd.DateOffset(years=train_years)
    test_end = current_start + pd.DateOffset(years=total_window_years)

    train_df = df_returns[(df_returns['Date'] >= current_start) & (df_returns['Date'] < train_end)]
    test_df = df_returns[(df_returns['Date'] >= train_end) & (df_returns['Date'] < test_end)]

    if len(train_df) == 0 or len(test_df) == 0:
        print(f"Skipping window starting {current_start.date()} due to insufficient data.")
        current_start += pd.DateOffset(months=shift_months)
        continue

    print(
        f"\nTraining on: {current_start.date()} to {train_end.date()}, Testing on: {train_end.date()} to {test_end.date()}")

    X_train = train_df[FEATURES]
    y_train = train_df['label']
    X_test = test_df[FEATURES]
    y_test = test_df['label']

    for MODEL_TYPE in MODEL_TYPE_LIST:
        model = train_model(X_train, y_train, MODEL_TYPE, MODEL_PATH)

        print(f"Testing {MODEL_TYPE} model...")
        test_model(model, X_test, y_test)

        pred_probs = model.predict_proba(X_test)[:, 1]

        top_etfs, etf_prob_df = select_top_etfs(test_df, pred_probs, top_n=3)

        print(f"Top ETFs ({MODEL_TYPE}) for window starting {current_start.date()}:", top_etfs)
        print(etf_prob_df)

        for _, row in etf_prob_df.iterrows():
            results.append({
                'model_type': MODEL_TYPE,
                'window_start': current_start,
                'train_end': train_end,
                'test_end': test_end,
                'Ticker': row['Ticker'],
                'pred_prob': row['pred_prob'],
                'is_top': row['Ticker'] in top_etfs
            })

    current_start += pd.DateOffset(months=shift_months)

# Save detailed ETF prediction results
results_df = pd.DataFrame(results)
results_df.to_csv('results/model_etf_predictions_results.csv', index=False)

print('Done')

