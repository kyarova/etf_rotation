import os

from sklearn.model_selection import train_test_split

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
SPLIT_DATE = '2022-01-01'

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
train_df = df_returns[df_returns['Date'] < SPLIT_DATE]
test_df = df_returns[df_returns['Date'] >= SPLIT_DATE]

X_train = train_df[FEATURES]
y_train = train_df['label']
X_test = test_df[FEATURES]
y_test = test_df['label']

for MODEL_TYPE in MODEL_TYPE_LIST:
    model = train_model(X_train, y_train, MODEL_TYPE, MODEL_PATH)
    test_model(model, X_test, y_test)

# Predict and select top ETFs
pred_probs = model.predict_proba(df_returns[FEATURES])[:, 1]
top_etfs = select_top_etfs(df_returns[FEATURES], pred_probs)

print("Top ETFs for next rotation:", top_etfs)

# Started with:
#     Accuracy: 0.490
#     Precision: 0.533
#     Recall: 0.628
#     ROC AUC: 0.476
