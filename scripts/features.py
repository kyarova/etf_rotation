import pandas as pd


def calculate_returns(df, horizon):
    df['Return'] = df.groupby('Ticker')['Close'].shift(-horizon) / df['Close'] - 1
    return df


def add_rolling_features(df, windows):
    for window in windows:
        df[f'roll_mean_{window}'] = df.groupby('Ticker')['Close'].transform(lambda x: x.rolling(window).mean())
        df[f'roll_std_{window}'] = df.groupby('Ticker')['Close'].transform(lambda x: x.rolling(window).std())
    return df.dropna()
