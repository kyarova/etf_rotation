import yfinance as yf
import pandas as pd
import os


def fetch_etfs_prices_bulk(etfs, start_date, end_date, save_path):
    df = yf.download(etfs, start=start_date, end=end_date)
    df.to_csv(save_path)
    print(f"Data saved to {save_path}")
    return df


def load_data(filepath):
    df = pd.read_csv(filepath, header=[0, 1], index_col=0, parse_dates=True)
    return df
