import pandas as pd
import numpy as np


def select_top_etfs(df, predictions, top_n=1):
    df['pred_prob'] = predictions
    last_date = df['Date'].max()
    latest = df[df['Date'] == last_date]
    top_etfs = latest.groupby('Ticker')['pred_prob'].mean().nlargest(top_n).index.tolist()
    return top_etfs
