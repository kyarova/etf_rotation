import pandas as pd
import numpy as np

def select_top_etfs(df, predictions, top_n=1):
    df = df.copy().reset_index()
    df['pred_prob'] = predictions
    last_date = df['Date'].max()
    latest = df[df['Date'] == last_date]

    etf_probs = latest.groupby('Ticker')['pred_prob'].mean().reset_index()
    etf_probs = etf_probs.sort_values(by='pred_prob', ascending=False).reset_index(drop=True)

    top_etfs = etf_probs.head(top_n)['Ticker'].tolist()

    return top_etfs, etf_probs
