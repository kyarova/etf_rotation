import os


def create_data_path(etfs, start_date, end_date, horizon, data_path):
    etf_part = "_".join(etfs)
    start_str = start_date.replace('-', '')
    end_str = end_date.replace('-', '')
    filename = f"etf_prices_{etf_part}_{start_str}_{end_str}_h{horizon}.csv"

    return os.path.join(data_path, filename)


def reformat_raw_data(df):
    df_reformatted = df.stack(level=1)
    df_reformatted = df_reformatted.reset_index()
    df_reformatted.sort_values(['Ticker', 'Date'])

    return df_reformatted
