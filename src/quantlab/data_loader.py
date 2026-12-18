import yfinance as yf
import pandas as pd


class DataLoader:

    @staticmethod
    def fetch_data(ticker, start=None, end=None, period=None, interval="1d"):

        if not ticker:
            raise ValueError("Ticker cannot be empty")

        if period is not None and (start is not None or end is not None):
            raise ValueError("Use period OR start/end, not both")

        if period is not None:
            data = yf.download(
                ticker,
                period=period,
                interval=interval,
                auto_adjust=True,
                progress=False,
            )
        else:
            data = yf.download(
                ticker,
                start=start,
                end=end,
                interval=interval,
                auto_adjust=True,
                progress=False,
            )

        if data.empty:
            raise ValueError(f"No data found for {ticker}")

        # Handle multi-level columns
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        return data

    @staticmethod
    def save_data(data, filename):
        data.to_csv(filename)

    @staticmethod
    def load_data(filename):
        return pd.read_csv(filename, index_col=0, parse_dates=True)
