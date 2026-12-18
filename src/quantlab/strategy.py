import pandas as pd
from .analytics import Analytics


class Strategy:

    # 1. Simple Moving Average Crossover
    @staticmethod
    def simple_moving_average_crossover(df, short_window=10, long_window=30):

        if short_window <= 0 or long_window <= 0:
            raise ValueError("Windows must be positive")

        if short_window >= long_window:
            raise ValueError("Short window must be smaller")

        df = df.copy()

        df["SMA_short"] = Analytics.calculate_moving_average(df, short_window)

        df["SMA_long"] = Analytics.calculate_moving_average(df, long_window)

        df["Signal"] = 0

        df.loc[df["SMA_short"] > df["SMA_long"], "Signal"] = 1

        df.loc[df["SMA_short"] < df["SMA_long"], "Signal"] = -1

        return df

    # 2. RSI Mean Reversion
    @staticmethod
    def rsi_mean_reversion(df, rsi_window=14, upper_bound=70, lower_bound=30):

        if rsi_window <= 0:
            raise ValueError("RSI window must be positive")

        if not 0 < lower_bound < upper_bound < 100:
            raise ValueError("Invalid RSI boundaries")

        df = df.copy()

        df["RSI"] = Analytics.calculate_rsi(df, rsi_window)

        df["Signal"] = 0

        df.loc[df["RSI"] < lower_bound, "Signal"] = 1

        df.loc[df["RSI"] > upper_bound, "Signal"] = -1

        return df

    # 3. EMA Crossover
    @staticmethod
    def ema_crossover(df, short_window=12, long_window=26):

        if short_window <= 0 or long_window <= 0:
            raise ValueError("Windows must be positive")

        if short_window >= long_window:
            raise ValueError("Short window must be smaller")

        df = df.copy()

        df["EMA_short"] = Analytics.calculate_ema(df, short_window)

        df["EMA_long"] = Analytics.calculate_ema(df, long_window)

        df["Signal"] = 0

        df.loc[df["EMA_short"] > df["EMA_long"], "Signal"] = 1

        df.loc[df["EMA_short"] < df["EMA_long"], "Signal"] = -1

        return df

    # 4. MACD Strategy
    @staticmethod
    def macd(df, fast=12, slow=26, signal_window=9):

        if min(fast, slow, signal_window) <= 0:
            raise ValueError("Periods must be positive")

        if fast >= slow:
            raise ValueError("Fast period must be smaller")

        df = df.copy()

        ema_fast = Analytics.calculate_ema(df, fast)
        ema_slow = Analytics.calculate_ema(df, slow)

        df["MACD"] = ema_fast - ema_slow

        df["MACD_Signal"] = df["MACD"].ewm(span=signal_window, adjust=False).mean()

        df["MACD_Histogram"] = df["MACD"] - df["MACD_Signal"]

        df["Signal"] = 0

        df.loc[df["MACD"] > df["MACD_Signal"], "Signal"] = 1

        df.loc[df["MACD"] < df["MACD_Signal"], "Signal"] = -1

        return df

    # 5. Bollinger Bands Strategy
    @staticmethod
    def bollinger_bands(df, window=20, num_std=2):

        if window <= 0 or num_std <= 0:
            raise ValueError("Invalid Bollinger parameters")

        df = df.copy()

        middle = df["Close"].rolling(window=window).mean()

        std = df["Close"].rolling(window=window).std()

        df["BB_Middle"] = middle

        df["BB_Upper"] = middle + num_std * std

        df["BB_Lower"] = middle - num_std * std

        df["Signal"] = 0

        df.loc[df["Close"] < df["BB_Lower"], "Signal"] = 1

        df.loc[df["Close"] > df["BB_Upper"], "Signal"] = -1

        return df

    # 6. Momentum Strategy
    @staticmethod
    def momentum(df, window=20):

        if window <= 0:
            raise ValueError("Window must be positive")

        df = df.copy()

        df["Momentum"] = df["Close"].pct_change(periods=window)

        df["Signal"] = 0

        df.loc[df["Momentum"] > 0, "Signal"] = 1

        df.loc[df["Momentum"] < 0, "Signal"] = -1

        return df
