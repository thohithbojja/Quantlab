import numpy as np
import pandas as pd


class Analytics:

    @staticmethod
    def calculate_returns(prices, method="simple"):
        prices = pd.Series(prices)

        if method == "simple":
            return prices.pct_change(fill_method=None)

        elif method == "log":
            if (prices.dropna() <= 0).any():
                raise ValueError("Prices must be positive")

            return np.log(prices / prices.shift(1))

        else:
            raise ValueError("Method must be simple or log")

    @staticmethod
    def calculate_moving_average(data, window, column="Close"):
        if window <= 0:
            raise ValueError("Window must be positive")

        prices = data[column] if isinstance(data, pd.DataFrame) else data

        return prices.rolling(window=window).mean()

    @staticmethod
    def calculate_ema(data, window, column="Close"):
        if window <= 0:
            raise ValueError("Window must be positive")

        prices = data[column] if isinstance(data, pd.DataFrame) else data

        return prices.ewm(span=window, adjust=False).mean()

    @staticmethod
    def calculate_rsi(data, window=14, column="Close"):
        prices = data[column] if isinstance(data, pd.DataFrame) else data

        delta = prices.diff()

        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()

        avg_loss = loss.ewm(alpha=1 / window, min_periods=window, adjust=False).mean()

        rs = avg_gain / avg_loss

        rsi = 100 - (100 / (1 + rs))

        rsi = rsi.mask(avg_loss.eq(0) & avg_gain.gt(0), 100)
        rsi = rsi.mask(avg_gain.eq(0) & avg_loss.gt(0), 0)
        rsi = rsi.mask(avg_gain.eq(0) & avg_loss.eq(0), 50)

        return rsi

    @staticmethod
    def calculate_volatility(returns, window=20, periods=252):
        return returns.rolling(window).std() * np.sqrt(periods)

    @staticmethod
    def calculate_max_drawdown(returns):
        wealth = (1 + returns).cumprod()

        # Include initial portfolio value of 1
        wealth = pd.concat([pd.Series([1.0]), wealth.reset_index(drop=True)])

        peak = wealth.cummax()
        drawdown = wealth / peak - 1

        return drawdown.min()

    @staticmethod
    def calculate_metrics(returns, risk_free_rate=0.0):
        returns = pd.Series(returns).dropna()

        if returns.empty:
            raise ValueError("Returns cannot be empty")

        wealth = (1 + returns).prod()

        total_return = wealth - 1
        annual_return = wealth ** (252 / len(returns)) - 1

        volatility = returns.std(ddof=1) * np.sqrt(252)

        annual_rf = (1 + risk_free_rate) ** (1 / 252) - 1
        excess_returns = returns - annual_rf

        daily_std = returns.std(ddof=1)

        sharpe = (
            excess_returns.mean() / daily_std * np.sqrt(252)
            if daily_std > 0
            else np.nan
        )

        downside = np.minimum(excess_returns, 0)

        downside_deviation = np.sqrt(np.mean(downside**2)) * np.sqrt(252)

        sortino = (
            excess_returns.mean() * 252 / downside_deviation
            if downside_deviation > 0
            else np.nan
        )

        drawdown = Analytics.calculate_max_drawdown(returns)

        return {
            "total_return": total_return,
            "annual_return": annual_return,
            "annual_volatility": volatility,
            "sharpe_ratio": sharpe,
            "sortino_ratio": sortino,
            "max_drawdown": drawdown,
        }
