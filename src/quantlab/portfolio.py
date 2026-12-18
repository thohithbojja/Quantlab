import pandas as pd
import numpy as np

from .analytics import Analytics


class PortfolioManager:

    def __init__(self, initial_capital=1000000.0):

        if initial_capital <= 0:
            raise ValueError("Initial capital must be positive")

        self.initial_capital = initial_capital

    def validate_weights(self, weights):

        if not weights:
            raise ValueError("Weights cannot be empty")

        if any(w < 0 for w in weights.values()):
            raise ValueError("Weights cannot be negative")

        if not np.isclose(sum(weights.values()), 1.0):
            raise ValueError("Weights must sum to 1")

    def equal_weights(self, tickers):

        if not tickers:
            raise ValueError("Tickers cannot be empty")

        return {ticker: 1.0 / len(tickers) for ticker in tickers}

    def calculate_portfolio_returns(self, prices, weights=None):

        if prices.empty:
            raise ValueError("Price data cannot be empty")

        if prices.isna().any().any():
            raise ValueError("Price data contains missing values")

        if (prices <= 0).any().any():
            raise ValueError("Prices must be positive")

        returns = prices.pct_change(fill_method=None).fillna(0)

        if weights is None:
            weights = self.equal_weights(prices.columns.tolist())

        self.validate_weights(weights)

        if set(weights) != set(prices.columns):
            raise ValueError("Weights must match price columns")

        weight_series = pd.Series(weights)

        portfolio_returns = (returns * weight_series).sum(axis=1)

        return portfolio_returns

    def calculate_portfolio_value(self, prices, weights=None):

        returns = self.calculate_portfolio_returns(prices, weights)

        portfolio_value = self.initial_capital * (1 + returns).cumprod()

        return portfolio_value

    def calculate_metrics(self, prices, weights=None):

        returns = self.calculate_portfolio_returns(prices, weights)

        calc_returns = returns.iloc[1:] if len(returns) > 1 else returns

        metrics = Analytics.calculate_metrics(calc_returns)

        metrics["initial_capital"] = self.initial_capital

        metrics["final_capital"] = self.initial_capital * (1 + returns).prod()

        return metrics

    def rebalance(self, prices, weights=None):

        if weights is None:
            weights = self.equal_weights(prices.columns.tolist())

        self.validate_weights(weights)

        latest_prices = prices.iloc[-1]

        portfolio_value = self.initial_capital

        allocation = {
            ticker: portfolio_value * weight for ticker, weight in weights.items()
        }

        shares = {
            ticker: allocation[ticker] / latest_prices[ticker] for ticker in weights
        }

        return pd.DataFrame(
            {
                "Weight": pd.Series(weights),
                "Allocation": pd.Series(allocation),
                "Shares": pd.Series(shares),
            }
        )
