import pandas as pd

from .backtester import Backtester


class WalkForwardValidator:

    def __init__(self, train_size=0.7, backtester=None):

        if not 0 < train_size < 1:
            raise ValueError("Train size must be between 0 and 1")

        self.train_size = train_size
        self.backtester = backtester or Backtester()

    def validate(self, data, strategy_func, params=None):

        if data.empty:
            raise ValueError("Data cannot be empty")

        params = params or {}

        split = int(len(data) * self.train_size)

        if split < 2 or len(data) - split < 2:
            raise ValueError("Insufficient data")

        train_data = data.iloc[:split].copy()
        test_data = data.iloc[split:].copy()

        # Generate training signals.
        train_result = strategy_func(train_data.copy(), **params)

        # Generate test signals independently.
        test_result = strategy_func(test_data.copy(), **params)

        train_backtest = self.backtester.run_backtest(
            train_data, lambda df: strategy_func(df, **params)
        )

        test_backtest = self.backtester.run_backtest(
            test_data, lambda df: strategy_func(df, **params)
        )

        return {
            "training_metrics": train_backtest["metrics"],
            "testing_metrics": test_backtest["metrics"],
            "training_history": train_backtest["history"],
            "testing_history": test_backtest["history"],
        }
