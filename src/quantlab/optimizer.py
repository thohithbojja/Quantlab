import itertools
import pandas as pd

from .backtester import Backtester


class StrategyOptimizer:

    def __init__(self, backtester=None):
        self.backtester = backtester or Backtester()

    def optimize(self, data, strategy_func, param_grid, metric="sharpe_ratio"):

        if data.empty:
            raise ValueError("Data cannot be empty")

        if not param_grid:
            raise ValueError("Parameter grid cannot be empty")

        # Generate every parameter combination
        keys = list(param_grid.keys())

        combinations = list(itertools.product(*(param_grid[key] for key in keys)))

        results = []

        # Test every combination
        for combination in combinations:

            params = dict(zip(keys, combination))

            try:

                strategy = lambda df: strategy_func(df, **params)

                output = self.backtester.run_backtest(data, strategy)

                metrics = output["metrics"]

                score = float(metrics[metric])

                if pd.isna(score):
                    continue

                result = {**params, **metrics}

                results.append(result)

            except (ValueError, TypeError, KeyError):
                continue

        if not results:
            raise ValueError("No valid parameter combinations found")

        # Rank configurations
        results_df = pd.DataFrame(results)

        results_df = results_df.sort_values(by=metric, ascending=False).reset_index(
            drop=True
        )

        best_result = results_df.iloc[0]

        best_params = {key: best_result[key] for key in keys}

        return {
            "best_params": best_params,
            "best_score": best_result[metric],
            "results": results_df,
        }
