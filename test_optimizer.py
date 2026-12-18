import sys
import pandas as pd
import numpy as np

sys.path.insert(0, "src")

from quantlab.optimizer import StrategyOptimizer
from quantlab.strategy import Strategy

# Generate sample market data
np.random.seed(42)

prices = 100 * np.exp(np.cumsum(np.random.normal(0.0005, 0.015, 300)))

data = pd.DataFrame({"Close": prices})

# Define parameter combinations
param_grid = {"short_window": [5, 10, 15, 20], "long_window": [30, 40, 50, 60]}

# Run optimization
optimizer = StrategyOptimizer()

result = optimizer.optimize(
    data=data,
    strategy_func=Strategy.simple_moving_average_crossover,
    param_grid=param_grid,
    metric="sharpe_ratio",
)

print("\nBEST PARAMETERS:")
print(result["best_params"])

print("\nBEST SHARPE RATIO:")
print(result["best_score"])

print("\nTOP 10 CONFIGURATIONS:")
print(result["results"].head(10))
