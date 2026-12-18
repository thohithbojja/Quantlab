import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "src")

from quantlab.portfolio import PortfolioManager

np.random.seed(42)

dates = pd.date_range("2025-01-01", periods=252)

prices = pd.DataFrame(
    {
        "AAPL": 100 * np.cumprod(1 + np.random.normal(0.0005, 0.015, 252)),
        "MSFT": 200 * np.cumprod(1 + np.random.normal(0.0007, 0.012, 252)),
        "GOOGL": 150 * np.cumprod(1 + np.random.normal(0.0004, 0.018, 252)),
    },
    index=dates,
)

manager = PortfolioManager(1000000)

weights = manager.equal_weights(["AAPL", "MSFT", "GOOGL"])

print("\nPORTFOLIO WEIGHTS:")
print(weights)

print("\nPORTFOLIO METRICS:")
print(manager.calculate_metrics(prices, weights))

print("\nPORTFOLIO VALUE:")
print(manager.calculate_portfolio_value(prices, weights).tail())

print("\nPORTFOLIO ALLOCATION:")
print(manager.rebalance(prices, weights))
