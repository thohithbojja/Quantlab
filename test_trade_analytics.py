import sys
import pandas as pd

sys.path.insert(0, "src")

from quantlab.data_loader import DataLoader
from quantlab.strategy import Strategy
from quantlab.backtester import Backtester
from quantlab.trade_analytics import TradeAnalytics

print("Downloading AAPL data...")

df = DataLoader.fetch_data("AAPL", period="1y")

backtester = Backtester(initial_capital=1000000, transaction_cost=0.001)

print("\nRunning SMA strategy...")

result = backtester.run_backtest(
    df, lambda x: Strategy.simple_moving_average_crossover(x, 10, 30)
)

print("\nTRADE HISTORY:")
print(result["trades"].to_string(index=False))

print("\nTRADE ANALYTICS:")

metrics = TradeAnalytics.calculate_trade_metrics(result["trades"])

for name, value in metrics.items():
    print(f"{name}: {value}")
