import sys
import pandas as pd

sys.path.insert(0, "src")

from quantlab.data_loader import DataLoader
from quantlab.strategy import Strategy
from quantlab.backtester import Backtester
from quantlab.benchmark import Benchmark

print("Downloading AAPL data...")

df = DataLoader.fetch_data("AAPL", period="1y")

backtester = Backtester(initial_capital=1000000, transaction_cost=0.001)

print("\nRunning SMA strategy...")

strategy_result = backtester.run_backtest(
    df, lambda x: Strategy.simple_moving_average_crossover(x, 10, 30)
)

print("\nRunning Buy and Hold benchmark...")

benchmark_result = Benchmark.buy_and_hold(df)

print("\nPERFORMANCE COMPARISON:")

comparison = Benchmark.compare(strategy_result, benchmark_result)

print(comparison.to_string())
