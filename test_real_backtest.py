import sys
import pandas as pd

sys.path.insert(0, "src")

from quantlab.data_loader import DataLoader
from quantlab.strategy import Strategy
from quantlab.backtester import Backtester


def main():

    # Download real historical data
    print("Downloading AAPL data...")

    df = DataLoader.fetch_data("AAPL", period="1y")

    print("Downloaded:", len(df), "records")

    # Create backtester
    backtester = Backtester(initial_capital=1000000, transaction_cost=0.001)

    # Run SMA strategy
    print("\nRunning SMA Strategy...")

    sma_result = backtester.run_backtest(
        df, lambda x: Strategy.simple_moving_average_crossover(x, 10, 30)
    )

    print("\nSMA PERFORMANCE:")
    print(pd.Series(sma_result["metrics"]))

    # Run RSI strategy
    print("\nRunning RSI Strategy...")

    rsi_result = backtester.run_backtest(df, lambda x: Strategy.rsi_mean_reversion(x))

    print("\nRSI PERFORMANCE:")
    print(pd.Series(rsi_result["metrics"]))


if __name__ == "__main__":
    main()
