import pandas as pd
import numpy as np

from quantlab.analytics import Analytics
from quantlab.strategy import Strategy
from quantlab.backtester import Backtester


def main():

    # Create sample price data
    dates = pd.date_range(start="2020-01-01", periods=100, freq="D")

    data = {"Close": [100 + (i * 0.5 + np.random.normal(0, 2)) for i in range(100)]}

    df = pd.DataFrame(data, index=dates)

    # Create Backtester object
    backtester = Backtester(initial_capital=1000000)

    # --------------------------------
    # SMA Crossover Strategy
    # --------------------------------

    print("\nRunning SMA Crossover Backtest...")

    result_sma = backtester.run_backtest(
        df, lambda d: Strategy.simple_moving_average_crossover(d, 10, 30)
    )

    print("\nSMA Results:")
    print(pd.Series(result_sma["metrics"]))

    # --------------------------------
    # RSI Mean Reversion Strategy
    # --------------------------------

    print("\nRunning RSI Mean Reversion Backtest...")

    result_rsi = backtester.run_backtest(df, lambda d: Strategy.rsi_mean_reversion(d))

    print("\nRSI Results:")
    print(pd.Series(result_rsi["metrics"]))


if __name__ == "__main__":
    main()
