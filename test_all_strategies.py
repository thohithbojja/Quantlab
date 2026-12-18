import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "src")

from quantlab.strategy import Strategy

np.random.seed(42)

prices = 100 * np.exp(np.cumsum(np.random.normal(0.0005, 0.015, 300)))

df = pd.DataFrame({"Close": prices})

strategies = {
    "SMA": lambda d: Strategy.simple_moving_average_crossover(d, 10, 30),
    "RSI": lambda d: Strategy.rsi_mean_reversion(d),
    "EMA": lambda d: Strategy.ema_crossover(d),
    "MACD": lambda d: Strategy.macd(d),
    "Bollinger": lambda d: Strategy.bollinger_bands(d),
    "Momentum": lambda d: Strategy.momentum(d),
}

for name, strategy in strategies.items():

    result = strategy(df.copy())

    print(f"\n{name} Strategy")

    print("Latest Signal:", result["Signal"].iloc[-1])

    print("BUY signals:", (result["Signal"] == 1).sum())

    print("SELL signals:", (result["Signal"] == -1).sum())

print("\nAll strategies tested successfully!")
