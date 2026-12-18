import sys
import pandas as pd

sys.path.insert(0, "src")

from quantlab.risk_manager import RiskManager

data = pd.DataFrame(
    {
        "Close": [100, 102, 105, 108, 110, 107, 104, 98, 95, 100],
        "Signal": [1, 0, 0, 0, 0, 0, 0, 0, 0, 1],
    }
)

manager = RiskManager(stop_loss=0.05, take_profit=0.10, trailing_stop=0.05)

result = manager.generate_signals(data)

print("RISK MANAGEMENT RESULTS")
print(result)

shares = manager.calculate_position_size(
    capital=100000, entry_price=100, stop_price=95, risk_per_trade=0.01
)

print("\nPosition size:", shares)
