import sys

sys.path.insert(0, "src")

from quantlab.data_loader import DataLoader
from quantlab.strategy import Strategy
from quantlab.backtester import Backtester
from quantlab.visualization import Visualization

print("Downloading AAPL data...")

df = DataLoader.fetch_data("AAPL", period="1y")

print("Running SMA strategy...")

backtester = Backtester(initial_capital=1000000)

result = backtester.run_backtest(
    df, lambda x: Strategy.simple_moving_average_crossover(x, 10, 30)
)

history = result["history"]

print("\nGenerating charts...")

# Price and trading signals
fig1 = Visualization.plot_price_and_signals(history, "AAPL SMA Strategy")

fig1.write_html("data/price_signals.html")

# Portfolio growth
fig2 = Visualization.plot_portfolio(history)

fig2.write_html("data/portfolio_growth.html")

# Drawdown
fig3 = Visualization.plot_drawdown(history)

fig3.write_html("data/drawdown.html")

print("\nCharts generated successfully!")

print("Check the data folder:")
print("1. price_signals.html")
print("2. portfolio_growth.html")
print("3. drawdown.html")
