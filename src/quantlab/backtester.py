import numpy as np
import pandas as pd

from .analytics import Analytics


class Backtester:

    def __init__(
        self,
        initial_capital=1000000.0,
        transaction_cost=0.001,
        position_size=1.0,
        slippage=0.001,
    ):

        if initial_capital <= 0:
            raise ValueError("Initial capital must be positive")

        if not 0 <= transaction_cost < 1:
            raise ValueError("Invalid transaction cost")

        if not 0 < position_size <= 1:
            raise ValueError("Invalid position size")

        if not 0 <= slippage < 1:
            raise ValueError("Invalid slippage")

        self.initial_capital = initial_capital
        self.transaction_cost = transaction_cost
        self.position_size = position_size
        self.slippage = slippage

    def run_backtest(self, data, strategy_func):

        if data.empty or "Close" not in data.columns:
            raise ValueError("Invalid market data")

        df = strategy_func(data.copy())

        if "Signal" not in df.columns:
            raise ValueError("Signal column missing")

        if df["Close"].isna().any() or (df["Close"] <= 0).any():
            raise ValueError("Invalid prices")

        if not df["Signal"].isin([-1, 0, 1]).all():
            raise ValueError("Invalid signals")

        # Signals execute on the following period; 0 holds the previous position.
        target_position = (
            df["Signal"]
            .astype(float)
            .replace(0.0, np.nan)
            .ffill()
            .fillna(0.0)
            .replace(-1.0, 0.0)
        )
        df["Position"] = target_position.shift(1).fillna(0.0).astype(int)

        cash = self.initial_capital
        shares = 0.0

        portfolio_values = []
        cash_history = []
        shares_history = []
        trades = []

        previous_position = 0

        for i in range(len(df)):

            market_price = float(df["Close"].iloc[i])
            target = int(df["Position"].iloc[i])

            if target != previous_position:

                # Close existing position.
                if shares > 0:

                    execution_price = market_price * (1 - self.slippage)

                    proceeds = shares * execution_price
                    cost = proceeds * self.transaction_cost

                    cash += proceeds - cost

                    trades.append(
                        {
                            "date": df.index[i],
                            "type": "SELL",
                            "price": execution_price,
                            "shares": shares,
                            "cost": cost,
                        }
                    )

                    shares = 0.0

                # Open new long position.
                if target == 1:

                    execution_price = market_price * (1 + self.slippage)

                    investment = cash * self.position_size

                    shares = investment / (
                        execution_price * (1 + self.transaction_cost)
                    )

                    purchase_value = shares * execution_price
                    cost = purchase_value * self.transaction_cost

                    cash -= purchase_value + cost
                    if cash < 0 and abs(cash) < 1e-9:
                        cash = 0.0

                    trades.append(
                        {
                            "date": df.index[i],
                            "type": "BUY",
                            "price": execution_price,
                            "shares": shares,
                            "cost": cost,
                        }
                    )

                previous_position = target

            portfolio_value = cash + shares * market_price

            portfolio_values.append(portfolio_value)
            cash_history.append(cash)
            shares_history.append(shares)

        df["Cash"] = cash_history
        df["Shares"] = shares_history
        df["Portfolio_Value"] = portfolio_values

        df["Unrealized_Position_Value"] = df["Shares"] * df["Close"]

        df["Net_Return"] = df["Portfolio_Value"].pct_change().fillna(0)

        calc_returns = (
            df["Portfolio_Value"].pct_change().dropna()
            if len(df) > 1
            else df["Net_Return"]
        )
        metrics = Analytics.calculate_metrics(calc_returns)

        metrics["initial_capital"] = self.initial_capital
        metrics["final_capital"] = portfolio_values[-1]
        metrics["total_trades"] = len(trades)

        return {"history": df, "trades": pd.DataFrame(trades), "metrics": metrics}
