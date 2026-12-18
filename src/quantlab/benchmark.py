import pandas as pd
from .analytics import Analytics


class Benchmark:

    @staticmethod
    def buy_and_hold(
        data, initial_capital=1000000.0, transaction_cost=0.0, slippage=0.0
    ):

        if data.empty or "Close" not in data.columns:
            raise ValueError("Invalid market data")

        if initial_capital <= 0:
            raise ValueError("Initial capital must be positive")

        if not 0 <= transaction_cost < 1:
            raise ValueError("Invalid transaction cost")

        if not 0 <= slippage < 1:
            raise ValueError("Invalid slippage")

        df = data.copy()

        if df["Close"].isna().any() or (df["Close"] <= 0).any():
            raise ValueError("Invalid prices")

        entry_price = float(df["Close"].iloc[0]) * (1 + slippage)
        shares = initial_capital / (entry_price * (1 + transaction_cost))
        purchase_value = shares * entry_price
        cost = purchase_value * transaction_cost
        cash = initial_capital - (purchase_value + cost)
        if cash < 0 and abs(cash) < 1e-9:
            cash = 0.0

        df["Signal"] = 0
        df.iloc[0, df.columns.get_loc("Signal")] = 1
        df["Position"] = 1
        df["Cash"] = cash
        df["Shares"] = shares
        df["Portfolio_Value"] = cash + shares * df["Close"]
        df["Unrealized_Position_Value"] = df["Shares"] * df["Close"]
        df["Net_Return"] = df["Portfolio_Value"].pct_change().fillna(0)

        calc_returns = (
            df["Portfolio_Value"].pct_change().dropna()
            if len(df) > 1
            else df["Net_Return"]
        )
        metrics = Analytics.calculate_metrics(calc_returns)
        metrics["initial_capital"] = float(initial_capital)
        metrics["final_capital"] = float(df["Portfolio_Value"].iloc[-1])
        metrics["total_trades"] = 1

        trades = pd.DataFrame(
            [
                {
                    "date": df.index[0],
                    "type": "BUY",
                    "price": entry_price,
                    "shares": shares,
                    "cost": cost,
                }
            ]
        )

        return {"history": df, "trades": trades, "metrics": metrics}

    @staticmethod
    def compare(strategy_result, benchmark_result):

        strategy_metrics = (
            strategy_result["metrics"]
            if isinstance(strategy_result, dict) and "metrics" in strategy_result
            else strategy_result
        )
        benchmark_metrics = (
            benchmark_result["metrics"]
            if isinstance(benchmark_result, dict) and "metrics" in benchmark_result
            else benchmark_result
        )

        all_metrics = list(
            dict.fromkeys(
                list(strategy_metrics.keys()) + list(benchmark_metrics.keys())
            )
        )

        rows = []
        for metric in all_metrics:
            strat_val = strategy_metrics.get(metric)
            bench_val = benchmark_metrics.get(metric)
            diff = (
                strat_val - bench_val
                if strat_val is not None and bench_val is not None
                else None
            )
            rows.append(
                {
                    "Metric": metric,
                    "Strategy": strat_val,
                    "Benchmark": bench_val,
                    "Difference": diff,
                }
            )

        return pd.DataFrame(rows).set_index("Metric")
