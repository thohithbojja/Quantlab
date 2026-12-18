import py_compile
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from quantlab.analytics import Analytics
from quantlab.backtester import Backtester
from quantlab.benchmark import Benchmark
from quantlab.portfolio import PortfolioManager
from quantlab.risk_manager import RiskManager
from quantlab.strategy import Strategy
from quantlab.trade_analytics import TradeAnalytics
from quantlab.visualization import Visualization


def test_backtester_holds_position_on_zero_signal():
    dates = pd.date_range("2025-01-01", periods=6, freq="D")
    data = pd.DataFrame({"Close": [100.0, 100.0, 102.0, 105.0, 108.0, 110.0]}, index=dates)

    def signal_fn(df):
        out = df.copy()
        out["Signal"] = [0, 1, 0, 0, -1, 0]
        return out

    bt = Backtester(initial_capital=10000.0, transaction_cost=0.0, slippage=0.0)
    result = bt.run_backtest(data, signal_fn)

    assert list(result["history"]["Position"]) == [0, 0, 1, 1, 1, 0]
    trades = result["trades"]
    assert len(trades) == 2
    assert list(trades["type"]) == ["BUY", "SELL"]
    assert trades.iloc[0]["date"] == dates[2]
    assert trades.iloc[1]["date"] == dates[5]


def test_mean_reversion_strategies_hold_through_neutral_zone():
    # Drop sharply to trigger RSI < 30 and BB < Lower, then recover smoothly above upper bands.
    closes = [
        100, 100, 100, 100, 100, 100, 100, 100, 100, 100,
        100, 100, 100, 100, 100, 95, 90, 85, 80, 75,
        82, 86, 90, 94, 98, 102, 108, 115, 125, 135,
    ]
    dates = pd.date_range("2025-01-01", periods=len(closes), freq="D")
    data = pd.DataFrame({"Close": [float(c) for c in closes]}, index=dates)
    bt = Backtester(initial_capital=100000.0, transaction_cost=0.0, slippage=0.0)

    for strat in (Strategy.rsi_mean_reversion, Strategy.bollinger_bands):
        result = bt.run_backtest(data, strat)
        history = result["history"]
        trades = result["trades"]

        assert len(trades) >= 2
        buy_idx = history.index.get_loc(trades.iloc[0]["date"])
        sell_idx = history.index.get_loc(trades.iloc[1]["date"])
        # Held continuously across neutral bars between entry and overbought/upper-band exit.
        assert sell_idx - buy_idx > 1
        assert (history["Position"].iloc[buy_idx:sell_idx] == 1).all()


def test_backtester_metrics_exclude_day_zero_artificial_return():
    dates = pd.date_range("2025-01-01", periods=10, freq="D")
    closes = [100.0, 101.0, 102.0, 104.0, 103.0, 105.0, 106.0, 108.0, 107.0, 110.0]
    data = pd.DataFrame({"Close": closes}, index=dates)

    def always_long(df):
        out = df.copy()
        out["Signal"] = 1
        return out

    bt = Backtester(initial_capital=100000.0, transaction_cost=0.001, slippage=0.001)
    result = bt.run_backtest(data, always_long)
    history = result["history"]

    expected_returns = history["Portfolio_Value"].pct_change().dropna()
    assert len(expected_returns) == 9
    expected_metrics = Analytics.calculate_metrics(expected_returns)

    for key in ("total_return", "annual_return", "annual_volatility", "sharpe_ratio", "sortino_ratio", "max_drawdown"):
        assert result["metrics"][key] == pytest.approx(expected_metrics[key])


def test_portfolio_metrics_exclude_day_zero_artificial_return():
    dates = pd.date_range("2025-01-01", periods=252, freq="D")
    prices = pd.DataFrame(
        {
            "A": np.linspace(100.0, 120.0, 252),
            "B": np.linspace(200.0, 230.0, 252),
        },
        index=dates,
    )
    pm = PortfolioManager(initial_capital=1000000.0)
    metrics = pm.calculate_metrics(prices)
    returns = pm.calculate_portfolio_returns(prices)

    # 252 price rows => 251 return intervals, so annual_return != total_return.
    expected = Analytics.calculate_metrics(returns.iloc[1:])
    assert metrics["annual_return"] == pytest.approx(expected["annual_return"])
    assert metrics["annual_return"] != pytest.approx(metrics["total_return"])


def test_trade_analytics_subtracts_both_buy_and_sell_costs():
    trades = pd.DataFrame(
        [
            {"date": "2025-01-02", "type": "BUY", "price": 100.0, "shares": 10.0, "cost": 1.0},
            {"date": "2025-01-10", "type": "SELL", "price": 110.0, "shares": 10.0, "cost": 5.0},
        ]
    )
    metrics = TradeAnalytics.calculate_trade_metrics(trades)
    # Gross = (110 - 100) * 10 = 100; minus buy cost 1 and sell cost 5 => 94.
    assert metrics["average_profit"] == pytest.approx(94.0)
    assert metrics["total_trades"] == 1
    assert metrics["winning_trades"] == 1

    empty_metrics = TradeAnalytics.calculate_trade_metrics(pd.DataFrame())
    assert empty_metrics["largest_win"] == 0.0
    assert empty_metrics["largest_loss"] == 0.0


def test_benchmark_buy_and_hold_and_compare():
    dates = pd.date_range("2025-01-01", periods=20, freq="D")
    data = pd.DataFrame({"Close": np.linspace(100.0, 120.0, 20)}, index=dates)

    bt = Backtester(initial_capital=1000000.0, transaction_cost=0.001, slippage=0.001)
    strat_res = bt.run_backtest(data, lambda d: Strategy.simple_moving_average_crossover(d, 3, 8))
    bench_res = Benchmark.buy_and_hold(data, initial_capital=1000000.0)

    assert bench_res["metrics"]["total_return"] == pytest.approx(0.20)
    assert bench_res["metrics"]["final_capital"] == pytest.approx(1200000.0)

    comparison = Benchmark.compare(strat_res, bench_res)
    assert list(comparison.columns) == ["Strategy", "Benchmark", "Difference"]
    assert "total_return" in comparison.index


def test_risk_manager_respects_max_exposure():
    manager = RiskManager(stop_loss=0.05, take_profit=0.10, max_exposure=0.5)
    # Uncapped risk shares = (100000 * 0.01) / (100 - 99.5) = 2000, but 50% exposure caps at 500.
    capped = manager.calculate_position_size(
        capital=100000.0, entry_price=100.0, stop_price=99.5, risk_per_trade=0.01
    )
    assert capped == pytest.approx(500.0)

    # Wide stop => risk shares = (100000 * 0.01) / 5 = 200 < 500 cap.
    uncapped = manager.calculate_position_size(
        capital=100000.0, entry_price=100.0, stop_price=95.0, risk_per_trade=0.01
    )
    assert uncapped == pytest.approx(200.0)


def test_visualization_plots_only_executed_trades():
    dates = pd.date_range("2025-01-01", periods=8, freq="D")
    data = pd.DataFrame({"Close": [100.0, 101.0, 102.0, 103.0, 104.0, 103.0, 102.0, 101.0]}, index=dates)

    def trend_signals(df):
        out = df.copy()
        out["Signal"] = [0, 1, 1, 1, -1, -1, -1, 0]
        return out

    bt = Backtester(initial_capital=100000.0, transaction_cost=0.0, slippage=0.0)
    res = bt.run_backtest(data, trend_signals)

    fig_pos = Visualization.plot_price_and_signals(res["history"])
    buy_trace = next(t for t in fig_pos.data if t.name == "Buy")
    sell_trace = next(t for t in fig_pos.data if t.name == "Sell")
    assert len(buy_trace.x) == 1
    assert len(sell_trace.x) == 1
    assert buy_trace.x[0] == dates[2]
    assert sell_trace.x[0] == dates[5]

    fig_trades = Visualization.plot_price_and_signals(res["history"], trades=res["trades"])
    buy_trace_t = next(t for t in fig_trades.data if t.name == "Buy")
    sell_trace_t = next(t for t in fig_trades.data if t.name == "Sell")
    assert len(buy_trace_t.x) == 1
    assert len(sell_trace_t.x) == 1


def test_app_py_compiles():
    py_compile.compile(str(ROOT / "app.py"), doraise=True)
