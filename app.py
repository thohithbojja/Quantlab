import sys
from pathlib import Path

import streamlit as st

import pandas as pd
import yfinance as yf
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).parent / "src"))

from quantlab.strategy import Strategy
from quantlab.backtester import Backtester
from quantlab.analytics import Analytics

# PAGE CONFIGURATION
st.set_page_config(page_title="Thohith Bojja | QuantLab", page_icon="📈", layout = "wide")
st.title("📈 QuantLab")
st.caption("Quantitative Trading Research & Backtesting Platform")


# SIDEBAR

st.sidebar.title("Configuration")

ticker = st.sidebar.text_input("Stock Symbol", value="AAPL").strip().upper()

period = st.sidebar.selectbox("Historical Period", ["1y", "2y", "5y", "10y"], index=0)

strategy_name = st.sidebar.selectbox(
    "Select Strategy",
    [
        "SMA Crossover",
        "RSI Mean Reversion",
        "EMA Crossover",
        "MACD",
        "Bollinger Bands",
        "Momentum",
    ],
)

initial_capital = st.sidebar.number_input(
    "Initial Capital", min_value=1000, value=1000000, step=10000
)

transaction_cost = st.sidebar.number_input(
    "Transaction Cost",
    min_value=0.0,
    max_value=0.05,
    value=0.001,
    step=0.001,
    format="%.3f",
)

slippage = st.sidebar.number_input(
    "Slippage",
    min_value=0.0,
    max_value=0.05,
    value=0.001,
    step=0.001,
    format="%.3f",
)

run = st.sidebar.button("Run Backtest", type="primary")


# STRATEGY SELECTION


def select_strategy(name):

    strategies = {
        "SMA Crossover": lambda df: Strategy.simple_moving_average_crossover(
            df, 10, 30
        ),
        "RSI Mean Reversion": lambda df: Strategy.rsi_mean_reversion(df),
        "EMA Crossover": lambda df: Strategy.ema_crossover(df),
        "MACD": lambda df: Strategy.macd(df),
        "Bollinger Bands": lambda df: Strategy.bollinger_bands(df),
        "Momentum": lambda df: Strategy.momentum(df),
    }

    return strategies[name]


# MAIN APPLICATION

if run:

    if not ticker:
        st.error("Enter a valid stock symbol.")
        st.stop()

    with st.spinner("Downloading market data..."):

        try:

            data = yf.download(ticker, period=period, auto_adjust=True, progress=False)

            if data.empty:
                st.error("No market data found.")
                st.stop()

            # Handle yfinance MultiIndex columns.
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)

            data = data.loc[:, ~data.columns.duplicated()]

            if "Close" not in data.columns:
                st.error("Close price data unavailable.")
                st.stop()

            data = data.dropna(subset=["Close"])

            strategy_func = select_strategy(strategy_name)

            backtester = Backtester(
                initial_capital=float(initial_capital),
                transaction_cost=transaction_cost,
                slippage=slippage,
            )

            result = backtester.run_backtest(data, strategy_func)

            history = result["history"]
            metrics = result["metrics"]
            trades = result["trades"]

            st.session_state["history"] = history
            st.session_state["metrics"] = metrics
            st.session_state["trades"] = trades

            st.success("Backtest completed successfully!")

        except Exception as e:

            st.error(f"Error: {e}")
            st.stop()


# DISPLAY RESULTS

if "history" in st.session_state:

    history = st.session_state["history"]
    metrics = st.session_state["metrics"]
    trades = st.session_state["trades"]

    st.header("Performance Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Return", f"{metrics['total_return']:.2%}")

    col2.metric("Annual Return", f"{metrics['annual_return']:.2%}")

    sharpe_val = metrics["sharpe_ratio"]
    col3.metric("Sharpe Ratio", "N/A" if pd.isna(sharpe_val) else f"{sharpe_val:.2f}")

    col4.metric("Maximum Drawdown", f"{metrics['max_drawdown']:.2%}")

    st.divider()

    # PORTFOLIO CHART

    st.subheader("Portfolio Performance")

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=history.index,
            y=history["Portfolio_Value"],
            mode="lines",
            name="Portfolio Value",
        )
    )

    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Portfolio Value",
        template="plotly_dark",
        height=450,
    )

    st.plotly_chart(fig, use_container_width=True)

    # STOCK PRICE CHART

    st.subheader("Stock Price & Executed Trades")

    fig2 = go.Figure()

    fig2.add_trace(go.Scatter(x=history.index, y=history["Close"], name="Close Price"))

    if not trades.empty:
        buys = trades[trades["type"] == "BUY"]
        sells = trades[trades["type"] == "SELL"]

        if not buys.empty:
            fig2.add_trace(
                go.Scatter(
                    x=buys["date"],
                    y=buys["price"],
                    mode="markers",
                    name="Buy",
                    marker=dict(symbol="triangle-up", size=10, color="#00cc96"),
                )
            )

        if not sells.empty:
            fig2.add_trace(
                go.Scatter(
                    x=sells["date"],
                    y=sells["price"],
                    mode="markers",
                    name="Sell",
                    marker=dict(symbol="triangle-down", size=10, color="#ef553b"),
                )
            )

    fig2.update_layout(
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_dark",
        height=450,
    )

    st.plotly_chart(fig2, use_container_width=True)

    # TRADE HISTORY

    st.subheader("Trade History")

    if not trades.empty:
        st.dataframe(trades, use_container_width=True)
    else:
        st.info("No trades generated.")

    # COMPLETE METRICS

    st.subheader("Detailed Performance Metrics")

    metric_formatters = {
        "total_return": ("Total Return", lambda v: f"{v:.2%}"),
        "annual_return": ("Annual Return", lambda v: f"{v:.2%}"),
        "annual_volatility": ("Annual Volatility", lambda v: f"{v:.2%}"),
        "sharpe_ratio": ("Sharpe Ratio", lambda v: f"{v:.2f}"),
        "sortino_ratio": ("Sortino Ratio", lambda v: f"{v:.2f}"),
        "max_drawdown": ("Maximum Drawdown", lambda v: f"{v:.2%}"),
        "initial_capital": ("Initial Capital", lambda v: f"${v:,.2f}"),
        "final_capital": ("Final Capital", lambda v: f"${v:,.2f}"),
        "total_trades": ("Total Trades", lambda v: f"{int(v):,}"),
    }

    formatted_metrics = []
    for key, value in metrics.items():
        label, formatter = metric_formatters.get(
            key, (key.replace("_", " ").title(), lambda v: str(v))
        )
        display_value = "N/A" if pd.isna(value) else formatter(value)
        formatted_metrics.append({"Metric": label, "Value": display_value})

    st.dataframe(
        pd.DataFrame(formatted_metrics),
        use_container_width=True,
        hide_index=True,
    )

    # DOWNLOAD RESULTS

    st.subheader("Export Results")

    csv = history.to_csv().encode("utf-8")

    st.download_button(
        "Download Backtest History",
        data=csv,
        file_name="quantlab_backtest.csv",
        mime="text/csv",
    )

else:

    st.info(
        "Configure your stock and strategy in the sidebar " "and click Run Backtest."
    )

    st.markdown("""
    ### QuantLab Features

    - Historical market data
    - Six technical trading strategies
    - Portfolio backtesting
    - Performance analytics
    - Interactive charts
    - Trade history
    - CSV exports
    """)
