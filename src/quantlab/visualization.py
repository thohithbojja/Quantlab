import numpy as np
import pandas as pd
import plotly.graph_objects as go

from plotly.subplots import make_subplots


class Visualization:

    @staticmethod
    def plot_price_and_signals(data, title="Stock Price and Signals", trades=None):

        df = data.copy()

        fig = go.Figure()

        # Closing price
        fig.add_trace(
            go.Scatter(x=df.index, y=df["Close"], mode="lines", name="Close Price")
        )

        # Short moving average
        if "SMA_short" in df.columns:
            fig.add_trace(
                go.Scatter(
                    x=df.index, y=df["SMA_short"], mode="lines", name="Short SMA"
                )
            )

        # Long moving average
        if "SMA_long" in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["SMA_long"], mode="lines", name="Long SMA")
            )

        # Executed buy and sell markers
        if trades is not None and not trades.empty:
            buys = trades[trades["type"] == "BUY"]
            sells = trades[trades["type"] == "SELL"]
            buy_x, buy_y = buys["date"], buys["price"]
            sell_x, sell_y = sells["date"], sells["price"]
        elif "Position" in df.columns:
            pos_diff = df["Position"].diff().fillna(df["Position"])
            buys = df[pos_diff == 1]
            sells = df[pos_diff == -1]
            buy_x, buy_y = buys.index, buys["Close"]
            sell_x, sell_y = sells.index, sells["Close"]
        elif "Signal" in df.columns:
            state = (
                df["Signal"]
                .astype(float)
                .replace(0.0, np.nan)
                .ffill()
                .fillna(0.0)
                .replace(-1.0, 0.0)
            )
            state_diff = state.diff().fillna(state)
            buys = df[state_diff == 1]
            sells = df[state_diff == -1]
            buy_x, buy_y = buys.index, buys["Close"]
            sell_x, sell_y = sells.index, sells["Close"]
        else:
            buy_x, buy_y = [], []
            sell_x, sell_y = [], []

        if len(buy_x) > 0:
            fig.add_trace(
                go.Scatter(
                    x=buy_x,
                    y=buy_y,
                    mode="markers",
                    name="Buy",
                    marker=dict(symbol="triangle-up", size=12, color="green"),
                )
            )

        if len(sell_x) > 0:
            fig.add_trace(
                go.Scatter(
                    x=sell_x,
                    y=sell_y,
                    mode="markers",
                    name="Sell",
                    marker=dict(symbol="triangle-down", size=12, color="red"),
                )
            )

        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="Price",
            hovermode="x unified",
            template="plotly_white",
        )

        return fig

    @staticmethod
    def plot_portfolio(history):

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
            title="Portfolio Growth",
            xaxis_title="Date",
            yaxis_title="Portfolio Value",
            hovermode="x unified",
            template="plotly_white",
        )

        return fig

    @staticmethod
    def plot_drawdown(history):

        portfolio = history["Portfolio_Value"]

        peak = portfolio.cummax()

        drawdown = (portfolio / peak) - 1

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=history.index,
                y=drawdown * 100,
                mode="lines",
                fill="tozeroy",
                name="Drawdown (%)",
            )
        )

        fig.update_layout(
            title="Portfolio Drawdown",
            xaxis_title="Date",
            yaxis_title="Drawdown (%)",
            template="plotly_white",
        )

        return fig

    @staticmethod
    def plot_strategy_comparison(results):

        strategies = list(results.keys())

        returns = [
            results[name]["metrics"]["total_return"] * 100 for name in strategies
        ]

        fig = go.Figure()

        fig.add_trace(go.Bar(x=strategies, y=returns, name="Total Return"))

        fig.update_layout(
            title="Strategy Performance Comparison",
            xaxis_title="Strategy",
            yaxis_title="Total Return (%)",
            template="plotly_white",
        )

        return fig
