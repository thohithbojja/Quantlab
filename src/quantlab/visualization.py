import pandas as pd
import plotly.graph_objects as go

from plotly.subplots import make_subplots


class Visualization:

    @staticmethod
    def plot_price_and_signals(data, title="Stock Price and Signals"):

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

        # Buy signals
        if "Signal" in df.columns:
            buys = df[df["Signal"] == 1]

            fig.add_trace(
                go.Scatter(
                    x=buys.index,
                    y=buys["Close"],
                    mode="markers",
                    name="Buy Signal",
                    marker=dict(symbol="triangle-up", size=12),
                )
            )

            # Sell signals
            sells = df[df["Signal"] == -1]

            fig.add_trace(
                go.Scatter(
                    x=sells.index,
                    y=sells["Close"],
                    mode="markers",
                    name="Sell Signal",
                    marker=dict(symbol="triangle-down", size=12),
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
