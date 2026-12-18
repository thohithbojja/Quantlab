import pandas as pd


class TradeAnalytics:

    @staticmethod
    def calculate_trade_metrics(trades):

        if trades.empty:
            return {
                "total_trades": 0,
                "winning_trades": 0,
                "losing_trades": 0,
                "win_rate": 0.0,
                "average_profit": 0.0,
                "largest_win": 0.0,
                "largest_loss": 0.0,
                "profit_factor": 0.0,
            }

        completed_trades = []

        buy_trade = None

        for _, trade in trades.iterrows():

            if trade["type"] == "BUY":
                buy_trade = trade

            elif trade["type"] == "SELL" and buy_trade is not None:

                profit = (
                    (trade["price"] - buy_trade["price"]) * buy_trade["shares"]
                    - buy_trade["cost"]
                    - trade["cost"]
                )

                completed_trades.append(profit)

                buy_trade = None

        if not completed_trades:
            return {
                "total_trades": 0,
                "winning_trades": 0,
                "losing_trades": 0,
                "win_rate": 0.0,
                "average_profit": 0.0,
                "largest_win": 0.0,
                "largest_loss": 0.0,
                "profit_factor": 0.0,
            }

        profits = pd.Series(completed_trades)

        winners = profits[profits > 0]
        losers = profits[profits < 0]

        gross_profit = winners.sum()
        gross_loss = abs(losers.sum())

        return {
            "total_trades": len(profits),
            "winning_trades": len(winners),
            "losing_trades": len(losers),
            "win_rate": len(winners) / len(profits) * 100,
            "average_profit": profits.mean(),
            "largest_win": profits.max(),
            "largest_loss": profits.min(),
            "profit_factor": (
                gross_profit / gross_loss
                if gross_loss > 0
                else float("inf") if gross_profit > 0 else 0.0
            ),
        }
