import pandas as pd


class RiskManager:

    def __init__(
        self, stop_loss=0.05, take_profit=0.10, trailing_stop=None, max_exposure=1.0
    ):

        if not 0 < stop_loss < 1:
            raise ValueError("Invalid stop loss")

        if take_profit <= 0:
            raise ValueError("Invalid take profit")

        if trailing_stop is not None and not 0 < trailing_stop < 1:
            raise ValueError("Invalid trailing stop")

        if not 0 < max_exposure <= 1:
            raise ValueError("Invalid maximum exposure")

        self.stop_loss = stop_loss
        self.take_profit = take_profit
        self.trailing_stop = trailing_stop
        self.max_exposure = max_exposure

    def generate_signals(self, data):

        if data.empty or "Close" not in data.columns:
            raise ValueError("Invalid market data")

        df = data.copy()

        if df["Close"].isna().any() or (df["Close"] <= 0).any():
            raise ValueError("Invalid prices")

        if "Signal" not in df.columns:
            raise ValueError("Signal column missing")

        signals = df["Signal"].copy()

        entry_price = None
        highest_price = None
        current_position = 0

        for i in range(len(df)):

            price = float(df["Close"].iloc[i])
            signal = int(signals.iloc[i])

            if current_position == 0:

                if signal == 1:
                    current_position = 1
                    entry_price = price
                    highest_price = price

            else:

                highest_price = max(highest_price, price)

                stop_price = entry_price * (1 - self.stop_loss)

                target_price = entry_price * (1 + self.take_profit)

                trailing_price = (
                    highest_price * (1 - self.trailing_stop)
                    if self.trailing_stop is not None
                    else None
                )

                stop_triggered = price <= stop_price

                target_triggered = price >= target_price

                trailing_triggered = (
                    trailing_price is not None and price <= trailing_price
                )

                if (
                    stop_triggered
                    or target_triggered
                    or trailing_triggered
                    or signal == -1
                ):

                    signals.iloc[i] = -1

                    current_position = 0
                    entry_price = None
                    highest_price = None

                else:
                    signals.iloc[i] = 1

        df["Signal"] = signals

        return df

    def calculate_position_size(
        self, capital, entry_price, stop_price, risk_per_trade=0.01
    ):

        if capital <= 0 or entry_price <= 0:
            raise ValueError("Capital and entry price must be positive")

        if not 0 < risk_per_trade < 1:
            raise ValueError("Invalid risk percentage")

        risk_amount = capital * risk_per_trade

        risk_per_share = abs(entry_price - stop_price)

        if risk_per_share == 0:
            raise ValueError("Entry and stop prices cannot be equal")

        shares = risk_amount / risk_per_share
        max_shares = (capital * self.max_exposure) / entry_price

        return min(shares, max_shares)
