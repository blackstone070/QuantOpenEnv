import pandas as pd
import numpy as np


class MarketSimulator:
    def __init__(self, data_path: str = "data/sp500_history.csv"):
        df = pd.read_csv(data_path)

        # Handle yfinance multi-index header rows (e.g. first row has '^GSPC' as Close)
        try:
            float(df.iloc[0]["Close"])
        except (ValueError, TypeError):
            print("Detected extra header row from yfinance. Cleaning...", flush=True)
            df = df.iloc[1:].reset_index(drop=True)

        # Flatten MultiIndex columns if present
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # Ensure Date column exists and is clean
        if "Date" not in df.columns:
            df = df.reset_index()
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce").dt.strftime("%Y-%m-%d")

        # Coerce all numeric columns
        numeric_cols = ["Open", "High", "Low", "Close", "Volume", "RSI", "MACD", "Signal_Line"]
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        self.df = df.dropna(subset=["Close"]).reset_index(drop=True)
        self.current_step = 0
        self.max_steps = len(self.df) - 1
        print(f"MarketSimulator ready: {len(self.df)} trading days loaded.", flush=True)

    # -----------------------------------------------------------------------

    def get_row(self) -> pd.Series:
        """Return OHLCV + indicators for the current day."""
        idx = min(self.current_step, self.max_steps)
        return self.df.iloc[idx]

    def derive_market_signal(self) -> str:
        """
        Derive a human-readable market signal from RSI and MACD.
        Replaces the hardcoded 'Neutral' lstm_signal.
        """
        row = self.get_row()
        rsi  = float(row.get("RSI", 50))
        macd = float(row.get("MACD", 0))
        sig  = float(row.get("Signal_Line", 0))

        if rsi < 35 and macd > sig:
            return "Bullish"          # oversold + MACD crossing up
        elif rsi > 65 and macd < sig:
            return "Bearish"          # overbought + MACD crossing down
        elif rsi < 45:
            return "Mildly Bullish"
        elif rsi > 55:
            return "Mildly Bearish"
        else:
            return "Neutral"

    def execute_trade(
        self,
        current_cash: float,
        current_holdings: dict,
        action,
    ) -> tuple[float, dict]:
        """
        Execute a BUY, SELL, or HOLD action.
        Returns updated (cash, holdings).
        """
        row    = self.get_row()
        price  = float(row["Close"])
        ticker = action.ticker
        qty    = float(action.quantity)

        if action.side == "BUY":
            cost = price * qty
            if current_cash >= cost and qty > 0:
                current_cash -= cost
                current_holdings[ticker] = current_holdings.get(ticker, 0) + qty
            else:
                if qty > 0:
                    print(
                        f"Insufficient funds: need ${cost:.2f}, have ${current_cash:.2f}",
                        flush=True,
                    )

        elif action.side == "SELL":
            held = current_holdings.get(ticker, 0)
            sell_qty = min(qty, held) if qty > 0 else 0
            if sell_qty > 0:
                current_cash += price * sell_qty
                current_holdings[ticker] = held - sell_qty
            else:
                print(
                    f"Insufficient holdings: tried to sell {qty}, have {held}",
                    flush=True,
                )

        elif action.side == "HOLD":
            pass  # no trade; state unchanged

        return float(current_cash), current_holdings

    def step(self) -> bool:
        """Advance one trading day. Returns True when data is exhausted."""
        if self.current_step < self.max_steps:
            self.current_step += 1
            return False
        return True