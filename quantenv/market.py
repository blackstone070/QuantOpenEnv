"""SPY prices and the indicators an agent may see. Everything on day t uses data up to day t only."""
import csv
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent.parent / "data" / "sp500_history.csv"

with open(DATA, newline="") as file:
    _rows = list(csv.DictReader(file))

DATES = np.array([row["Date"] for row in _rows])
OPEN = np.array([float(row["Open"]) for row in _rows])
CLOSE = np.array([float(row["Close"]) for row in _rows])


def _ema(x, span):
    out, k = np.empty_like(x), 2 / (span + 1)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = x[i] * k + out[i - 1] * (1 - k)
    return out


def _rolling_mean(x, n):
    total = np.cumsum(np.insert(x, 0, 0.0))
    out = np.full(len(x), np.nan)
    out[n - 1:] = (total[n:] - total[:-n]) / n
    return out


def _return(days):
    out = np.full(len(CLOSE), np.nan)
    out[days:] = CLOSE[days:] / CLOSE[:-days] - 1
    return out


def _indicators():
    daily = _return(1)
    daily[0] = 0
    mean = _rolling_mean(daily, 20)
    gain, loss = _rolling_mean(np.maximum(daily, 0), 14), _rolling_mean(np.maximum(-daily, 0), 14)
    macd = _ema(CLOSE, 12) - _ema(CLOSE, 26)
    return {
        "return_1d": daily, "return_5d": _return(5), "return_20d": _return(20), "return_60d": _return(60),
        "volatility": np.sqrt(np.maximum(_rolling_mean(daily**2, 20) - mean**2, 0) * 252),
        "rsi": 100 * gain / np.maximum(gain + loss, 1e-12),
        "macd": macd / CLOSE, "macd_signal": _ema(macd, 9) / CLOSE,
        "vs_sma50": CLOSE / _rolling_mean(CLOSE, 50) - 1, "vs_sma200": CLOSE / _rolling_mean(CLOSE, 200) - 1,
    }


INDICATORS = _indicators()
WARM_UP = 200  # The longest indicator needs 200 days


def days_between(first: str, last: str) -> tuple[int, int]:
    """Index of the first day on or after `first`, and of the last day on or before `last`."""
    return max(WARM_UP, int(np.searchsorted(DATES, first))), int(np.searchsorted(DATES, last, side="right")) - 1
