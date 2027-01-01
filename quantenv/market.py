"""Daily prices for any Yahoo Finance symbol, and the indicators an agent may see.

Popular symbols come from copies that a GitHub job saves with yfinance every week, because Yahoo often limits cloud
servers. Every other symbol is loaded with yfinance when it is asked for. SPY also ships with the code for tests.
Indicators on day t use data up to day t only.
"""
import csv
import gzip
import io
import json
import os
import re
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path

import httpx
import numpy as np

SAVED_URL = os.getenv("PRICES_URL", "https://raw.githubusercontent.com/blackstone070/QuantOpenEnv/data").rstrip("/")
BUNDLED = Path(__file__).parent.parent / "data" / "sp500_history.csv"
CACHE = Path(tempfile.gettempdir()) / "quantopenenv-prices"
FRESH_SECONDS = 12 * 3600
KEEP_IN_MEMORY = 24
FIRST_DATE = "2006-10-01"  # Yahoo's earlier prices for Indian stocks have impossible jumps from missed splits
WARM_UP = 252  # A year, used for the longest indicators and for how much the stock usually moves
SYMBOL = re.compile(r"[A-Z0-9^][A-Z0-9.^=&-]{0,19}")


class MarketError(Exception):
    """The symbol cannot be used. The message is written for the person who asked."""


def _ema(x, span):
    out, k = np.empty_like(x), 2 / (span + 1)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = x[i] * k + out[i - 1] * (1 - k)
    return out


def _mean(x, n):
    total = np.cumsum(np.insert(x, 0, 0.0))
    out = np.full(len(x), np.nan)
    out[n - 1:] = (total[n:] - total[:-n]) / n
    return out


def _volatility(daily, n):
    """Yearly volatility from the last n daily moves."""
    return np.sqrt(np.maximum(_mean(daily**2, n) - _mean(daily, n) ** 2, 1e-10) * 252)


class Prices:
    def __init__(self, symbol, dates, opens, closes, name="", currency="USD"):
        self.symbol, self.name, self.currency = symbol, name or symbol, currency or "USD"
        dates, opens, closes = np.asarray(dates, dtype=str), np.asarray(opens, dtype=float), np.asarray(closes, dtype=float)
        good = np.isfinite(closes) & (closes > 0) & (dates >= FIRST_DATE)
        dates, opens, closes = dates[good], opens[good], closes[good]
        before = np.concatenate([closes[:1], closes[:-1]])
        # A missing or impossible opening price becomes the previous close
        bad = ~np.isfinite(opens) | (opens <= 0) | (np.abs(np.log(np.where(opens > 0, opens, 1) / before)) > 1)
        self.dates, self.open, self.close = dates, np.where(bad, before, opens), closes
        self.indicators = self._indicators() if len(closes) > WARM_UP else {}

    def _return(self, days):
        out = np.full(len(self.close), np.nan)
        out[days:] = self.close[days:] / self.close[:-days] - 1
        return out

    def _indicators(self):
        close, daily = self.close, self._return(1)
        daily[0] = 0
        gain, loss = _mean(np.maximum(daily, 0), 14), _mean(np.maximum(-daily, 0), 14)
        macd = _ema(close, 12) - _ema(close, 26)
        return {
            "return_1d": daily, "return_5d": self._return(5), "return_20d": self._return(20), "return_60d": self._return(60),
            "volatility": _volatility(daily, 20), "usual_volatility": _volatility(daily, 252),
            "rsi": 100 * gain / np.maximum(gain + loss, 1e-12), "macd": macd / close, "macd_signal": _ema(macd, 9) / close,
            "vs_sma50": close / _mean(close, 50) - 1, "vs_sma200": close / _mean(close, 200) - 1,
        }

    def between(self, first: str, last: str) -> tuple[int, int]:
        """Index of the first usable day on or after `first`, and of the last day on or before `last`."""
        return max(WARM_UP, int(np.searchsorted(self.dates, first))), int(np.searchsorted(self.dates, last, side="right")) - 1

    def to_csv(self) -> str:
        rows = [f"# {json.dumps({'symbol': self.symbol, 'name': self.name, 'currency': self.currency})}", "Date,Open,Close"]
        return "\n".join(rows + [f"{d},{o:.6g},{c:.6g}" for d, o, c in zip(self.dates, self.open, self.close)]) + "\n"

    @classmethod
    def from_csv(cls, text: str, symbol: str = ""):
        about = {"symbol": symbol}
        if text.startswith("#"):
            line, text = text.split("\n", 1)
            about = json.loads(line[1:])
        rows = list(csv.DictReader(io.StringIO(text)))
        number = lambda v: float(v) if v else float("nan")
        return cls(about["symbol"], [r["Date"] for r in rows], [number(r["Open"]) for r in rows], [number(r["Close"]) for r in rows], about.get("name", ""), about.get("currency", "USD"))


def bundled() -> Prices:
    prices = Prices.from_csv(BUNDLED.read_text(), "SPY")
    prices.name = "SPDR S&P 500 ETF"
    return prices


def file_name(symbol: str) -> str:
    return re.sub(r"[^A-Z0-9.-]", "_", symbol) + ".csv.gz"


def download(symbol: str) -> Prices:
    """Ask Yahoo Finance. Prices are adjusted for splits and dividends."""
    import yfinance as yf  # Loaded late, because it needs 50 MB of memory
    try:
        ticker = yf.Ticker(symbol)
        table = ticker.history(start=FIRST_DATE, auto_adjust=True)
        about = ticker.history_metadata or {} if len(table) else {}
    except yf.exceptions.YFRateLimitError:
        raise MarketError("Yahoo Finance is limiting this server right now. Try again in a few minutes, or pick one of the suggested stocks.") from None
    except Exception as e:
        print(f"Yahoo Finance failed for {symbol}: {type(e).__name__}: {str(e)[:150]}")
        raise MarketError(f"Yahoo Finance did not return prices for {symbol}. Check the symbol, or try again in a few minutes.") from None
    if not len(table):
        raise MarketError(f"Yahoo Finance has no prices for {symbol}. Indian stocks end in .NS or .BO, for example TCS.NS.")
    return Prices(symbol, [str(d)[:10] for d in table.index], table["Open"], table["Close"], about.get("longName") or about.get("shortName"), about.get("currency"))


def saved(symbol: str) -> Prices | None:
    """The weekly copy, if there is one."""
    try:
        reply = httpx.get(f"{SAVED_URL}/prices/{file_name(symbol)}", timeout=15, follow_redirects=True)
        return Prices.from_csv(gzip.decompress(reply.content).decode()) if reply.status_code == 200 else None
    except (httpx.HTTPError, OSError, ValueError, KeyError) as e:
        print(f"Saved prices failed for {symbol}: {type(e).__name__}")
        return None


_memory: OrderedDict[str, tuple[float, Prices]] = OrderedDict()
_locks: dict[str, threading.Lock] = {}
_guard = threading.Lock()


def clean(symbol: str) -> str:
    symbol = symbol.strip().upper()
    if not SYMBOL.fullmatch(symbol):
        raise MarketError("Enter a Yahoo Finance symbol such as AAPL, TCS.NS or BTC-USD.")
    return symbol


def load(symbol: str) -> Prices:
    symbol = clean(symbol)
    with _guard:
        lock = _locks.setdefault(symbol, threading.Lock())
        if len(_locks) > 2000:
            _locks.clear()
    with lock:  # Two people asking for the same stock cause one download
        known = _memory.get(symbol)
        if known and known[0] > time.time() - FRESH_SECONDS:
            return known[1]
        prices = _find(symbol)
        with _guard:
            _memory[symbol] = (time.time(), prices)
            _memory.move_to_end(symbol)
            while len(_memory) > KEEP_IN_MEMORY:
                _memory.popitem(last=False)
        return prices


def _find(symbol: str) -> Prices:
    file = CACHE / file_name(symbol)
    if file.exists() and file.stat().st_mtime > time.time() - FRESH_SECONDS:
        return Prices.from_csv(gzip.decompress(file.read_bytes()).decode())
    prices = saved(symbol)
    if not prices:
        try:
            prices = download(symbol)
        except MarketError:
            if file.exists():  # An older copy is better than none
                return Prices.from_csv(gzip.decompress(file.read_bytes()).decode())
            if symbol == "SPY":
                return bundled()
            raise
    if len(prices.close) < WARM_UP + 62:
        raise MarketError(f"{symbol} has only {len(prices.close)} days of prices. At least {WARM_UP + 62} are needed.")
    CACHE.mkdir(exist_ok=True)
    file.write_bytes(gzip.compress(prices.to_csv().encode()))
    return prices


def search(text: str, popular: list[dict]) -> list[dict]:
    """Popular stocks first, then Yahoo's own search."""
    words = text.strip().lower()
    found = [s for s in popular if words in s["symbol"].lower() or words in s["name"].lower()][:8]
    if len(found) < 4 and len(words) > 1:
        try:
            import yfinance as yf
            for quote in yf.Search(text[:40], max_results=8, news_count=0, lists_count=0, recommended=0, timeout=8).quotes:
                symbol = str(quote.get("symbol", "")).upper()
                if SYMBOL.fullmatch(symbol) and symbol not in {s["symbol"] for s in found}:
                    found.append({"symbol": symbol, "name": quote.get("longname") or quote.get("shortname") or symbol})
        except Exception as e:
            print(f"Search failed: {type(e).__name__}")
    return found[:10]
