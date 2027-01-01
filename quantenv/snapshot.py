"""Save prices with yfinance for the stocks in universe.py: python -m quantenv.snapshot folder

GitHub runs this every week and keeps the result on the `data` branch.
"""
import gzip
import json
import sys
import time
from pathlib import Path

from .market import WARM_UP, MarketError, Prices, download, file_name
from .universe import SAVED


def read(folder: Path, symbols: list[str]) -> list[Prices]:
    files = [folder / "prices" / file_name(s) for s in symbols]
    return [Prices.from_csv(gzip.decompress(f.read_bytes()).decode()) for f in files if f.exists()]


def save(folder: Path) -> int:
    (folder / "prices").mkdir(parents=True, exist_ok=True)
    stocks = []
    for symbol in SAVED:
        for attempt in range(3):
            try:
                prices = download(symbol)
                break
            except MarketError as e:
                print(f"{symbol}: {e}")
                prices = None
                time.sleep(20 * (attempt + 1))
        if prices and len(prices.close) > WARM_UP + 62:
            (folder / "prices" / file_name(symbol)).write_bytes(gzip.compress(prices.to_csv().encode(), mtime=0))
            stocks.append({"symbol": symbol, "name": prices.name, "currency": prices.currency, "first": str(prices.dates[0]), "last": str(prices.dates[-1])})
            print(f"{symbol}: {len(prices.close)} days, {prices.dates[0]} to {prices.dates[-1]}, {prices.name}")
        time.sleep(1)
    (folder / "stocks.json").write_text(json.dumps(stocks, indent=1) + "\n")
    return len(stocks)


if __name__ == "__main__":
    count = save(Path(sys.argv[1]))
    print(f"Saved {count} of {len(SAVED)} stocks.")
    if count < len(SAVED) * 0.8:
        sys.exit("Too many stocks are missing, so the old copy stays.")
