import gzip
import itertools

import numpy as np
import pytest

from quantenv import market
from quantenv.benchmark import compare, windows
from quantenv.market import MarketError, Prices


def made_up(symbol="MADE.NS", days=900, first=3000):
    """A stock with SPY's dates and random moves."""
    spy, rng = market.bundled(), np.random.default_rng(1)
    close = 50 * np.exp(np.cumsum(rng.normal(0.0004, 0.02, days)))
    opens = np.concatenate([close[:1], close[:-1]]) * np.exp(rng.normal(0, 0.003, days))
    return Prices(symbol, spy.dates[first:first + days], opens, close, "Made Up Limited", "INR")


@pytest.fixture(autouse=True)
def empty_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(market, "CACHE", tmp_path / "prices")
    market._memory.clear()
    yield
    market._memory.clear()


def test_bad_rows_are_repaired():
    prices = Prices("X", ["a", "b", "c", "d"], [10, 0, float("nan"), 900], [10, 11, float("nan"), 12])
    assert list(prices.dates) == ["a", "b", "d"] and list(prices.open) == [10, 10, 11]


def test_saved_file_keeps_everything():
    prices = made_up()
    again = Prices.from_csv(prices.to_csv())
    assert (again.symbol, again.name, again.currency) == ("MADE.NS", "Made Up Limited", "INR")
    assert np.allclose(again.close, prices.close, rtol=1e-5) and list(again.dates) == list(prices.dates)


@pytest.mark.parametrize("symbol", ["", "../etc", "A B", "x" * 30, "AAPL?x=1"])
def test_odd_symbols_are_refused(symbol):
    with pytest.raises(MarketError):
        market.load(symbol)


def test_saved_copy_comes_before_yahoo_and_is_cached(monkeypatch):
    calls = []
    monkeypatch.setattr(market, "saved", lambda s: calls.append(s) or made_up(s))
    monkeypatch.setattr(market, "download", lambda s: pytest.fail("Yahoo was not needed"))
    assert market.load(" made.ns ").symbol == "MADE.NS"
    market.load("MADE.NS")
    market._memory.clear()
    market.load("MADE.NS")  # From the file this time
    assert calls == ["MADE.NS"]


def test_other_symbols_come_from_yahoo(monkeypatch):
    monkeypatch.setattr(market, "saved", lambda s: None)
    monkeypatch.setattr(market, "download", made_up)
    assert market.load("NEW").name == "Made Up Limited"


def test_when_everything_fails(monkeypatch):
    def limited(symbol):
        raise MarketError("Yahoo Finance is limiting this server right now.")
    monkeypatch.setattr(market, "saved", lambda s: None)
    monkeypatch.setattr(market, "download", limited)
    assert market.load("SPY").name == "SPDR S&P 500 ETF"  # Ships with the code
    with pytest.raises(MarketError, match="limiting"):
        market.load("AAPL")


def test_new_listings_are_explained(monkeypatch):
    monkeypatch.setattr(market, "saved", lambda s: made_up(s, days=100))
    with pytest.raises(MarketError, match="only 100 days"):
        market.load("IPO")


def test_saved_copy_is_read(monkeypatch):
    body = gzip.compress(made_up().to_csv().encode())
    monkeypatch.setattr(market.httpx, "get", lambda url, **k: market.httpx.Response(200 if "MADE" in url else 404, content=body))
    assert market.saved("MADE.NS").currency == "INR" and market.saved("NOPE") is None


def test_comparison_skips_the_years_the_network_learned_from():
    spy = market.bundled()
    found = windows(spy)
    assert all(b - a >= 60 for a, b in itertools.pairwise(found))  # No overlap
    assert all(spy.dates[s + 60] < "2009" or spy.dates[s] > "2019-12-31" for s in found)
    result = compare(spy)
    assert len(result["agents"]) == 5 and all(a["low"] <= a["score"] <= a["high"] for a in result["agents"])
