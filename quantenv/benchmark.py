"""Score every agent on the same days of the same stocks: python -m quantenv.benchmark prices-folder

Uses stretches that do not overlap, so each one counts once.
"""
import json
import random
import statistics
import sys
from pathlib import Path

from .agents import AGENTS
from .env import DAYS, PERIODS, Episode, starts
from .market import Prices

RESULTS = Path(__file__).parent.parent / "data" / "benchmark.json"
# The neural network saw 2009 to 2019 during training, so those years are left out when it is compared
LEARNED = ("2009-01-01", "2019-12-31")


def windows(prices: Prices, period: str = "any") -> list[int]:
    found = list(starts(prices, period))[::DAYS]
    if period != "any":
        return found
    return [s for s in found if prices.dates[s + DAYS] < LEARNED[0] or prices.dates[s] > LEARNED[1]]


def play(agent, prices: Prices, start: int, period: str = "any") -> dict:
    episode = Episode(prices, period, start=start)
    while not episode.done:
        episode.step(agent.decide(episode.observe())[0])
    return episode.result()


def summary(results: list[dict]) -> dict:
    scores = [r["score"] for r in results]
    pick = random.Random(1)
    means = sorted(statistics.fmean(pick.choices(scores, k=len(scores))) for _ in range(400))
    return {
        "score": round(statistics.fmean(scores), 4), "low": round(means[20], 4), "high": round(means[379], 4),
        "return": round(statistics.fmean(r["return"] for r in results), 4), "max_drawdown": round(statistics.fmean(r["max_drawdown"] for r in results), 4),
        "beat_hold": round(statistics.fmean(r["return"] > r["hold_return"] for r in results), 4), "trades": round(statistics.fmean(r["trades"] for r in results), 1),
    }


def compare(prices: Prices) -> dict:
    """Every agent on every stretch of one stock outside the years the neural network learned from."""
    days = windows(prices)
    agents = [{"agent": name, "label": kind.label, **summary([play(kind(), prices, s) for s in days])} for name, kind in AGENTS.items()] if days else []
    return {"symbol": prices.symbol, "name": prices.name, "windows": len(days), "through": str(prices.dates[-1]), "agents": sorted(agents, key=lambda a: -a["score"])}


def benchmark(stocks: list[Prices]) -> dict:
    periods = [p for p in PERIODS if p != "any"]
    rows = []
    for name, kind in AGENTS.items():
        by_period = {p: [play(kind(), s, start, p) for s in stocks for start in windows(s, p)] for p in periods}
        rows.append({"agent": name, "label": kind.label, "periods": {p: summary(r) for p, r in by_period.items()}})
    for row in rows:  # Each period counts the same, however many years it has
        row["score"] = round(statistics.fmean(p["score"] for p in row["periods"].values()), 4)
    return {"stocks": [s.symbol for s in stocks], "windows": {p: sum(len(windows(s, p)) for s in stocks) for p in periods},
            "through": max(str(s.dates[-1]) for s in stocks), "agents": sorted(rows, key=lambda row: -row["score"])}


if __name__ == "__main__":
    from .snapshot import read
    from .universe import TEST
    results = benchmark(read(Path(sys.argv[1]), TEST))
    RESULTS.write_text(json.dumps(results, indent=1) + "\n")
    print(results["stocks"], results["windows"])
    for row in results["agents"]:
        print(f"{row['label']:30}{row['score']:.3f}  " + "  ".join(f"{p} {r['score']:.3f} [{r['low']:.2f}-{r['high']:.2f}] ({r['return']:+.1%})" for p, r in row["periods"].items()))
