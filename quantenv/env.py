"""The trading episode: 60 trading days, one decision a day, filled at the next day's open."""
import math
import random
from dataclasses import dataclass

from . import market

DAYS = 60
CASH = 10_000.0
COST = 0.001  # Commission and slippage, as a share of the amount traded
DRAWDOWN_WEIGHT = 0.5

TASKS = {
    "bull_2017": {"name": "2017 bull market", "first": "2017-01-01", "last": "2017-12-31"},
    "crash_2020": {"name": "2020 crash and recovery", "first": "2020-01-01", "last": "2020-12-31"},
    "crisis_2008": {"name": "2008 financial crisis", "first": "2008-01-01", "last": "2008-12-31"},
    "recent": {"name": "2022 to 2026", "first": "2022-01-01", "last": "2026-04-10"},
}


@dataclass
class Fill:
    shares: float = 0.0
    price: float = 0.0
    cost: float = 0.0


class Episode:
    """Prices are rescaled to start at 100 and dates stay hidden, so an agent cannot recognise the period."""

    def __init__(self, task: str = "bull_2017", seed: int = 0, start: int | None = None, days: int = DAYS):
        if start is None:
            first, last = market.days_between(TASKS[task]["first"], TASKS[task]["last"])
            start = random.Random(f"{task}:{seed}").randint(first, last - days)
        self.task, self.seed, self.start, self.days = task, seed, start, days
        self.scale = 100 / market.CLOSE[start]
        self.day, self.cash, self.shares = 0, CASH, 0.0
        self.value = self.peak = CASH
        self.drawdown = self.max_drawdown = self.total_reward = self.costs = 0.0
        self.trades = 0

    @property
    def done(self) -> bool:
        return self.day >= self.days

    @property
    def price(self) -> float:
        return float(market.CLOSE[self.start + self.day] * self.scale)

    @property
    def weight(self) -> float:
        return self.shares * self.price / self.value if self.value > 0 else 0.0

    def observe(self) -> dict:
        i = self.start + self.day
        return {
            "day": self.day, "days_left": self.days - self.day, "price": round(self.price, 4),
            **{name: round(float(values[i]), 6) for name, values in market.INDICATORS.items()},
            "cash": round(self.cash, 2), "shares": round(self.shares, 4), "value": round(self.value, 2),
            "weight": round(self.weight, 4), "drawdown": round(self.drawdown, 6),
        }

    def step(self, target: float | None) -> tuple[float, Fill]:
        """Move the SPY share of the portfolio to `target` (0 to 1, None to hold) at the next open, then mark at that day's close."""
        if self.done:
            raise ValueError("The episode is over.")
        if target is not None and not (math.isfinite(target) and 0 <= target <= 1):
            raise ValueError("target must be between 0 and 1.")
        opening = float(market.OPEN[self.start + self.day + 1] * self.scale)
        worth = self.cash + self.shares * opening
        amount = 0.0 if target is None else target * worth - self.shares * opening
        amount = min(amount, self.cash / (1 + COST))  # A full position leaves room for its own cost
        fill = Fill()
        if abs(amount) > 0.01 * worth or (target == 0 and self.shares > 0):  # Skip tiny rebalances
            fill = Fill(amount / opening, opening, abs(amount) * COST)
            self.shares = 0.0 if target == 0 else self.shares + fill.shares
            self.cash -= amount + fill.cost
            self.costs += fill.cost
            self.trades += 1

        self.day += 1
        before, worst = self.value, self.max_drawdown
        self.value = self.cash + self.shares * self.price
        self.peak = max(self.peak, self.value)
        self.drawdown = 1 - self.value / self.peak
        self.max_drawdown = max(worst, self.drawdown)
        # Rewards add up to the final return minus half the worst drawdown, which is what the score uses
        reward = (self.value - before) / CASH - DRAWDOWN_WEIGHT * (self.max_drawdown - worst)
        self.total_reward += reward
        return reward, fill

    def result(self) -> dict:
        """Score 0.5 means as good as keeping half in cash and half in SPY over the same days."""
        reference = replay(self.start, self.days, 0.5)
        return {
            "score": round(1 / (1 + math.exp(-20 * (self.total_reward - reference.total_reward))), 4),
            "return": round(self.value / CASH - 1, 6), "max_drawdown": round(self.max_drawdown, 6),
            "trades": self.trades, "costs": round(self.costs, 2), "value": round(self.value, 2),
        }

    def dates(self) -> list[str]:
        return [str(d) for d in market.DATES[self.start:self.start + self.day + 1]]


def replay(start: int, days: int, weight: float) -> Episode:
    """Buy once on the first day, then hold."""
    episode = Episode(start=start, days=days)
    episode.values = [CASH]
    for day in range(days):
        episode.step(weight if day == 0 else None)
        episode.values.append(episode.value)
    return episode
