"""The trading episode: 60 trading days of one stock, one decision a day, filled at the next day's open."""
import math
import random
from dataclasses import dataclass

from .market import MarketError, Prices

DAYS = 60
CASH = 10_000.0
COST = 0.001  # Commission and slippage, as a share of the amount traded
DRAWDOWN_WEIGHT = 0.2  # Set on 2009 to 2019, so that holding a stock is slightly better than cash in normal years

PERIODS = {
    "any": {"name": "Any time", "first": "2005-01-01", "last": "2099-12-31"},
    "2008": {"name": "2008 financial crisis", "first": "2008-01-01", "last": "2008-12-31"},
    "2017": {"name": "2017 calm market", "first": "2017-01-01", "last": "2017-12-31"},
    "2020": {"name": "2020 crash and recovery", "first": "2020-01-01", "last": "2020-12-31"},
    "recent": {"name": "2022 until now", "first": "2022-01-01", "last": "2099-12-31"},
}


def starts(prices: Prices, period: str, days: int = DAYS) -> range:
    """Every day an episode can start on."""
    first, last = prices.between(PERIODS[period]["first"], PERIODS[period]["last"])
    return range(first, last - days + 1)


@dataclass
class Fill:
    shares: float = 0.0
    price: float = 0.0
    cost: float = 0.0


class Episode:
    """Prices are rescaled to start at 100, and the dates and the stock stay hidden, so an agent cannot use what it remembers."""

    def __init__(self, prices: Prices, period: str = "any", seed: int = 0, start: int | None = None, days: int = DAYS):
        if start is None:
            choices = starts(prices, period, days)
            if not choices:
                raise MarketError(f"{prices.symbol} has no prices for that period. Choose another one.")
            start = random.Random(f"{prices.symbol}:{period}:{seed}").choice(choices)
        self.prices, self.period, self.seed, self.start, self.days = prices, period, seed, start, days
        self.scale = 100 / prices.close[start]
        # How far this stock usually moves in the length of an episode, from the year before it
        self.usual_move = float(prices.indicators["usual_volatility"][start]) * math.sqrt(days / 252)
        self.day, self.cash, self.shares = 0, CASH, 0.0
        self.value = self.peak = CASH
        self.drawdown = self.max_drawdown = self.total_reward = self.costs = 0.0
        self.trades, self.values = 0, [CASH]

    @property
    def done(self) -> bool:
        return self.day >= self.days

    @property
    def price(self) -> float:
        return float(self.prices.close[self.start + self.day] * self.scale)

    @property
    def weight(self) -> float:
        return self.shares * self.price / self.value if self.value > 0 else 0.0

    def observe(self) -> dict:
        i = self.start + self.day
        return {
            "day": self.day, "days_left": self.days - self.day, "price": round(self.price, 4),
            **{name: round(float(values[i]), 6) for name, values in self.prices.indicators.items()},
            "cash": round(self.cash, 2), "shares": round(self.shares, 4), "value": round(self.value, 2),
            "weight": round(self.weight, 4), "drawdown": round(self.drawdown, 6),
        }

    def step(self, target: float | None) -> tuple[float, Fill]:
        """Move the stock's share of the portfolio to `target` (0 to 1, None to hold) at the next open, then mark at that day's close."""
        if self.done:
            raise ValueError("The episode is over.")
        if target is not None and not (math.isfinite(target) and 0 <= target <= 1):
            raise ValueError("target must be between 0 and 1.")
        opening = float(self.prices.open[self.start + self.day + 1] * self.scale)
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
        self.values.append(self.value)
        self.peak = max(self.peak, self.value)
        self.drawdown = 1 - self.value / self.peak
        self.max_drawdown = max(worst, self.drawdown)
        # Rewards add up to the final return minus a fifth of the worst drawdown, which is what the score uses
        reward = (self.value - before) / CASH - DRAWDOWN_WEIGHT * (self.max_drawdown - worst)
        self.total_reward += reward
        return reward, fill

    def result(self) -> dict:
        """Score 0.5 means as good as keeping half in cash and half in the stock.

        The gap is measured against how far the stock usually moves, so a calm and a wild stock are judged alike.
        """
        gap = (self.total_reward - replay(self, 0.5).total_reward) / self.usual_move
        moves = [b / a - 1 for a, b in zip(self.values, self.values[1:])]
        mean = sum(moves) / len(moves)
        spread = math.sqrt(sum((m - mean) ** 2 for m in moves) / len(moves))
        return {
            "score": round(1 / (1 + math.exp(-max(-30.0, min(30.0, 1.5 * gap)))), 4),
            "return": round(self.value / CASH - 1, 6), "hold_return": round(replay(self, 1.0).value / CASH - 1, 6),
            "max_drawdown": round(self.max_drawdown, 6), "sharpe": round(mean / spread * math.sqrt(252), 2) if spread > 1e-9 else None,
            "trades": self.trades, "costs": round(self.costs, 2), "value": round(self.value, 2),
        }


def replay(like: Episode, weight: float) -> Episode:
    """The same days, but buying once on the first day and then holding."""
    episode = Episode(like.prices, like.period, like.seed, like.start, like.days)
    for day in range(like.days):
        episode.step(weight if day == 0 else None)
    return episode
