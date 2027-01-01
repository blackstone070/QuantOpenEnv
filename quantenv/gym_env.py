"""Gymnasium version of the environment, for training with any reinforcement learning library."""
import gymnasium as gym
import numpy as np

from . import market
from .agents import TARGETS, features
from .env import DAYS, Episode
from .market import Prices


class TradingEnv(gym.Env):
    """Each episode is a random stock and a random start between `first` and `last`. Actions: hold 0%, 50% or 100% in the stock."""
    action_space = gym.spaces.Discrete(len(TARGETS))
    observation_space = gym.spaces.Box(-3, 3, (13,), np.float32)

    def __init__(self, stocks: list[Prices | str] = ("SPY",), first: str = "2009-01-01", last: str = "2016-12-31"):
        stocks = [s if isinstance(s, Prices) else market.load(s) for s in stocks]
        ranges = [(s, *s.between(first, last)) for s in stocks]
        self.choices = [(s, a, b - DAYS) for s, a, b in ranges if b - DAYS >= a]
        if not self.choices:
            raise ValueError("None of these stocks has enough prices between those dates.")

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        prices, first, last = self.choices[int(self.np_random.integers(len(self.choices)))]
        self.episode = Episode(prices, start=int(self.np_random.integers(first, last + 1)))
        return self._see(), {}

    def step(self, action):
        reward, _ = self.episode.step(TARGETS[int(action)])
        # The same scale as the score, so wild stocks do not drown out calm ones
        return self._see(), reward / self.episode.usual_move, self.episode.done, False, {}

    def _see(self):
        return features(self.episode.observe()).astype(np.float32)
