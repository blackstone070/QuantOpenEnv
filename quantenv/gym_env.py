"""Gymnasium version of the environment, for training with any reinforcement learning library."""
import gymnasium as gym
import numpy as np

from . import market
from .agents import TARGETS, features
from .env import DAYS, TASKS, Episode


class TradingEnv(gym.Env):
    """Starts on a random day between `first` and `last`. Actions: hold 0%, 50% or 100% in SPY."""
    action_space = gym.spaces.Discrete(len(TARGETS))
    observation_space = gym.spaces.Box(-3, 3, (13,), np.float32)

    def __init__(self, task: str | None = None, first: str = "2009-01-01", last: str = "2016-12-31"):
        if task:
            first, last = TASKS[task]["first"], TASKS[task]["last"]
        self.task = task or "training"
        self.first, self.last = market.days_between(first, last)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        start = int(self.np_random.integers(self.first, self.last - DAYS + 1))
        self.episode = Episode(self.task, start=start)
        return self._see(), {}

    def step(self, action):
        reward, _ = self.episode.step(TARGETS[int(action)])
        return self._see(), reward, self.episode.done, False, {}

    def _see(self):
        return features(self.episode.observe()).astype(np.float32)
