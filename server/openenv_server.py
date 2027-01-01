"""The same episode behind the official OpenEnv interface, for training loops and OpenEnv clients."""
from openenv.core.env_server.http_server import HTTPEnvServer
from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, EnvironmentMetadata, Observation, State
from pydantic import Field

from quantenv import market
from quantenv.env import PERIODS, Episode


class TradeAction(Action):
    target: float | None = Field(None, ge=0, le=1, description="Share of the portfolio to hold in the stock. Leave out to keep the position.")


class MarketObservation(Observation):
    market: dict = Field(description="Indicators and portfolio at today's close. Dates and the stock's name are hidden.")
    result: dict | None = Field(None, description="Score and statistics, on the last day only.")


class EpisodeState(State):
    symbol: str = ""
    period: str = ""
    seed: int = 0
    value: float = 0.0


class TradingEnvironment(Environment[TradeAction, MarketObservation, EpisodeState]):
    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self):
        super().__init__()
        self.episode, self.episode_id = Episode(market.bundled()), None

    def reset(self, seed: int | None = None, episode_id: str | None = None, symbol: str = "SPY", period: str = "any", **kwargs):
        if period not in PERIODS:
            raise ValueError(f"Unknown period. Use one of: {', '.join(PERIODS)}.")
        self.episode, self.episode_id = Episode(market.load(symbol), period, seed or 0), episode_id
        return MarketObservation(market=self.episode.observe())

    def step(self, action: TradeAction, timeout_s: float | None = None, **kwargs):
        reward, _ = self.episode.step(action.target)
        done = self.episode.done
        return MarketObservation(market=self.episode.observe(), reward=reward, done=done, result=self.episode.result() if done else None)

    @property
    def state(self) -> EpisodeState:
        e = self.episode
        return EpisodeState(episode_id=self.episode_id, step_count=e.day, symbol=e.prices.symbol, period=e.period, seed=e.seed, value=e.value)

    def get_metadata(self):
        return EnvironmentMetadata(name="QuantOpenEnv", description="A market simulator that scores trading agents on any stock.", version="3.0.0")


openenv = HTTPEnvServer(TradingEnvironment, TradeAction, MarketObservation, max_concurrent_envs=32)
