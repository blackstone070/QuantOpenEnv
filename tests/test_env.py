import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from quantenv import market
from quantenv.agents import AGENTS
from quantenv.env import CASH, DRAWDOWN_WEIGHT, PERIODS, Episode, replay
from quantenv.gym_env import TradingEnv
from quantenv.market import Prices

SPY = market.bundled()


def finish(episode, agent):
    while not episode.done:
        episode.step(agent.decide(episode.observe())[0])
    return episode


def test_same_seed_gives_same_result():
    for name, agent in AGENTS.items():
        assert finish(Episode(SPY, "recent", 7), agent()).result() == finish(Episode(SPY, "recent", 7), agent()).result(), name


def test_windows_stay_inside_their_market():
    for name, period in PERIODS.items():
        for seed in range(200):
            episode = Episode(SPY, name, seed)
            assert period["first"] <= SPY.dates[episode.start] and SPY.dates[episode.start + episode.days] <= period["last"]


def test_observation_never_uses_later_prices():
    episode = Episode(SPY, "recent", 3)
    later = SPY.close.copy()
    later[episode.start + 1:] *= 1.5
    changed = Episode(Prices("SPY", SPY.dates, SPY.open, later), start=episode.start)
    assert changed.observe() == episode.observe()


def test_orders_fill_at_the_next_open_with_costs():
    episode = Episode(SPY, "recent", 3)
    _, fill = episode.step(0.5)
    assert fill.price == pytest.approx(SPY.open[episode.start + 1] * episode.scale)
    assert fill.cost == pytest.approx(CASH * 0.5 * 0.001)
    assert episode.cash == pytest.approx(CASH / 2 - fill.cost)


def test_full_position_never_borrows():
    episode = Episode(SPY, "2020", 1)
    episode.step(1.0)
    assert episode.cash >= -1e-9 and episode.weight == pytest.approx(1)


def test_rewards_add_up_to_what_is_scored():
    for name, agent in AGENTS.items():
        episode = finish(Episode(SPY, "2020", 11), agent())
        assert episode.total_reward == pytest.approx(episode.value / CASH - 1 - DRAWDOWN_WEIGHT * episode.max_drawdown), name


def test_half_and_half_scores_par():
    episode = Episode(SPY, "recent", 5)
    assert replay(episode, 0.5).result()["score"] == 0.5


@pytest.mark.parametrize("target", [-0.1, 1.1, float("nan"), float("inf")])
def test_bad_targets_are_refused(target):
    with pytest.raises(ValueError):
        Episode(SPY).step(target)


def test_stock_and_dates_stay_hidden():
    seen = Episode(SPY, "2008", 2).observe()
    assert seen["price"] == 100 and all(isinstance(v, (int, float)) for v in seen.values())


def test_price_level_does_not_matter():
    """A stock at 5 and the same stock at 5,000 must give the same decisions and score."""
    big = Prices("BIG", SPY.dates, SPY.open * 1000, SPY.close * 1000)
    for name, agent in AGENTS.items():
        small, large = (finish(Episode(p, start=4000), agent()).result() for p in (SPY, big))
        assert small == pytest.approx(large), name


def test_gymnasium_rules():
    check_env(TradingEnv([SPY]), skip_render_check=True)
    env = TradingEnv([SPY])
    first = [env.reset(seed=s)[0] for s in (1, 1)]
    assert np.array_equal(*first)
