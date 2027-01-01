import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from quantenv import market
from quantenv.agents import AGENTS
from quantenv.env import CASH, DRAWDOWN_WEIGHT, TASKS, Episode, replay
from quantenv.gym_env import TradingEnv


def finish(episode, agent):
    while not episode.done:
        episode.step(agent.decide(episode.observe())[0])
    return episode


def test_same_seed_gives_same_result():
    for name, agent in AGENTS.items():
        assert finish(Episode("recent", 7), agent()).result() == finish(Episode("recent", 7), agent()).result(), name


def test_windows_stay_inside_their_market():
    for task, period in TASKS.items():
        for seed in range(200):
            episode = Episode(task, seed)
            assert period["first"] <= market.DATES[episode.start] and market.DATES[episode.start + episode.days] <= period["last"]


def test_observation_never_uses_later_prices(monkeypatch):
    episode = Episode("recent", 3)
    before, today = episode.observe(), episode.start
    later = market.CLOSE.copy()
    later[today + 1:] *= 3
    monkeypatch.setattr(market, "CLOSE", later)
    monkeypatch.setattr(market, "INDICATORS", market._indicators())
    assert episode.observe() == before


def test_orders_fill_at_the_next_open_with_costs():
    episode = Episode("recent", 3)
    _, fill = episode.step(0.5)
    assert fill.price == pytest.approx(market.OPEN[episode.start + 1] * episode.scale)
    assert fill.cost == pytest.approx(CASH * 0.5 * 0.001)
    assert episode.cash == pytest.approx(CASH / 2 - fill.cost)


def test_full_position_never_borrows():
    episode = Episode("crash_2020", 1)
    episode.step(1.0)
    assert episode.cash >= -1e-9 and episode.weight == pytest.approx(1)


def test_rewards_add_up_to_what_is_scored():
    for name, agent in AGENTS.items():
        episode = finish(Episode("crash_2020", 11), agent())
        assert episode.total_reward == pytest.approx(episode.value / CASH - 1 - DRAWDOWN_WEIGHT * episode.max_drawdown), name


def test_half_and_half_scores_par():
    episode = Episode("recent", 5)
    assert replay(episode.start, episode.days, 0.5).result()["score"] == 0.5


@pytest.mark.parametrize("target", [-0.1, 1.1, float("nan"), float("inf")])
def test_bad_targets_are_refused(target):
    with pytest.raises(ValueError):
        Episode().step(target)


def test_dates_stay_hidden():
    seen = Episode("crisis_2008", 2).observe()
    assert seen["price"] == 100 and all(isinstance(v, (int, float)) for v in seen.values())


def test_gymnasium_rules():
    check_env(TradingEnv("recent"), skip_render_check=True)
    env = TradingEnv()
    first = [env.reset(seed=s)[0] for s in (1, 1)]
    assert np.array_equal(*first)
