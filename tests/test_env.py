import numpy as np
import pytest
from conftest import make_book
from gymnasium.utils.env_checker import check_env

from lob_gym import Book, EnvConfig, LOBEnv
from lob_gym.economics import cost_vs_move, perfect_foresight
from lob_gym.evaluate import evaluate
from lob_gym.features import SIGNED
from lob_gym.policies import ImbalanceRule, RandomPolicy, buy_and_hold


@pytest.mark.filterwarnings("ignore")
def test_passes_the_gymnasium_checker(synthetic):
    check_env(LOBEnv(synthetic.book, render_mode="ansi"), skip_render_check=True)


def test_same_seed_same_episode(synthetic):
    a, b = (LOBEnv(synthetic.book, EnvConfig(mirror=True)) for _ in range(2))
    np.testing.assert_array_equal(a.reset(seed=7)[0], b.reset(seed=7)[0])
    np.testing.assert_array_equal(a.step([0.6])[0], b.step([0.6])[0])


def test_mirrored_episode_swaps_buying_and_selling(synthetic):
    env = LOBEnv(synthetic.book, EnvConfig(mirror=True, episode_steps=20))
    seed = 0
    while env.reset(seed=seed) and env._side > 0:
        seed += 1
    start, reward = env._start, env.step([1.0])[1]
    assert env.position == -env.config.max_position
    seen = env.reset(seed=seed)[0]
    plain = env.reset(options={"start": start})[0]
    np.testing.assert_array_equal(seen[: len(SIGNED)], -plain[: len(SIGNED)])
    np.testing.assert_array_equal(seen[len(SIGNED) :], plain[len(SIGNED) :])
    assert env.step([-1.0])[1] == reward


def test_rejects_a_crossed_book():
    with pytest.raises(ValueError, match="crossed"):
        make_book([100, 100], half_spread=0.0)


def test_rejects_spans_that_are_too_short(synthetic):
    with pytest.raises(ValueError, match="long enough"):
        LOBEnv(synthetic.book, spans=[(0, 100)])


def test_render_shows_the_ladder(synthetic):
    env = LOBEnv(synthetic.book)
    env.reset(options={"start": 0})
    lines = env.render().splitlines()
    assert len(lines) == 2 * synthetic.book.levels + 1
    assert "mid" in lines[synthetic.book.levels]


def test_break_even_hit_rate_by_hand():
    # The mid moves 1.0 every row on a price of 100 and the spread is 0.5.
    book = make_book([100, 101, 100, 101], half_spread=0.25)
    row = cost_vs_move(book, horizons=[1])[0]
    moves = [1 / 100, 1 / 101, 1 / 100]
    spreads = [0.5 / 100, 0.5 / 101, 0.5 / 100, 0.5 / 101]
    assert row["move_bps"] == pytest.approx(np.mean(moves) * 1e4)
    assert row["hit_rate"] == pytest.approx((1 + np.mean(spreads) / np.mean(moves)) / 2)


def trending_book(rng) -> Book:
    return make_book(100 + np.cumsum(rng.normal(0, 0.05, 2_000)), sizes=(500, 500, 500))


def test_perfect_foresight_beats_every_other_policy(rng):
    env = LOBEnv(trending_book(rng), EnvConfig(episode_steps=40))
    others = [ImbalanceRule(), RandomPolicy(), buy_and_hold]
    best = [play_plan(env, start) for start in env.episode_starts()]
    for policy in others:
        assert (np.array(best) >= evaluate(env, policy)["net"] - 1e-9).all()
    assert min(best) >= 0, "it can always choose not to trade"


def play_plan(env: LOBEnv, start: int) -> float:
    plan = perfect_foresight(env, start)
    env.reset(options={"start": start})
    return sum(env.step([a])[1] for a in plan)
