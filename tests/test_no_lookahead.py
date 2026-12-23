"""Nothing the agent sees or earns may depend on rows it has not reached yet.

The method: scramble every row after a cut, run again, and demand identical numbers up to
the cut. The last test points the same check at v1's reward, which did read the future,
to show that the check can fail.
"""

import numpy as np
import pytest

from lob_gym import HKEX_2025, Book, EnvConfig, LOBEnv
from lob_gym.datasets import load_pulse
from lob_gym.features import compute_features

CUT = 1_500


def scramble_after(book: Book, cut: int, rng) -> Book:
    """The same book up to and including row ``cut``, and an unrelated one after it."""
    arrays = [a.copy() for a in (book.bid_px, book.bid_sz, book.ask_px, book.ask_sz)]
    shift = np.round(rng.normal(0, 200, len(book) - cut - 1)) * book.tick
    for i, a in enumerate(arrays):
        if i % 2:
            a[cut + 1 :] = rng.integers(1, 5_000, a[cut + 1 :].shape)
        else:
            a[cut + 1 :] += shift[:, None]
    return Book(*arrays, book.session, book.tick)


@pytest.fixture
def pair(synthetic, rng):
    return synthetic.book, scramble_after(synthetic.book, CUT, rng)


def test_features_do_not_see_the_future(pair):
    before, after = (compute_features(b) for b in pair)
    np.testing.assert_array_equal(before[: CUT + 1], after[: CUT + 1])
    assert not np.array_equal(before[CUT + 1 :], after[CUT + 1 :])


@pytest.mark.parametrize("latency", [0, 1, 10])
def test_observations_and_rewards_do_not_see_the_future(pair, rng, latency):
    actions = rng.uniform(-1, 1, 200)
    runs = []
    for book in pair:
        env = LOBEnv(book, EnvConfig(latency=latency, fees=HKEX_2025))
        obs, info = env.reset(options={"start": 0})
        steps = [(info["row"], 0.0, obs)]
        for a in actions:
            obs, reward, _, _, info = env.step([a])
            steps.append((info["row"], reward, obs))
        runs.append(steps)
    compared = 0
    for (row, reward_a, obs_a), (_, reward_b, obs_b) in zip(*runs, strict=True):
        if row <= CUT:
            assert reward_a == reward_b
            np.testing.assert_array_equal(obs_a, obs_b)
            compared += 1
    assert compared == CUT // 10 + 1


def test_features_restart_at_every_session(synthetic):
    book = synthetic.book
    session = (np.arange(len(book)) >= 2_000).astype(int)
    split = Book(book.bid_px, book.bid_sz, book.ask_px, book.ask_sz, session, book.tick)
    alone = book.slice(2_000, len(book))
    np.testing.assert_array_equal(compute_features(split)[2_000:], compute_features(alone))


def test_splits_are_in_time_order_and_episodes_stay_inside_them():
    data = load_pulse()
    train, val, test = (data.splits[k] for k in ("train", "val", "test"))
    assert train[-1][1] == val[0][0]
    assert val[-1][1] == test[0][0]
    for spans in (train, val, test):
        env = LOBEnv(data.book, EnvConfig(), spans, features=np.zeros((len(data.book), 12)))
        env.reset(seed=0)
        starts = env.episode_starts() + [env.reset()[1]["row"] for _ in range(200)]
        for start in starts:
            stop = start + env.config.episode_rows
            assert any(lo <= start and stop <= hi for lo, hi in spans)
            assert book_session_is_constant(data.book, start, stop)


def book_session_is_constant(book: Book, start: int, stop: int) -> bool:
    return book.session[start] == book.session[stop - 1]


def test_the_check_catches_the_reward_v1_used(pair):
    """v1 paid mid[t + 50] - fill at time t. The scramble test has to notice."""
    before, after = (b.mid[50:] - b.ask_px[:-50, 0] for b in pair)
    assert not np.array_equal(before[: CUT + 1], after[: CUT + 1])
