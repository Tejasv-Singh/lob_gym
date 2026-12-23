"""Orders must fill at prices the book really offered."""

import numpy as np
import pytest
from conftest import make_book

from lob_gym import EnvConfig, LOBEnv
from lob_gym.book import walk_book


def test_small_order_fills_at_the_touch():
    assert walk_book(np.array([10.0, 11.0]), np.array([5.0, 5.0]), 3) == (30.0, 3)


def test_large_order_walks_down_the_book():
    notional, filled = walk_book(np.array([10.0, 11.0, 12.0]), np.array([5.0, 5.0, 5.0]), 12)
    assert filled == 12
    assert notional == 5 * 10 + 5 * 11 + 2 * 12


def test_order_bigger_than_the_book_is_cut_short():
    assert walk_book(np.array([10.0, 11.0]), np.array([5.0, 5.0]), 50) == (105.0, 10)


def test_empty_levels_are_skipped():
    # Feeds pad missing levels with price 0 and size 0. They must never be traded.
    assert walk_book(np.array([10.0, 0.0, 12.0]), np.array([5.0, 0.0, 5.0]), 8) == (86.0, 8)


@pytest.mark.parametrize(("action", "side"), [(1.0, "ask"), (-1.0, "bid")])
def test_order_fills_one_row_after_the_decision(action, side):
    book = make_book([100, 105, 105, 105, 105, 105, 105])
    env = LOBEnv(book, EnvConfig(max_position=10, decision_every=2, latency=1, episode_steps=2))
    env.reset(options={"start": 0})
    env.step([action])
    touch = {"ask": book.ask_px, "bid": book.bid_px}[side][1, 0]
    assert env.cash == pytest.approx(-action * 10 * touch)
    assert env.position == action * 10


def test_fills_are_never_better_than_the_touch(synthetic, rng):
    book = synthetic.book
    for row in rng.integers(0, len(book), 200):
        qty = int(rng.integers(1, 1_500))
        for px, sz, worse in ((book.ask_px, book.ask_sz, 1), (book.bid_px, book.bid_sz, -1)):
            notional, filled = walk_book(px[row], sz[row], qty)
            assert filled == min(qty, sz[row].sum())
            assert worse * (notional / filled - px[row, 0]) >= -1e-9


def test_partial_fill_leaves_a_partial_position():
    book = make_book([100] * 7, sizes=(3, 2, 1))
    env = LOBEnv(book, EnvConfig(max_position=10, decision_every=2, episode_steps=2))
    env.reset(options={"start": 0})
    _, _, _, _, info = env.step([1.0])
    assert info["filled"] == env.position == 6


def test_small_changes_inside_the_deadband_do_not_trade():
    env = LOBEnv(
        make_book([100] * 9), EnvConfig(max_position=10, decision_every=2, episode_steps=3)
    )
    env.reset(options={"start": 0})
    env.step([0.1])
    assert env.ledger.trades == 0
    env.step([0.5])
    assert env.position == 5
