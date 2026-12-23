import numpy as np
import pytest
from conftest import make_book

from lob_gym import Book
from lob_gym.features import (
    NAMES,
    SIGNED,
    compute_features,
    order_book_imbalance,
    order_flow_imbalance,
    weighted_imbalance,
)


def test_imbalance_by_hand():
    bid, ask = np.array([[30.0, 10.0]]), np.array([[10.0, 10.0]])
    assert order_book_imbalance(bid, ask)[0] == pytest.approx(20 / 60)
    # Level 1 gives 0.5 with weight 1, level 2 gives 0 with weight 1/2.
    assert weighted_imbalance(bid, ask)[0] == pytest.approx(0.5 / 1.5)


def quotes(rows):
    pb, qb, pa, qa = (np.array(c, dtype=float)[:, None] for c in zip(*rows, strict=True))
    return Book(pb, qb, pa, qa, np.zeros(len(rows), dtype=int), tick=1.0)


@pytest.mark.parametrize(
    ("after", "expected"),
    [
        ((10, 80, 12, 50), 30),  # bid queue grows by 30
        ((10, 50, 12, 20), 30),  # ask queue shrinks by 30
        ((11, 40, 12, 50), 40),  # better bid: its whole queue is new demand
        ((9, 70, 12, 50), -50),  # bid retreats: the old queue of 50 is gone
        ((10, 50, 13, 90), 50),  # ask retreats: the old queue of 50 is gone
        ((10, 50, 11, 25), -25),  # better ask: its whole queue is new supply
    ],
)
def test_order_flow_imbalance_by_hand(after, expected):
    book = quotes([(10, 50, 12, 50), after])
    assert order_flow_imbalance(book).tolist() == [0, expected]


def test_features_are_bounded_and_finite(synthetic):
    x = compute_features(synthetic.book)
    assert x.shape == (len(synthetic.book), len(NAMES))
    assert np.isfinite(x).all()
    assert np.abs(x).max() <= 1


def test_mirroring_the_book_flips_exactly_the_signed_features(synthetic):
    b = synthetic.book
    mirrored = Book(200 - b.ask_px, b.ask_sz, 200 - b.bid_px, b.bid_sz, b.session, b.tick)
    x, y = compute_features(b), compute_features(mirrored)
    n = len(SIGNED)
    np.testing.assert_allclose(y[:, :n], -x[:, :n], atol=1e-5)
    np.testing.assert_allclose(y[:, n:], x[:, n:], atol=1e-5)


def test_thin_first_rows_do_not_blow_up():
    assert np.isfinite(compute_features(make_book([100, 100]))).all()
