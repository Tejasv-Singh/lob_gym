import numpy as np
import pytest

from lob_gym.book import Book
from lob_gym.datasets import load_synthetic


def make_book(mids, half_spread=0.01, sizes=(100, 100, 100), tick=0.01, session=None) -> Book:
    """A tidy book around the given mid-prices, with the same sizes on both sides."""
    mids = np.asarray(mids, dtype=float)
    depth = np.arange(len(sizes)) * tick
    size = np.tile(np.asarray(sizes, dtype=float), (len(mids), 1))
    session = np.zeros(len(mids), dtype=int) if session is None else np.asarray(session)
    return Book(
        bid_px=mids[:, None] - half_spread - depth,
        bid_sz=size.copy(),
        ask_px=mids[:, None] + half_spread + depth,
        ask_sz=size.copy(),
        session=session,
        tick=tick,
    )


@pytest.fixture(scope="session")
def synthetic():
    return load_synthetic(rows=6_000, seed=3)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
