"""The order book container shared by every data source, plus the matching logic."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Book:
    """A sequence of L2 snapshots.

    Price and size arrays have shape ``(rows, levels)`` with the best level first.
    ``session`` labels continuous stretches of trading, for example one stock on one
    day. Nothing (features, episodes or positions) is allowed to cross a session.
    """

    bid_px: np.ndarray
    bid_sz: np.ndarray
    ask_px: np.ndarray
    ask_sz: np.ndarray
    session: np.ndarray
    tick: float
    name: str = "book"

    def __post_init__(self) -> None:
        shape = self.bid_px.shape
        if any(a.shape != shape for a in (self.bid_sz, self.ask_px, self.ask_sz)):
            raise ValueError("bid and ask arrays must share one (rows, levels) shape")
        if self.session.shape != (shape[0],):
            raise ValueError("session needs one label per row")
        if np.any(self.ask_px[:, 0] <= self.bid_px[:, 0]):
            raise ValueError("book is crossed or locked")
        if np.any(np.diff(self.session) < 0):
            raise ValueError("sessions must be contiguous and in order")

    def __len__(self) -> int:
        return len(self.bid_px)

    @property
    def levels(self) -> int:
        return self.bid_px.shape[1]

    @property
    def mid(self) -> np.ndarray:
        return (self.bid_px[:, 0] + self.ask_px[:, 0]) / 2

    @property
    def spread(self) -> np.ndarray:
        return self.ask_px[:, 0] - self.bid_px[:, 0]

    @property
    def spread_bps(self) -> np.ndarray:
        return self.spread / self.mid * 1e4

    def sessions(self) -> list[tuple[int, int]]:
        """``(start, stop)`` row range of every session, in order."""
        cuts = np.flatnonzero(np.diff(self.session)) + 1
        edges = [0, *cuts.tolist(), len(self)]
        return list(pairwise(edges))

    def side(self, row: int, order: float) -> tuple[np.ndarray, np.ndarray]:
        """Prices and sizes a market order hits: asks if it buys, bids if it sells."""
        if order > 0:
            return self.ask_px[row], self.ask_sz[row]
        return self.bid_px[row], self.bid_sz[row]

    def slice(self, start: int, stop: int) -> Book:
        return Book(
            self.bid_px[start:stop],
            self.bid_sz[start:stop],
            self.ask_px[start:stop],
            self.ask_sz[start:stop],
            self.session[start:stop],
            self.tick,
            self.name,
        )

    @classmethod
    def from_frame(
        cls,
        df: pd.DataFrame,
        levels: int = 5,
        tick: float = 0.01,
        session: np.ndarray | None = None,
        name: str = "book",
    ) -> Book:
        """Build a book from ``bid_price_1 .. ask_size_N`` columns."""

        def side(prefix: str) -> np.ndarray:
            cols = [f"{prefix}_{i}" for i in range(1, levels + 1)]
            return df[cols].to_numpy(dtype=np.float64)

        if session is None:
            session = np.zeros(len(df), dtype=np.int64)
        return cls(
            side("bid_price"),
            side("bid_size"),
            side("ask_price"),
            side("ask_size"),
            np.asarray(session),
            tick,
            name,
        )


def walk_book(prices: np.ndarray, sizes: np.ndarray, qty: float) -> tuple[float, float]:
    """Fill a market order against one side of one snapshot.

    Returns ``(notional, filled)``. The order eats the best level first and then moves
    deeper. Whatever the visible book cannot absorb is cancelled, so ``filled`` can be
    smaller than ``qty``. A level with no size (a gap in the feed) is skipped.
    """
    notional, filled = 0.0, 0.0
    for price, size in zip(prices, sizes, strict=True):
        if filled >= qty:
            break
        take = min(qty - filled, size)
        if take > 0:
            notional += price * take
            filled += take
    return float(notional), float(filled)
