"""Can any strategy make money here? Three checks that need no learning at all.

1. ``cost_vs_move``       how far does the price move, against what a round trip costs?
2. ``signal_edge``        how much of that move do the book signals predict?
3. ``perfect_foresight``  what would a trader who knows the future make?
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from lob_gym.book import Book, walk_book
from lob_gym.costs import NO_FEES, FeeSchedule
from lob_gym.env import LOBEnv
from lob_gym.features import SIGNED

HORIZONS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000)


def round_trip_cost(book: Book, fees: FeeSchedule = NO_FEES) -> float:
    """Average cost in bps of buying and selling back at the touch, fees included."""
    return float(book.spread_bps.mean() + 2 * fees.bps)


def forward_moves(book: Book, horizon: int, spans: Sequence[tuple[int, int]]) -> np.ndarray:
    """Mid-price change in bps over the next ``horizon`` rows, never crossing a span."""
    mid = book.mid
    parts = [
        (mid[lo + horizon : hi] / mid[lo : hi - horizon] - 1) * 1e4
        for lo, hi in spans
        if hi - lo > horizon
    ]
    return np.concatenate(parts) if parts else np.empty(0)


def cost_vs_move(
    book: Book, fees: FeeSchedule = NO_FEES, horizons: Sequence[int] = HORIZONS
) -> list[dict[str, float]]:
    """For each holding period, the average move and the hit rate needed to break even.

    Always trading with the right sign ``p`` of the time earns ``(2p - 1) * E|move|`` per
    round trip, so breaking even needs ``p = (1 + cost / E|move|) / 2``. Above 100 % even
    a perfect forecaster who trades every time loses money.
    """
    cost = round_trip_cost(book, fees)
    rows = []
    for h in horizons:
        moves = forward_moves(book, h, book.sessions())
        size = float(np.abs(moves).mean())
        rows.append({"horizon": h, "move_bps": size, "hit_rate": (1 + cost / size) / 2})
    return rows


def signal_edge(
    book: Book,
    features: np.ndarray,
    splits: dict[str, list[tuple[int, int]]],
    horizon: int,
    top: float = 0.1,
    latency: int = 1,
) -> dict[str, float]:
    """Out-of-sample move captured by a linear forecast of the book signals.

    The forecast is fitted on the training split. ``edge_bps`` is the average move in the
    predicted direction, over the ``top`` share of test rows where it is most confident.
    There is no intercept, so the fit cannot learn that one day simply went up.
    """
    signed = features[:, : len(SIGNED)].astype(np.float64)
    mid = book.mid

    def rows(split: str) -> tuple[np.ndarray, np.ndarray]:
        reach = horizon + latency
        t = np.concatenate([np.arange(lo, max(lo, hi - reach)) for lo, hi in splits[split]])
        return signed[t], (mid[t + reach] / mid[t + latency] - 1) * 1e4

    x, y = rows("train")
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    x, y = rows("test")
    forecast = x @ beta
    confident = np.abs(forecast) >= np.quantile(np.abs(forecast), 1 - top)
    captured = np.sign(forecast) * y
    return {
        "horizon": horizon,
        "correlation": float(np.corrcoef(forecast, y)[0, 1]),
        "edge_bps": float(captured[confident].mean()),
        "edge_all_bps": float(captured.mean()),
    }


def perfect_foresight(env: LOBEnv, start: int) -> np.ndarray:
    """The best sequence of actions in hindsight, for one episode of ``env``.

    Dynamic programming over holding -1, 0 or +1 times the maximum position, with the
    same fills, fees and latency the agent faces. This is a ceiling, not a strategy.
    """
    cfg, book = env.config, env.book
    steps, size = cfg.episode_steps, cfg.max_position
    fills = start + np.arange(steps + 1) * cfg.decision_every + cfg.latency
    mid = book.mid[fills]

    def cost(row: int, units: int) -> float:
        """Spread and fees for a signed order. Infinite if the book is too thin."""
        if units == 0:
            return 0.0
        if not cfg.cross_spread:
            return cfg.fees.charge(abs(units) * book.mid[row])
        px, sz = book.side(row, units)
        notional, filled = walk_book(px, sz, abs(units))
        if filled < abs(units):
            return np.inf
        return abs(notional - filled * book.mid[row]) + cfg.fees.charge(notional)

    positions = (-size, 0, size)
    value = np.array([-cost(fills[-1], -p) for p in positions])
    best = np.zeros((steps, 3), dtype=np.int64)
    for t in range(steps - 1, -1, -1):
        hold = np.array(positions) * (mid[t + 1] - mid[t]) + value
        change = {u: cost(fills[t], u) for u in (-2 * size, -size, 0, size, 2 * size)}
        options = np.array([hold - [change[q - p] for q in positions] for p in positions])
        best[t] = options.argmax(axis=1)
        value = options.max(axis=1)

    state, actions = 1, np.empty(steps, dtype=np.float32)
    for t in range(steps):
        state = best[t, state]
        actions[t] = positions[state] / size
    return actions
