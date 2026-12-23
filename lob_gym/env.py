"""The trading environment.

At each step the agent sees the book at row ``t`` and picks a target position. The order
goes out as a market order and fills against the book ``latency`` rows later, walking
down the levels and paying fees. The agent then waits until row ``t + decision_every``.

The reward is the change in account equity over the step, marked at the mid-price. It
needs no peek at future prices: the spread and the fees show up at once, and a good
forecast is only rewarded when the price really moves. At the end of an episode the
position is closed at market, so an episode's total is money the agent could keep.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from lob_gym.book import Book, walk_book
from lob_gym.costs import NO_FEES, FeeSchedule
from lob_gym.features import SIGNED, compute_features


@dataclass(frozen=True)
class EnvConfig:
    max_position: int = 20  # units held at full size, long or short
    decision_every: int = 10  # book rows between decisions
    latency: int = 1  # rows between seeing the book and trading on it
    episode_steps: int = 200  # decisions per episode
    deadband: float = 0.2  # position changes smaller than this share are ignored
    cross_spread: bool = True  # False fills at mid, only for the frictionless control
    fees: FeeSchedule = NO_FEES
    mirror: bool = False  # flip half of the episodes (bids <-> asks) during training
    reward_scale: float = 1.0

    def __post_init__(self) -> None:
        if not 0 <= self.latency <= self.decision_every:
            raise ValueError("latency must lie between 0 and decision_every")

    @property
    def episode_rows(self) -> int:
        """Rows an episode touches, including the one its final order fills on."""
        return self.episode_steps * self.decision_every + self.latency + 1


@dataclass
class Ledger:
    """Where the money went. ``net`` always equals the change in account equity."""

    gross: float = 0.0  # price moves on the inventory held
    spread: float = 0.0  # paid for crossing the spread and walking the book
    fees: float = 0.0
    volume: float = 0.0
    trades: int = 0

    @property
    def net(self) -> float:
        return self.gross - self.spread - self.fees


class LOBEnv(gym.Env):
    metadata: ClassVar[dict] = {"render_modes": ["ansi"]}

    def __init__(
        self,
        book: Book,
        config: EnvConfig | None = None,
        spans: Sequence[tuple[int, int]] | None = None,
        features: np.ndarray | None = None,
        render_mode: str | None = None,
    ) -> None:
        """``spans`` limits episodes to those row ranges, for example the training split."""
        self.book = book
        self.config = config or EnvConfig()
        self.render_mode = render_mode
        self.features = compute_features(book) if features is None else features
        self._mid = book.mid
        self._flip = np.ones(self.features.shape[1], dtype=np.float32)
        self._flip[: len(SIGNED)] = -1.0

        need = self.config.episode_rows
        spans = book.sessions() if spans is None else spans
        self._spans = [(lo, hi) for lo, hi in spans if hi - lo >= need]
        if not self._spans:
            raise ValueError(f"no span is long enough for an episode of {need} rows")
        starts = np.array([hi - lo - need + 1 for lo, hi in self._spans], dtype=np.float64)
        self._span_weights = starts / starts.sum()

        # Book features, then the position held and the share of the episode left.
        size = self.features.shape[1] + 2
        self.observation_space = spaces.Box(-1.0, 1.0, (size,), np.float32)
        # Target position as a share of max_position: -1 is fully short, +1 fully long.
        self.action_space = spaces.Box(-1.0, 1.0, (1,), np.float32)

    # ------------------------------------------------------------------ gym API

    def episode_starts(self) -> list[int]:
        """Start rows of the back-to-back episodes that tile the spans, for evaluation."""
        n = self.config.episode_rows
        return [row for lo, hi in self._spans for row in range(lo, hi - n + 1, n)]

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        self._side = 1.0
        if options and "start" in options:
            self._start = int(options["start"])
        else:
            lo, hi = self._spans[self.np_random.choice(len(self._spans), p=self._span_weights)]
            self._start = int(self.np_random.integers(lo, hi - self.config.episode_rows + 1))
            if self.config.mirror and self.np_random.random() < 0.5:
                self._side = -1.0

        self._row = self._start
        self._step = 0
        self.position = 0.0
        self.cash = 0.0
        self.ledger = Ledger()
        self._marked_at = self._row
        self._equity = 0.0
        self._to_bps = 1e4 / (self.config.max_position * self._mid[self._start])
        return self._observe(), self._info(0.0)

    def step(self, action):
        cfg = self.config
        target = float(np.clip(np.asarray(action).reshape(-1)[0], -1.0, 1.0)) * self._side
        order = np.rint(target * cfg.max_position) - self.position
        if abs(order) < cfg.deadband * cfg.max_position:
            order = 0.0
        filled = self._trade(order, self._row + cfg.latency)

        self._step += 1
        self._row += cfg.decision_every
        done = self._step >= cfg.episode_steps
        if done:
            filled += self._trade(-self.position, self._row + cfg.latency, liquidate=True)
        else:
            self._mark(self._row)

        equity = self.cash + self.position * self._mid[self._marked_at]
        reward = (equity - self._equity) * self._to_bps * cfg.reward_scale
        self._equity = equity
        return self._observe(), float(reward), done, False, self._info(filled)

    def render(self) -> str:
        """The book as a text ladder, best prices in the middle."""
        r, book = self._row, self.book
        biggest = max(book.bid_sz[r].max(), book.ask_sz[r].max(), 1.0)

        def line(side: str, price: float, size: float) -> str:
            return f"  {side} {price:>10.2f} {size:>8.0f}  {'█' * round(24 * size / biggest)}"

        asks = [line("ask", book.ask_px[r, i], book.ask_sz[r, i]) for i in range(book.levels)]
        bids = [line("bid", book.bid_px[r, i], book.bid_sz[r, i]) for i in range(book.levels)]
        middle = (
            f"  --- mid {self._mid[r]:.3f}  spread {book.spread_bps[r]:.1f} bps  "
            f"position {self.position:+.0f}  net {self.ledger.net:+.2f}"
        )
        return "\n".join([*reversed(asks), middle, *bids])

    # ----------------------------------------------------------------- internals

    def _mark(self, row: int) -> None:
        """Credit the move in the mid-price since the last mark to the position held."""
        self.ledger.gross += self.position * float(self._mid[row] - self._mid[self._marked_at])
        self._marked_at = row

    def _trade(self, order: float, row: int, liquidate: bool = False) -> float:
        """Send a market order for ``order`` units (signed) into the book at ``row``."""
        self._mark(row)
        if order == 0:
            return 0.0
        sign, qty, mid = float(np.sign(order)), float(abs(order)), float(self._mid[row])
        if self.config.cross_spread:
            px, sz = self.book.side(row, order)
            notional, filled = walk_book(px, sz, qty)
            if liquidate and filled < qty:
                # Too big for the visible book: the rest goes at the deepest price shown.
                notional += float(px[sz > 0][-1]) * (qty - filled)
                filled = qty
        else:
            notional, filled = qty * mid, qty
        if filled == 0:
            return 0.0

        fee = self.config.fees.charge(notional)
        self.cash -= sign * notional + fee
        self.position += sign * filled
        self.ledger.spread += sign * (notional - filled * mid)
        self.ledger.fees += fee
        self.ledger.volume += notional
        self.ledger.trades += 1
        return sign * filled

    def _observe(self) -> np.ndarray:
        row = self.features[self._row]
        if self._side < 0:
            row = row * self._flip
        held = self._side * self.position / self.config.max_position
        left = 1.0 - self._step / self.config.episode_steps
        return np.r_[row, held, left].astype(np.float32)

    def _info(self, filled: float) -> dict:
        return {"row": self._row, "position": self.position, "filled": filled}
