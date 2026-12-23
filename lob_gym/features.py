"""Order book signals.

Every feature at row ``t`` uses rows ``<= t`` of the same session and nothing else.
The scales are fixed by hand, so there is no fitted scaler that could carry information
from the test period back into training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lob_gym.book import Book

WINDOWS = (10, 50, 250)

# Signed features change sign if the book is mirrored (bids swapped with asks).
SIGNED = (
    "obi_1",
    "obi",
    "weighted_obi",
    *(f"ofi_{w}" for w in WINDOWS),
    *(f"return_{w}" for w in WINDOWS),
)
UNSIGNED = ("spread_ticks", "relative_depth", "volatility")
NAMES = SIGNED + UNSIGNED


def order_book_imbalance(bid_sz: np.ndarray, ask_sz: np.ndarray) -> np.ndarray:
    """(bid - ask) / (bid + ask) over the given levels, in [-1, 1]."""
    bid, ask = bid_sz.sum(axis=1), ask_sz.sum(axis=1)
    return (bid - ask) / np.maximum(bid + ask, 1e-9)


def weighted_imbalance(bid_sz: np.ndarray, ask_sz: np.ndarray) -> np.ndarray:
    """Per-level imbalance averaged with weights 1, 1/2, 1/3, ..."""
    weights = 1.0 / np.arange(1, bid_sz.shape[1] + 1)
    per_level = (bid_sz - ask_sz) / np.maximum(bid_sz + ask_sz, 1e-9)
    return per_level @ weights / weights.sum()


def order_flow_imbalance(book: Book) -> np.ndarray:
    """Best-level order flow imbalance, Cont, Kukanov & Stoikov (2014).

    A price that improves counts the whole new queue, a price that retreats counts the
    whole lost queue, and an unchanged price counts the change in size.
    """
    pb, qb = book.bid_px[:, 0], book.bid_sz[:, 0]
    pa, qa = book.ask_px[:, 0], book.ask_sz[:, 0]
    flow = np.zeros(len(book))
    flow[1:] = (
        np.where(pb[1:] >= pb[:-1], qb[1:], 0.0)
        - np.where(pb[1:] <= pb[:-1], qb[:-1], 0.0)
        - np.where(pa[1:] <= pa[:-1], qa[1:], 0.0)
        + np.where(pa[1:] >= pa[:-1], qa[:-1], 0.0)
    )
    for start, _ in book.sessions():
        flow[start] = 0.0
    return flow


def compute_features(book: Book) -> np.ndarray:
    """Feature matrix of shape ``(rows, len(NAMES))``, roughly in [-1, 1]."""
    out = np.empty((len(book), len(NAMES)), dtype=np.float32)
    flow = order_flow_imbalance(book)
    for start, stop in book.sessions():
        out[start:stop] = _session_features(book.slice(start, stop), flow[start:stop])
    return out


def _session_features(book: Book, flow: np.ndarray) -> np.ndarray:
    columns: dict[str, np.ndarray] = {
        "obi_1": order_book_imbalance(book.bid_sz[:, :1], book.ask_sz[:, :1]),
        "obi": order_book_imbalance(book.bid_sz, book.ask_sz),
        "weighted_obi": weighted_imbalance(book.bid_sz, book.ask_sz),
    }

    mid = pd.Series(book.mid)
    flow_s = pd.Series(flow)
    spread = book.spread
    for w in WINDOWS:
        net = flow_s.rolling(w, min_periods=1).sum()
        gross = flow_s.abs().rolling(w, min_periods=1).sum()
        columns[f"ofi_{w}"] = (net / gross.clip(lower=1e-9)).to_numpy()

        past = mid.shift(w).fillna(mid.iloc[0]).to_numpy()
        columns[f"return_{w}"] = np.tanh((book.mid - past) / (2 * spread))

    depth = pd.Series(book.bid_sz.sum(axis=1) + book.ask_sz.sum(axis=1))
    typical = depth.rolling(WINDOWS[-1], min_periods=1).mean()
    path = mid.diff().abs().fillna(0.0).rolling(WINDOWS[-1], min_periods=1).sum()
    columns["spread_ticks"] = np.tanh((spread / book.tick - 1) / 4)
    columns["relative_depth"] = np.tanh(np.log((depth / typical).to_numpy()))
    columns["volatility"] = np.tanh(path.to_numpy() / (10 * spread))
    return np.column_stack([columns[name] for name in NAMES]).astype(np.float32)
