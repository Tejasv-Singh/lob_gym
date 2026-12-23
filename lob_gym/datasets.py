"""Data sources. Each loader returns a :class:`Dataset`: one book plus its splits.

* ``pulse``      700.HK from Simudyne's Pulse market simulator (committed in ``data/``)
* ``fi2010``     five Helsinki stocks over ten days in June 2010, real exchange data
* ``synthetic``  a random walk with no signal in it, for tests and smoke runs

A loader that cannot find its data raises. It never swaps in another source.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lob_gym.book import Book

ROOT = Path(__file__).resolve().parent.parent
PULSE_FILE = ROOT / "data" / "lob_features.parquet"
FI2010_CACHE = ROOT / "data" / "cache" / "fi2010.npz"

# The dataset is CC BY 4.0 (Ntakaris et al., 2018). This is the copy that ships with the
# DeepLOB paper's code, pinned to one commit and checked against its hash.
FI2010_URL = (
    "https://raw.githubusercontent.com/zcakhaa/"
    "DeepLOB-Deep-Convolutional-Neural-Networks-for-Limit-Order-Books/"
    "ff14d7c2fd38bdfc143389786993d0f0236d4eb8/data/data.zip"
)
FI2010_SHA256 = "7a5564290a504bdc104dccaf44aa6c0b3857bf1db6b0517b9b88577c2def3e5f"
FI2010_FILES = (
    ("Train_Dst_NoAuction_DecPre_CF_7.txt", 7),
    ("Test_Dst_NoAuction_DecPre_CF_7.txt", 1),
    ("Test_Dst_NoAuction_DecPre_CF_8.txt", 1),
    ("Test_Dst_NoAuction_DecPre_CF_9.txt", 1),
)
FI2010_STOCKS = 5

Span = tuple[int, int]


@dataclass(frozen=True)
class Dataset:
    """A book and the row ranges that belong to each split. Splits never overlap."""

    book: Book
    splits: dict[str, list[Span]]


# --------------------------------------------------------------------------- pulse


def load_pulse(
    path: str | Path = PULSE_FILE,
    levels: int = 5,
    max_spread_ticks: float = 10,
    fractions: tuple[float, float] = (0.6, 0.2),
) -> Dataset:
    """One simulated day of 700.HK, split by time into train, validation and test.

    Rows whose spread is wider than ``max_spread_ticks`` are dropped. They come from the
    opening seconds and two short sweeps where one side of the simulated book is empty,
    and the mid-price there is meaningless. The test looks at one row only, so dropping
    them uses no future information.
    """
    tick = 0.5
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run `lob-gym fetch pulse` to download it.")
    df = pd.read_parquet(path)
    wide = (df["ask_price_1"] - df["bid_price_1"]) > max_spread_ticks * tick
    df = df[~wide].reset_index(drop=True)
    session = (df["timestamp"].dt.hour >= 13).to_numpy().astype(np.int64)
    book = Book.from_frame(df, levels, tick, session, "700.HK (Pulse simulation)")
    return Dataset(book, chronological_splits(book, fractions))


def chronological_splits(book: Book, fractions: tuple[float, float]) -> dict[str, list[Span]]:
    """Cut by time into train, validation and test, without crossing a session."""
    a = int(len(book) * fractions[0])
    b = int(len(book) * sum(fractions))
    return {
        name: clip_to_sessions(book, lo, hi)
        for name, lo, hi in (("train", 0, a), ("val", a, b), ("test", b, len(book)))
    }


def clip_to_sessions(book: Book, lo: int, hi: int) -> list[Span]:
    spans = [(max(lo, s), min(hi, e)) for s, e in book.sessions()]
    return [(s, e) for s, e in spans if e > s]


def fetch_pulse(symbol: str, date: str, path: str | Path = PULSE_FILE) -> Path:
    """Download a cached simulation from the Pulse API. Needs ``PULSE_API_KEY``."""
    from simudyne import PulseABM

    client = PulseABM(api_key=os.environ["PULSE_API_KEY"])
    cached = client.simulation.list_cached(symbol=symbol, date=date)
    sim_id = cached["simulations"][0]["example_sim_id"]
    df = client.simulation.get_sim_data(sim_id).to_pandas()
    df = df.dropna(subset=["ask_price_1", "bid_price_1"]).fillna(0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return path


# -------------------------------------------------------------------------- fi2010


def load_fi2010(path: str | Path = FI2010_CACHE, levels: int = 5) -> Dataset:
    """Real order books: train on days 1-6, validate on day 7, test on days 8-10.

    Each row is a snapshot taken every ten order book events. The published files hold
    decimal-scaled values, which are undone here to get back to euros and shares.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run `lob-gym fetch fi2010` to download it.")
    with np.load(path) as f:
        raw, stock, day = f["book"], f["stock"], f["day"]
    session = np.cumsum(np.r_[0, (np.diff(stock) != 0) | (np.diff(day) != 0)])
    raw = raw.astype(np.float64)
    book = Book(
        bid_px=raw[:, 2::4][:, :levels] / 100,
        bid_sz=raw[:, 3::4][:, :levels],
        ask_px=raw[:, 0::4][:, :levels] / 100,
        ask_sz=raw[:, 1::4][:, :levels],
        session=session,
        tick=0.01,
        name="FI-2010 (Nasdaq Helsinki)",
    )
    splits: dict[str, list[Span]] = {"train": [], "val": [], "test": []}
    for start, stop in book.sessions():
        d = int(day[start])
        splits["train" if d <= 6 else "val" if d == 7 else "test"].append((start, stop))
    return Dataset(book, splits)


def fetch_fi2010(path: str | Path = FI2010_CACHE, archive: str | Path | None = None) -> Path:
    """Download FI-2010 (56 MB), verify it, and cache the order book columns."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if archive is None:
        archive = path.parent / "fi2010.zip"
        if not archive.exists():
            urllib.request.urlretrieve(FI2010_URL, archive)
    digest = hashlib.sha256(Path(archive).read_bytes()).hexdigest()
    if digest != FI2010_SHA256:
        raise ValueError(f"{archive} has SHA-256 {digest}, expected {FI2010_SHA256}")

    books, stocks, days, first_day = [], [], [], 1
    with zipfile.ZipFile(archive) as z:
        for filename, n_days in FI2010_FILES:
            with z.open(filename) as f:
                book = parse_fi2010(f)
            stock, day = label_fi2010(book, n_days)
            books.append(book)
            stocks.append(stock)
            days.append(day + first_day)
            first_day += n_days
    np.savez_compressed(
        path, book=np.concatenate(books), stock=np.concatenate(stocks), day=np.concatenate(days)
    )
    return path


def parse_fi2010(lines) -> np.ndarray:
    """Read the 40 raw book rows (ask px, ask size, bid px, bid size) x 10 levels.

    Files are transposed, with one feature per line. Prices come back in cents and sizes in
    shares, both as exact integers.
    """
    rows = [np.array(next(lines).split(), dtype=np.float64) for _ in range(40)]
    raw = np.stack(rows, axis=1)
    raw[:, 0::2] *= 1e4
    raw[:, 1::2] *= 1e5
    return np.rint(raw).astype(np.int32)


def label_fi2010(book: np.ndarray, n_days: int) -> tuple[np.ndarray, np.ndarray]:
    """Recover which stock and day each row belongs to.

    The files concatenate five stocks, and each stock's days, without marking the joins.
    A change of stock is a price jump of more than 25 %. A new day replaces the whole
    book, so the ``n_days - 1`` joins inside a stock are the rows that share the fewest
    (price, size) pairs with the row before. A tie for the last place would make the
    choice arbitrary, so that raises, as does a wrong number of stocks.
    """
    mid = book[:, 0] + book[:, 2]
    stock = np.cumsum(np.r_[0, np.abs(np.diff(np.log(mid))) > np.log(1.25)])
    if stock[-1] != FI2010_STOCKS - 1:
        raise ValueError(f"found {stock[-1] + 1} stocks, expected {FI2010_STOCKS}")

    pairs = (book[:, 0::2].astype(np.int64) << 32) | book[:, 1::2]
    shared = (pairs[1:, :, None] == pairs[:-1, None, :]).any(axis=2).sum(axis=1)
    day = np.zeros(len(book), dtype=np.int64)
    for s in range(FI2010_STOCKS):
        rows = np.flatnonzero(stock == s)
        overlap = shared[rows[:-1]]
        order = np.argsort(overlap, kind="stable")
        joins = order[: n_days - 1]
        if n_days > 1 and overlap[order[n_days - 2]] == overlap[order[n_days - 1]]:
            raise ValueError(f"stock {s}: day boundaries are ambiguous")
        new_day = np.zeros(len(rows), dtype=np.int64)
        new_day[joins + 1] = 1
        day[rows] = np.cumsum(new_day)
    return stock, day


# ----------------------------------------------------------------------- synthetic


def load_synthetic(
    rows: int = 10_000, levels: int = 5, seed: int = 0, tick: float = 0.01
) -> Dataset:
    """A book around a driftless random walk. Nothing in it predicts anything."""
    rng = np.random.default_rng(seed)
    steps = rng.choice([-1, 0, 1], size=rows, p=[0.1, 0.8, 0.1])
    bid = np.round(100 / tick) + np.cumsum(steps)
    gap = 1 + (rng.random(rows) < 0.2)
    offsets = np.arange(levels)
    size = 200 * 0.8**offsets
    book = Book(
        bid_px=(bid[:, None] - offsets) * tick,
        bid_sz=np.ceil(size * rng.lognormal(0, 0.4, (rows, levels))),
        ask_px=((bid + gap)[:, None] + offsets) * tick,
        ask_sz=np.ceil(size * rng.lognormal(0, 0.4, (rows, levels))),
        session=np.zeros(rows, dtype=np.int64),
        tick=tick,
        name="synthetic",
    )
    return Dataset(book, chronological_splits(book, (0.6, 0.2)))


LOADERS = {"pulse": load_pulse, "fi2010": load_fi2010, "synthetic": load_synthetic}


def load(name: str, **kwargs) -> Dataset:
    return LOADERS[name](**kwargs)
