import io

import numpy as np
import pytest

from lob_gym import datasets


@pytest.mark.parametrize("name", ["pulse", "fi2010"])
def test_missing_data_raises_instead_of_falling_back(tmp_path, name):
    with pytest.raises(FileNotFoundError, match=f"lob-gym fetch {name}"):
        datasets.load(name, path=tmp_path / "nothing")


def test_pulse_data_is_complete_and_clean():
    book = datasets.load_pulse().book
    assert len(book) == 153_357  # 153,542 rows, minus 185 with an empty side
    assert book.spread.max() <= 5
    assert len(book.sessions()) == 2  # morning and afternoon


def fake_fi2010(n_days: int, rows_per_day: int = 30, seed: int = 0) -> np.ndarray:
    """Five stocks at very different prices, in the integer layout of the parsed files."""
    rng = np.random.default_rng(seed)
    days = []
    for price in (2_600, 1_200, 1_700, 1_250, 3_500):
        for day in range(n_days):
            level = np.arange(10)
            row = np.empty(40, dtype=np.int32)
            row[0::4], row[2::4] = price + day * 15 + 1 + level, price + day * 15 - 1 - level
            row[1::2] = rng.integers(1, 5_000, 20)
            block = np.tile(row, (rows_per_day, 1))
            block[:, 1] += np.arange(rows_per_day)  # only the best ask changes within a day
            days.append(block)
    return np.concatenate(days)


def test_fi2010_joins_are_found():
    stock, day = datasets.label_fi2010(fake_fi2010(3), n_days=3)
    np.testing.assert_array_equal(stock, np.repeat(np.arange(5), 90))
    np.testing.assert_array_equal(day, np.tile(np.repeat(np.arange(3), 30), 5))


def test_fi2010_wrong_layout_raises():
    with pytest.raises(ValueError, match="ambiguous"):
        datasets.label_fi2010(fake_fi2010(1), n_days=3)
    with pytest.raises(ValueError, match="stocks"):
        datasets.label_fi2010(fake_fi2010(1)[:60], n_days=1)


def test_fi2010_parser_undoes_the_scaling():
    book = fake_fi2010(1)
    scaled = book.astype(float)
    scaled[:, 0::2] /= 1e4
    scaled[:, 1::2] /= 1e5
    text = "\n".join(" ".join(f"{v:.7e}" for v in feature) for feature in scaled.T)
    np.testing.assert_array_equal(datasets.parse_fi2010(io.BytesIO(text.encode())), book)


def test_fi2010_archive_is_verified(tmp_path):
    bad = tmp_path / "data.zip"
    bad.write_bytes(b"not the dataset")
    with pytest.raises(ValueError, match="SHA-256"):
        datasets.fetch_fi2010(tmp_path / "out.npz", archive=bad)
