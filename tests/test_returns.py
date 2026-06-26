from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from qdfit.returns import (
    compute_log_returns,
    infer_price_column,
    read_price_data,
)


def test_infer_price_column_prefers_requested_column() -> None:
    df = pl.DataFrame(
        {
            "date": [date(2024, 1, 1)],
            "adj_close": [100.0],
            "close": [99.0],
        }
    )

    assert infer_price_column(df, preferred="close") == "close"


def test_infer_price_column_uses_adj_close_by_default() -> None:
    df = pl.DataFrame(
        {
            "date": [date(2024, 1, 1)],
            "adj_close": [100.0],
            "close": [99.0],
        }
    )

    assert infer_price_column(df) == "adj_close"


def test_infer_price_column_falls_back_to_close() -> None:
    df = pl.DataFrame(
        {
            "date": [date(2024, 1, 1)],
            "close": [100.0],
        }
    )

    assert infer_price_column(df) == "close"


def test_infer_price_column_raises_if_no_valid_column() -> None:
    df = pl.DataFrame(
        {
            "date": [date(2024, 1, 1)],
            "volume": [1000],
        }
    )

    with pytest.raises(ValueError, match="price column"):
        infer_price_column(df)


def test_compute_log_returns_sorts_by_date_and_drops_first_row() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 3),
                date(2024, 1, 1),
                date(2024, 1, 2),
            ],
            "adj_close": [121.0, 100.0, 110.0],
        }
    )

    out = compute_log_returns(df)

    assert out.height == 2
    assert out["date"].to_list() == [
        date(2024, 1, 2),
        date(2024, 1, 3),
    ]

    expected = np.array(
        [
            np.log(110.0 / 100.0),
            np.log(121.0 / 110.0),
        ]
    )

    actual = out["log_return"].to_numpy()

    np.testing.assert_allclose(actual, expected)


def test_compute_log_returns_accepts_custom_price_column() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2024, 1, 1),
                date(2024, 1, 2),
                date(2024, 1, 3),
            ],
            "close": [100.0, 105.0, 103.0],
        }
    )

    out = compute_log_returns(df, price_col="close")

    assert "log_return" in out.columns
    assert out.height == 2


def test_compute_log_returns_raises_if_date_column_missing() -> None:
    df = pl.DataFrame(
        {
            "adj_close": [100.0, 101.0],
        }
    )

    with pytest.raises(ValueError, match="date"):
        compute_log_returns(df)


def test_read_price_data_reads_parquet(tmp_path: Path) -> None:
    path = tmp_path / "prices.parquet"

    df = pl.DataFrame(
        {
            "date": [date(2024, 1, 1), date(2024, 1, 2)],
            "adj_close": [100.0, 101.0],
        }
    )

    df.write_parquet(path)

    out = read_price_data(path)

    assert out.shape == df.shape
    assert out.columns == df.columns


def test_read_price_data_raises_for_non_parquet_file(tmp_path: Path) -> None:
    path = tmp_path / "prices.csv"
    path.write_text("date,adj_close\n2024-01-01,100.0\n")

    with pytest.raises(ValueError, match="parquet"):
        read_price_data(path)


def test_read_price_data_raises_for_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "missing.parquet"

    with pytest.raises(FileNotFoundError):
        read_price_data(path)


def test_read_price_data_raises_for_unsupported_extension(tmp_path: Path) -> None:
    path = tmp_path / "prices.txt"
    path.write_text("dummy")

    with pytest.raises(ValueError, match="Unsupported"):
        read_price_data(path)