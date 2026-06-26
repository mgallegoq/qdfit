from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from qdfit.regimes import add_volatility_regimes


def make_return_frame(n: int = 120) -> pl.DataFrame:
    rng = np.random.default_rng(123)

    low_vol = rng.normal(0.0, 0.002, n // 3)
    mid_vol = rng.normal(0.0, 0.008, n // 3)
    high_vol = rng.normal(0.0, 0.025, n - 2 * (n // 3))

    returns = np.concatenate([low_vol, mid_vol, high_vol])

    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(n)]

    return pl.DataFrame(
        {
            "date": dates,
            "log_return": returns,
        }
    )


def test_add_volatility_regimes_adds_required_columns() -> None:
    df = make_return_frame()

    out = add_volatility_regimes(
        df,
        return_col="log_return",
        window=5,
        n_regimes=3,
    )

    assert "rolling_vol" in out.columns
    assert "regime_id" in out.columns
    assert "regime_name" in out.columns

    assert out.height < df.height
    assert out.height > 0


def test_add_volatility_regimes_produces_valid_regime_ids() -> None:
    df = make_return_frame()

    out = add_volatility_regimes(
        df,
        return_col="log_return",
        window=5,
        n_regimes=3,
    )

    regime_ids = out["regime_id"].to_numpy()

    assert regime_ids.min() >= 0
    assert regime_ids.max() <= 2


def test_add_volatility_regimes_produces_non_null_regime_names() -> None:
    df = make_return_frame()

    out = add_volatility_regimes(
        df,
        return_col="log_return",
        window=5,
        n_regimes=3,
    )

    assert out["regime_name"].null_count() == 0
    assert out["regime_name"].n_unique() >= 2


def test_add_volatility_regimes_supports_two_regimes() -> None:
    df = make_return_frame()

    out = add_volatility_regimes(
        df,
        return_col="log_return",
        window=5,
        n_regimes=2,
    )

    assert out["regime_id"].min() >= 0
    assert out["regime_id"].max() <= 1
    assert out["regime_name"].n_unique() == 2


def test_add_volatility_regimes_supports_four_regimes() -> None:
    df = make_return_frame(n=160)

    out = add_volatility_regimes(
        df,
        return_col="log_return",
        window=5,
        n_regimes=4,
    )

    assert out["regime_id"].min() >= 0
    assert out["regime_id"].max() <= 3
    assert out["regime_name"].n_unique() >= 3


def test_add_volatility_regimes_rolling_vol_is_finite() -> None:
    df = make_return_frame()

    out = add_volatility_regimes(
        df,
        return_col="log_return",
        window=5,
        n_regimes=3,
    )

    rolling_vol = out["rolling_vol"].to_numpy()

    assert np.all(np.isfinite(rolling_vol))
    assert np.all(rolling_vol >= 0.0)


def test_add_volatility_regimes_raises_for_missing_return_column() -> None:
    df = pl.DataFrame(
        {
            "date": [date(2024, 1, 1)],
            "close": [100.0],
        }
    )

    with pytest.raises(ValueError, match="log_return"):
        add_volatility_regimes(df)


def test_add_volatility_regimes_raises_for_invalid_window() -> None:
    df = make_return_frame()

    with pytest.raises(ValueError, match="window"):
        add_volatility_regimes(df, window=1)


def test_add_volatility_regimes_raises_for_invalid_number_of_regimes() -> None:
    df = make_return_frame()

    with pytest.raises(ValueError, match="n_regimes"):
        add_volatility_regimes(df, n_regimes=1)


def test_add_volatility_regimes_raises_if_window_too_large() -> None:
    df = make_return_frame(n=5)

    with pytest.raises(ValueError):
        add_volatility_regimes(df, window=20, n_regimes=3)