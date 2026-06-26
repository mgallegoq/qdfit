from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl

from qdfit.pipeline import (
    fit_regime_distributions,
    run_distribution_fit_pipeline,
)


def make_price_frame(n: int = 200) -> pl.DataFrame:
    rng = np.random.default_rng(123)

    low_vol = rng.normal(0.0002, 0.002, n // 2)
    high_vol = rng.normal(-0.0001, 0.02, n - n // 2)

    returns = np.concatenate([low_vol, high_vol])

    prices = 100.0 * np.exp(np.cumsum(returns))
    dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(n)]

    return pl.DataFrame(
        {
            "date": dates,
            "adj_close": prices,
        }
    )


def test_fit_regime_distributions_returns_expected_columns() -> None:
    rng = np.random.default_rng(123)

    df = pl.DataFrame(
        {
            "date": [date(2024, 1, 1) + timedelta(days=i) for i in range(100)],
            "log_return": rng.normal(0.0, 0.01, size=100),
            "regime_id": [0] * 50 + [1] * 50,
            "regime_name": ["low_vol"] * 50 + ["high_vol"] * 50,
        }
    )

    fits = fit_regime_distributions(
        df,
        symbol="SPY",
        candidates=["normal", "laplace"],
        criterion="bic",
    )

    expected_columns = {
        "symbol",
        "regime_name",
        "distribution",
        "params_json",
        "n",
        "loglik",
        "aic",
        "bic",
        "ks_stat",
        "ks_pvalue",
        "criterion",
        "is_best",
    }

    assert expected_columns.issubset(set(fits.columns))
    assert fits.height == 4


def test_fit_regime_distributions_marks_one_best_per_regime() -> None:
    rng = np.random.default_rng(123)

    df = pl.DataFrame(
        {
            "date": [date(2024, 1, 1) + timedelta(days=i) for i in range(100)],
            "log_return": rng.normal(0.0, 0.01, size=100),
            "regime_id": [0] * 50 + [1] * 50,
            "regime_name": ["low_vol"] * 50 + ["high_vol"] * 50,
        }
    )

    fits = fit_regime_distributions(
        df,
        symbol="SPY",
        candidates=["normal", "laplace"],
        criterion="bic",
    )

    best_counts = (
        fits.filter(pl.col("is_best") == True)
        .group_by("regime_name")
        .len()
        .sort("regime_name")
    )

    assert best_counts["len"].to_list() == [1, 1]


def test_run_distribution_fit_pipeline_writes_output_files(tmp_path: Path) -> None:
    input_path = tmp_path / "SPY.parquet"
    output_dir = tmp_path / "calibration"

    prices = make_price_frame()
    prices.write_parquet(input_path)

    regimes_path, fits_path = run_distribution_fit_pipeline(
        input_path=input_path,
        output_dir=output_dir,
        symbol="SPY",
        price_col="adj_close",
        regime_window=10,
        n_regimes=2,
        criterion="bic",
        candidates=["normal", "laplace"],
    )

    assert regimes_path.exists()
    assert fits_path.exists()

    regimes = pl.read_parquet(regimes_path)
    fits = pl.read_parquet(fits_path)

    assert regimes.height > 0
    assert fits.height == 4

    assert "log_return" in regimes.columns
    assert "rolling_vol" in regimes.columns
    assert "regime_id" in regimes.columns
    assert "regime_name" in regimes.columns

    assert "distribution" in fits.columns
    assert "params_json" in fits.columns
    assert "is_best" in fits.columns


def test_run_distribution_fit_pipeline_uses_input_stem_as_symbol_if_missing(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "spy.parquet"
    output_dir = tmp_path / "calibration"

    prices = make_price_frame()
    prices.write_parquet(input_path)

    _, fits_path = run_distribution_fit_pipeline(
        input_path=input_path,
        output_dir=output_dir,
        symbol=None,
        price_col="adj_close",
        regime_window=10,
        n_regimes=2,
        criterion="bic",
        candidates=["normal", "laplace"],
    )

    fits = pl.read_parquet(fits_path)

    assert fits["symbol"].unique().to_list() == ["SPY"]


def test_run_distribution_fit_pipeline_creates_symbol_directory(
    tmp_path: Path,
) -> None:
    input_path = tmp_path / "SPY.parquet"
    output_dir = tmp_path / "calibration"

    prices = make_price_frame()
    prices.write_parquet(input_path)

    run_distribution_fit_pipeline(
        input_path=input_path,
        output_dir=output_dir,
        symbol="SPY",
        price_col="adj_close",
        regime_window=10,
        n_regimes=2,
        criterion="bic",
        candidates=["normal", "laplace"],
    )

    assert (output_dir / "SPY").exists()
    assert (output_dir / "SPY" / "returns_with_regimes.parquet").exists()
    assert (output_dir / "SPY" / "regime_distribution_fits.parquet").exists()