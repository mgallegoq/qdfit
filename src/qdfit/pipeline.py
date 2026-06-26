from __future__ import annotations

from pathlib import Path

import polars as pl

from qdfit.distributions import (
    fit_candidate_distributions,
    select_best_distribution,
)
from qdfit.regimes import add_volatility_regimes
from qdfit.returns import compute_log_returns, read_price_data


def fit_regime_distributions(
    df: pl.DataFrame,
    symbol: str,
    return_col: str = "log_return",
    criterion: str = "bic",
    candidates: list[str] | None = None,
) -> pl.DataFrame:
    """
    Fit candidate return distributions separately for each regime.

    The input DataFrame must already contain returns and regime labels.

    Parameters
    ----------
    df:
        DataFrame containing returns and regime labels.

    symbol:
        Asset symbol, for example "SPY".

    return_col:
        Name of the return column.

    criterion:
        Model-selection criterion. Must be either "aic" or "bic".

    candidates:
        Optional list of candidate distribution names.

    Returns
    -------
    pl.DataFrame
        One row per regime and candidate distribution.
    """
    required_columns = {
        return_col,
        "regime_id",
        "regime_name",
    }

    missing_columns = required_columns.difference(df.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    if criterion not in {"aic", "bic"}:
        raise ValueError("criterion must be either 'aic' or 'bic'")

    records: list[dict[str, object]] = []

    regime_names = (
        df.select("regime_name")
        .unique()
        .sort("regime_name")
        .to_series()
        .to_list()
    )

    for regime_name in regime_names:
        regime_df = df.filter(pl.col("regime_name") == regime_name)
        returns = regime_df[return_col].to_numpy()

        fit_results = fit_candidate_distributions(
            returns,
            candidates=candidates,
        )

        best_result = select_best_distribution(
            fit_results,
            criterion=criterion,
        )

        for result in fit_results:
            record = result.to_record()

            record.update(
                {
                    "symbol": symbol,
                    "regime_name": regime_name,
                    "criterion": criterion,
                    "is_best": result.distribution == best_result.distribution,
                }
            )

            records.append(record)

    return pl.DataFrame(records)


def run_distribution_fit_pipeline(
    input_path: Path,
    output_dir: Path,
    symbol: str | None = None,
    date_col: str = "date",
    price_col: str | None = "adj_close",
    return_col: str = "log_return",
    regime_window: int = 21,
    n_regimes: int = 3,
    criterion: str = "bic",
    candidates: list[str] | None = None,
) -> tuple[Path, Path]:
    """
    Run the full regime-based distribution calibration pipeline.

    Steps
    -----
    1. Read clean price data from qdlake.
    2. Compute log returns.
    3. Assign volatility regimes.
    4. Fit candidate distributions inside each regime.
    5. Save regime-labeled returns.
    6. Save distribution-fit results.

    Returns
    -------
    tuple[Path, Path]
        Path to regime-labeled returns and path to distribution fits.
    """
    if symbol is None:
        symbol = input_path.stem.upper()

    prices = read_price_data(input_path)

    returns = compute_log_returns(
        prices,
        date_col=date_col,
        price_col=price_col,
        return_col=return_col,
    )

    regimes = add_volatility_regimes(
        returns,
        return_col=return_col,
        window=regime_window,
        n_regimes=n_regimes,
    )

    fits = fit_regime_distributions(
        regimes,
        symbol=symbol,
        return_col=return_col,
        criterion=criterion,
        candidates=candidates,
    )

    symbol_dir = output_dir / symbol
    symbol_dir.mkdir(parents=True, exist_ok=True)

    regimes_path = symbol_dir / "returns_with_regimes.parquet"
    fits_path = symbol_dir / "regime_distribution_fits.parquet"

    regimes.write_parquet(regimes_path)
    fits.write_parquet(fits_path)

    return regimes_path, fits_path