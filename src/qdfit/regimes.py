from __future__ import annotations

import numpy as np
import polars as pl


def _regime_labels(n_regimes: int) -> list[str]:
    """
    Generate human-readable labels for volatility regimes.
    """
    if n_regimes < 2:
        raise ValueError("n_regimes must be >= 2")

    if n_regimes == 2:
        return ["low_vol", "high_vol"]

    if n_regimes == 3:
        return ["low_vol", "mid_vol", "high_vol"]

    return [f"regime_{i}" for i in range(n_regimes)]


def add_volatility_regimes(
    df: pl.DataFrame,
    return_col: str = "log_return",
    window: int = 20,
    n_regimes: int = 3,
) -> pl.DataFrame:
    """
    Add volatility regimes using rolling-volatility quantiles.
    """
    if return_col not in df.columns:
        raise ValueError(f"Missing return column: {return_col}")

    if window < 2:
        raise ValueError("window must be >= 2")

    if n_regimes < 2:
        raise ValueError("n_regimes must be >= 2")

    out = (
        df.with_columns(
            pl.col(return_col)
            .cast(pl.Float64)
            .rolling_std(window_size=window)
            .alias("rolling_vol")
        )
        .drop_nulls("rolling_vol")
        .filter(pl.col("rolling_vol").is_finite())
    )

    if out.height == 0:
        raise ValueError(
            "No rows left after rolling volatility calculation. "
            "Try using a smaller window."
        )

    rolling_vol = out["rolling_vol"].to_numpy()

    quantile_levels = np.linspace(0.0, 1.0, n_regimes + 1)[1:-1]
    quantile_edges = np.quantile(rolling_vol, quantile_levels)

    regime_ids = np.digitize(
        rolling_vol,
        quantile_edges,
        right=True,
    )

    regime_ids = np.clip(regime_ids, 0, n_regimes - 1)

    labels = _regime_labels(n_regimes)
    regime_names = [labels[int(regime_id)] for regime_id in regime_ids]

    return out.with_columns(
        [
            pl.Series("regime_id", regime_ids),
            pl.Series("regime_name", regime_names),
        ]
    )