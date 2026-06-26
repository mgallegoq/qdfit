import polars as pl
import pathlib

def read_price_data(path: pathlib.Path) -> pl.DataFrame:
    """
    Read clean price data from a Parquet file produced by qdlake.
    """
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    if path.suffix.lower() != ".parquet":
        raise ValueError("Unsupported file format. Expected a .parquet file.")

    return pl.read_parquet(path)

def infer_price_column(df: pl.DataFrame,preferred: str | None = "adj_close",) -> str:
    """
    Infer the price column used to compute returns.

    Priority:
    1. requested preferred column, if provided and present;
    2. adj_close;
    3. close;
    4. price.

    Raises
    ------
    ValueError
        If no valid price column is found.
    """
    candidates: list[str] = []

    if preferred is not None:
        candidates.append(preferred)

    candidates.extend(["adj_close", "close", "price"])

    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError(
        "Could not infer price column. Expected one of: "
        "'adj_close', 'close', or 'price'."
    )

def compute_log_returns(
    df: pl.DataFrame,
    date_col: str = "date",
    price_col: str | None = None,
    return_col: str = "log_return",
) -> pl.DataFrame:
    """
    Compute one-period log returns from a price series.
    """
    if date_col not in df.columns:
        raise ValueError(f"Missing date column: {date_col}")

    if price_col is None:
        price_col = infer_price_column(df)

    if price_col not in df.columns:
        raise ValueError(f"Missing price column: {price_col}")

    return (
        df.sort(date_col)
        .select(
            [
                pl.col(date_col),
                (
                    pl.col(price_col).log()
                    - pl.col(price_col).log().shift(1)
                ).alias(return_col),
            ]
        )
        .drop_nulls(return_col)
        .filter(pl.col(return_col).is_finite())
    )

if __name__ == "__main__":
    import numpy as np
    from datetime import date, timedelta
    
    def test_compute_log_returns_raises_if_date_column_missing() -> None:
        df = pl.DataFrame(
            {
                "adj_close": [100.0, 101.0],
            }
        )

        compute_log_returns(df)

    test_compute_log_returns_raises_if_date_column_missing()