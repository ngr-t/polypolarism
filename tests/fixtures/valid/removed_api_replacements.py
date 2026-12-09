"""Valid: the polars 2.x replacements for ``invalid/removed_api.py``."""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class In(pa.DataFrameModel):
    a: pl.Int64
    color: pl.Categorical


def row_index(df: DataFrame[In]):
    return df.with_row_index()


def group_len(df: DataFrame[In]):
    return df.group_by("a").len()


def unique_categories(df: DataFrame[In]):
    return df.select(pl.col("color").unique())


def filter_expr(df: DataFrame[In]):
    return df.select(pl.col("a").filter(pl.col("a") > 1))


def nulls_equal(df: DataFrame[In]):
    return df.join(df, on="a", nulls_equal=True)


def full_join(df: DataFrame[In]):
    return df.join(df, on="a", how="full")


def rolling_min_samples(df: DataFrame[In]):
    return df.select(pl.col("a").rolling_mean(2, min_samples=1))
