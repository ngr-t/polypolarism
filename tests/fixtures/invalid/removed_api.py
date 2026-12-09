"""Invalid (polars 2.x): methods and keyword arguments removed in polars 2.0.

Each call is a guaranteed ``AttributeRemovedError`` / ``ArgumentRemovedError``
on polars 2.x (probed on 2.1.0; all of them still work on 1.44.2, where they
were only deprecated — the polars 1.x profile stays silent). The replacements
live in ``valid/removed_api_replacements.py``.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class In(pa.DataFrameModel):
    a: pl.Int64
    color: pl.Categorical


def row_count(df: DataFrame[In]):
    return df.with_row_count()


def group_count(df: DataFrame[In]):
    return df.group_by("a").count()


def categories(df: DataFrame[In]):
    return df.select(pl.col("color").cat.get_categories())


def where_filter(df: DataFrame[In]):
    return df.select(pl.col("a").where(pl.col("a") > 1))


def join_nulls(df: DataFrame[In]):
    return df.join(df, on="a", join_nulls=True)


def outer_join(df: DataFrame[In]):
    return df.join(df, on="a", how="outer")


def rolling_min_periods(df: DataFrame[In]):
    return df.select(pl.col("a").rolling_mean(2, min_periods=1))
