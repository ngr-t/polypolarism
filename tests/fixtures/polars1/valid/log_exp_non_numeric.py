"""Valid (polars 1.x): ``log`` / ``log1p`` / ``exp`` cast non-numeric columns.

Probed (polars 1.44.2): String / temporal receivers (and Categorical for
log1p / exp) are cast into Float64 non-strictly — String yields an all-null
column. polars 2.x raises instead — see
``tests/fixtures/invalid/log_exp_non_numeric.py``.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class In(pa.DataFrameModel):
    label: str
    day: pl.Date
    color: pl.Categorical


def log_string(df: DataFrame[In]):
    return df.select(pl.col("label").log())


def exp_date(df: DataFrame[In]):
    return df.select(pl.col("day").exp())


def log1p_categorical(df: DataFrame[In]):
    return df.select(pl.col("color").log1p())
