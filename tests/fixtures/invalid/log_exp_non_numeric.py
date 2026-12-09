"""Invalid (polars 2.x): ``log`` / ``log1p`` / ``exp`` on non-numeric columns.

Probed (polars 2.1.0): String, temporal, Categorical / Enum and Null
receivers raise InvalidOperationError. polars 1.x cast them into Float64
non-strictly — see ``tests/fixtures/polars1/valid/log_exp_non_numeric.py``.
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
