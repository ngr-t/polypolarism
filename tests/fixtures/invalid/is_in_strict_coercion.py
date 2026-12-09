"""Invalid (polars 2.x): ``is_in`` no longer coerces across numeric kinds.

Probed (polars 2.1.0): an integer column against a float collection (and
vice versa) and a naive Datetime against a tz-aware one raise
InvalidOperationError. polars 1.x coerced them — see
``tests/fixtures/polars1/valid/is_in_numeric_coercion.py``.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class In(pa.DataFrameModel):
    i: pl.Int64
    f: pl.Float64
    naive: pl.Datetime("us")
    utc: pl.Datetime("us", time_zone="UTC")


def int_in_floats(df: DataFrame[In]):
    return df.select(pl.col("i").is_in([1.0, 2.0]))


def float_in_ints(df: DataFrame[In]):
    return df.select(pl.col("f").is_in([1, 2]))


def naive_in_aware(df: DataFrame[In]):
    return df.select(pl.col("naive").is_in(pl.col("utc")))
