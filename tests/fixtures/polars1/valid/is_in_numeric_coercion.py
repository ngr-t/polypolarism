"""Valid (polars 1.x): ``is_in`` coerces across numeric kinds and time zones.

Probed (polars 1.44.2): an integer column against a float collection (and
vice versa) and a naive Datetime against a tz-aware one are accepted. polars 2.x raises — see
``tests/fixtures/invalid/is_in_strict_coercion.py``.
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
