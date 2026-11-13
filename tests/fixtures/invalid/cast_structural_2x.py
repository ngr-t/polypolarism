"""Invalid (polars 2.x): casts that became structural errors.

Probed (polars 2.1.0): each cast raises with ``strict=False`` too —
numeric -> Categorical, Categorical -> integer, a flat scalar -> List and
String -> Date (use ``str.to_date``). polars 1.x accepted them — see
``tests/fixtures/polars1/valid/cast_structural_2x.py``.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class In(pa.DataFrameModel):
    i: pl.Int64
    s: str
    c: pl.Categorical


def int_to_categorical(df: DataFrame[In]):
    return df.select(pl.col("i").cast(pl.Categorical, strict=False))


def categorical_to_int(df: DataFrame[In]):
    return df.select(pl.col("c").cast(pl.UInt32, strict=False))


def scalar_to_list(df: DataFrame[In]):
    return df.select(pl.col("i").cast(pl.List(pl.Int64), strict=False))


def string_to_date(df: DataFrame[In]):
    return df.select(pl.col("s").cast(pl.Date, strict=False))
