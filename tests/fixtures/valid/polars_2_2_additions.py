"""Expression surface added or changed in polars 2.2.0 (probed 2.2.0).

- ``str.find`` (always Nullable — null on no match) and ``str.find_many``
  exist on every supported version; 2.2.0 changed their offsets from bytes
  to characters, not their dtype.
- ``bin.find`` / ``bin.find_many`` and ``str.from_code_point`` (integer
  receiver -> String) are new in 2.2.0.
- ``quantile`` on Boolean returns Float64 in every context since 2.2.0.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class Events(pa.DataFrameModel):
    g: str
    s: str
    b: pl.Binary
    cp: pl.UInt32
    flag: bool


class Searched(pa.DataFrameModel):
    pos: pl.UInt32 = pa.Field(nullable=True)
    all_pos: pl.List(pl.UInt32)


def str_find(df: DataFrame[Events]) -> DataFrame[Searched]:
    return df.select(
        pos=pl.col("s").str.find("a"),
        all_pos=pl.col("s").str.find_many(["a", "b"]),
    )


def bin_find(df: DataFrame[Events]) -> DataFrame[Searched]:
    return df.select(
        pos=pl.col("b").bin.find(b"a"),
        all_pos=pl.col("b").bin.find_many([b"a"]),
    )


class Chars(pa.DataFrameModel):
    ch: str


def code_points(df: DataFrame[Events]) -> DataFrame[Chars]:
    return df.select(ch=pl.col("cp").str.from_code_point())


class FlagQuantile(pa.DataFrameModel):
    g: str
    q: float


def boolean_quantile(df: DataFrame[Events]) -> DataFrame[FlagQuantile]:
    return df.group_by("g").agg(q=pl.col("flag").quantile(0.5))
