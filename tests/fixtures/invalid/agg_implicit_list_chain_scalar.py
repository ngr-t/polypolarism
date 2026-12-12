"""Invalid: a non-aggregating chain in ``agg`` is a List, not a scalar (issue #168).

Each function declares the ELEMENT dtype for a non-reducing chain; at
runtime the column is ``List(...)`` and pandera raises SchemaError.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class Src(pa.DataFrameModel):
    g: int
    x: int
    s: str


class GI(pa.DataFrameModel):
    g: int
    x: int


class GS(pa.DataFrameModel):
    g: int
    x: str


@pa.check_types
def elementwise_scalar(df: DataFrame[Src]) -> DataFrame[GI]:
    return df.group_by("g").agg(x=pl.col("x") + 1)


@pa.check_types
def abs_scalar(df: DataFrame[Src]) -> DataFrame[GI]:
    return df.group_by("g").agg(pl.col("x").abs())


@pa.check_types
def str_scalar(df: DataFrame[Src]) -> DataFrame[GS]:
    return df.group_by("g").agg(x=pl.col("s").str.to_uppercase())


@pa.check_types
def over_scalar(df: DataFrame[Src]) -> DataFrame[GI]:
    return df.group_by("g").agg(x=pl.col("x").sum().over("s"))
