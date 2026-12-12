"""Invalid: ``quantile([...])`` is a List, and raises inside ``agg`` (issue #170).

Declaring a scalar float for a list quantile is a SchemaError at runtime;
in grouped context polars raises SchemaError ("expected expression of
dtype 'numeric' for quantile, got 'list[f64]'") on 1.41.2 and 2.2.0,
eager and lazy.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class Src(pa.DataFrameModel):
    g: int
    x: int


class F(pa.DataFrameModel):
    x: float = pa.Field(nullable=True)


class GLF(pa.DataFrameModel):
    g: int
    x: pl.List(pl.Float64) = pa.Field(nullable=True)


@pa.check_types
def quantile_list_scalar(df: DataFrame[Src]) -> DataFrame[F]:
    return df.select(pl.col("x").quantile([0.25, 0.75]))


@pa.check_types
def quantile_list_in_agg(df: DataFrame[Src]) -> DataFrame[GLF]:
    return df.group_by("g").agg(pl.col("x").quantile([0.5]))


@pa.check_types
def quantile_list_in_agg_kwarg(df: DataFrame[Src]) -> DataFrame[GLF]:
    return df.group_by("g").agg(x=pl.col("x").quantile([0.5]).alias("y"))
