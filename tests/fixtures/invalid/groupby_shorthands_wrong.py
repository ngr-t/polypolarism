"""Invalid: ``group_by(...).<agg>()`` shorthands are checked like ``agg`` (issue #169).

``sum`` over a String column raises InvalidOperationError (probed, polars
1.41.2 and 2.2.0); ``mean`` widens Int64 to Float64; ``all`` yields lists;
a ``quantile`` list raises SchemaError in grouped context.
"""

import pandera.polars as pa
from pandera.typing.polars import DataFrame


class Src(pa.DataFrameModel):
    g: int
    x: int
    s: str


class GI(pa.DataFrameModel):
    g: int
    x: int


@pa.check_types
def gb_sum_string(df: DataFrame[Src]) -> DataFrame[GI]:
    return df.group_by("g").sum()


@pa.check_types
def gb_mean_declared_int(df: DataFrame[Src]) -> DataFrame[GI]:
    return df.select("g", "x").group_by("g").mean()


@pa.check_types
def gb_all_declared_scalar(df: DataFrame[Src]) -> DataFrame[GI]:
    return df.select("g", "x").group_by("g").all()


@pa.check_types
def gb_quantile_list(df: DataFrame[Src]) -> DataFrame[GI]:
    return df.select("g", "x").group_by("g").quantile([0.5])
