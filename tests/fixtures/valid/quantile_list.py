"""Valid: ``quantile([...])`` returns ``List(<quantile dtype>)`` (issue #170).

A list or tuple of quantiles — even a one-element one — yields a List of
the scalar quantile dtype in ``select`` / ``with_columns`` (probed, polars
1.41.2 and 2.2.0).
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class Src(pa.DataFrameModel):
    x: int
    f: float


class LF(pa.DataFrameModel):
    x: pl.List(pl.Float64) = pa.Field(nullable=True)
    f: pl.List(pl.Float64) = pa.Field(nullable=True)


class WithQ(pa.DataFrameModel):
    x: int
    f: float
    q: pl.List(pl.Float64) = pa.Field(nullable=True)


@pa.check_types
def quantile_list(df: DataFrame[Src]) -> DataFrame[LF]:
    return df.select(pl.col("x").quantile([0.25, 0.75]), pl.col("f").quantile((0.5,)))


@pa.check_types
def quantile_list_kwarg(df: DataFrame[Src]) -> DataFrame[WithQ]:
    return df.with_columns(q=pl.col("x").quantile(quantile=[0.5]))
