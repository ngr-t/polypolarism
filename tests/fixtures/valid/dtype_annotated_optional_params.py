"""Valid (pandera >= 0.36): ``Annotated`` metadata may omit defaulted parameters.

pandera >= 0.36 (unionai-oss/pandera#2625) only requires the dtype
constructor's required parameters: ``Annotated[pl.Datetime, "ms"]`` is
``Datetime[ms]`` (time zone None), ``Annotated[pl.Decimal, 10]`` is
``Decimal(10, 0)``, and on polars 2.x ``Annotated[pl.Array, pl.Int64, 2]`` is
``Array(Int64, 2)`` (probed: pandera 0.36.0 / polars 2.1.0). Older pandera
rejects every one of these — see
``tests/fixtures/polars1_pandera_pre036/invalid/dtype_annotated_arity.py``.
"""

from __future__ import annotations

import typing

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class Src(pa.DataFrameModel):
    a: int

    class Config:
        strict = True


class Shortened(pa.DataFrameModel):
    t: typing.Annotated[pl.Datetime, "ms"]
    d: typing.Annotated[pl.Decimal, 10]
    v: typing.Annotated[pl.Array, pl.Int64(), 2]

    class Config:
        strict = True


def shortened_forms(df: DataFrame[Src]) -> DataFrame[Shortened]:
    return df.select(
        t=pl.col("a").cast(pl.Datetime("ms")),
        d=pl.col("a").cast(pl.Decimal(10, 0)),
        v=pl.concat_list(pl.col("a"), pl.col("a")).cast(pl.Array(pl.Int64, 2)),
    )
