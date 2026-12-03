"""Invalid (polars 2.x + pandera >= 0.36): ``Annotated`` metadata arity (issue #69).

pandera maps ``Annotated[pl.<Dtype>, ...]`` metadata onto the dtype class's
``__init__`` parameters. pandera >= 0.36 (unionai-oss/pandera#2625) accepts
any count from the required parameters up to all of them; anything else is a
deferred TypeError the first time the schema is used. polars 2.0 dropped
``pl.Array``'s ``width`` and ``pl.Categorical``'s ``ordering`` parameters, so
the old full-arity forms are now too long. Probed on polars 2.1.0 / pandera
0.36.0. The polars 1.x + pandera < 0.36 rules live in
``tests/fixtures/polars1_pandera_pre036/invalid/dtype_annotated_arity.py``;
the forms that are legal now are in ``valid/dtype_annotated_optional_params.py``.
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


class ArrWithWidth(pa.DataFrameModel):
    # The polars 1.x full form: ``width`` no longer exists on polars 2.x.
    v: typing.Annotated[pl.Array, pl.Int64(), 2, None]

    class Config:
        strict = True


def array_with_width(df: DataFrame[Src]) -> DataFrame[ArrWithWidth]:
    return df.select(v=pl.concat_list(pl.col("a"), pl.col("a")).cast(pl.Array(pl.Int64, 2)))


class ArrNoShape(pa.DataFrameModel):
    # ``pl.Array`` cannot be built without a shape on any version.
    v: typing.Annotated[pl.Array, pl.Int64()]

    class Config:
        strict = True


def array_missing_shape(df: DataFrame[Src]) -> DataFrame[ArrNoShape]:
    return df.select(v=pl.concat_list(pl.col("a"), pl.col("a")).cast(pl.Array(pl.Int64, 2)))


class ListExtraMeta(pa.DataFrameModel):
    xs: typing.Annotated[pl.List, pl.Int64(), 3]  # List takes only inner

    class Config:
        strict = True


def list_extra_metadata(df: DataFrame[Src]) -> DataFrame[ListExtraMeta]:
    return df.select(xs=pl.concat_list(pl.col("a")))


class ScalarWithMeta(pa.DataFrameModel):
    a: typing.Annotated[pl.Int64, 5]  # pl.Int64 takes no arguments

    class Config:
        strict = True


def scalar_with_metadata(df: DataFrame[Src]) -> DataFrame[ScalarWithMeta]:
    return df.select("a")
