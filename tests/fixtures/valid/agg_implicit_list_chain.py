"""Valid: non-aggregating chains inside ``agg`` are list-aggregated (issue #168).

#27 covered a bare ``pl.col`` and #86 terminal UDFs. Any chain whose top
level does not reduce (elementwise arithmetic, ``abs``, ``str.*``
transforms, ``cast``, ``fill_null``, ``when/then`` over a column, a
``cum_sum``) collects each group's values into a ``List``
(probed, polars 1.41.2 and 2.2.0). Chains that DO reduce at the top level
(``sum().abs()``, ``cum_sum().last()``, ``str.join``, scalar-only
arithmetic) stay scalar.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class Src(pa.DataFrameModel):
    g: int
    x: int
    s: str


class Listed(pa.DataFrameModel):
    g: int
    plus: pl.List(pl.Int64) = pa.Field()
    absx: pl.List(pl.Int64) = pa.Field()
    upper: pl.List(pl.Utf8) = pa.Field()
    nchars: pl.List(pl.UInt32) = pa.Field()
    asf: pl.List(pl.Float64) = pa.Field()
    filled: pl.List(pl.Int64) = pa.Field()
    mixed: pl.List(pl.Int64) = pa.Field()
    cond: pl.List(pl.Int64) = pa.Field()
    eq: pl.List(pl.Boolean) = pa.Field()
    neg: pl.List(pl.Int64) = pa.Field()
    srt: pl.List(pl.Int64) = pa.Field()

    class Config:
        strict = True


@pa.check_types
def agg_non_reducing(df: DataFrame[Src]) -> DataFrame[Listed]:
    return df.group_by("g").agg(
        plus=pl.col("x") + 1,
        absx=pl.col("x").abs(),
        upper=pl.col("s").str.to_uppercase(),
        nchars=pl.col("s").str.len_chars(),
        asf=pl.col("x").cast(pl.Float64),
        filled=pl.col("x").fill_null(0),
        mixed=pl.col("x").first() + pl.col("x"),
        cond=pl.when(pl.col("x") > 1).then(pl.col("x")).otherwise(0),
        eq=pl.col("x") == 1,
        neg=-pl.col("x"),
        srt=pl.col("x").cum_sum(),
    )


class Scalars(pa.DataFrameModel):
    g: int
    sabs: int
    last: int
    joined: str
    lit_sum: int
    as_f: float
    cond: int

    class Config:
        strict = True


@pa.check_types
def agg_reducing(df: DataFrame[Src]) -> DataFrame[Scalars]:
    return df.group_by("g").agg(
        sabs=pl.col("x").sum().abs(),
        last=pl.col("x").cum_sum().last(),
        joined=pl.col("s").str.join(","),
        lit_sum=pl.lit(1) + pl.col("x").sum(),
        as_f=pl.col("x").sum().cast(pl.Float64),
        cond=pl.when(pl.col("x").sum() > 1).then(pl.col("x").sum()).otherwise(0),
    )
