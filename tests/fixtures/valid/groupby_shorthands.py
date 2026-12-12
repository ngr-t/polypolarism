"""Valid: ``group_by(...).<agg>()`` shorthands (issue #169).

Each shorthand is ``agg(pl.all().<agg>())`` over the non-key columns, keys
first (probed, polars 1.41.2 and 2.2.0, eager and lazy). ``len`` yields a
single UInt32 column (``name=`` renames it), ``all`` collects lists, and
``head`` / ``tail`` keep every column's dtype.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame, LazyFrame


class Src(pa.DataFrameModel):
    x: int
    g: int
    f: float


class GI(pa.DataFrameModel):
    g: int
    x: int
    f: float

    class Config:
        strict = True


class GF(pa.DataFrameModel):
    g: int
    x: float
    f: float

    class Config:
        strict = True


class GU(pa.DataFrameModel):
    g: int
    x: pl.UInt32
    f: pl.UInt32

    class Config:
        strict = True


class GLen(pa.DataFrameModel):
    g: int
    len: pl.UInt32

    class Config:
        strict = True


class GN(pa.DataFrameModel):
    g: int
    n: pl.UInt32


class GList(pa.DataFrameModel):
    g: int
    x: pl.List(pl.Int64) = pa.Field()
    f: pl.List(pl.Float64) = pa.Field()

    class Config:
        strict = True


@pa.check_types
def gb_sum(df: DataFrame[Src]) -> DataFrame[GI]:
    return df.group_by("g").sum()


@pa.check_types
def gb_max(df: DataFrame[Src]) -> DataFrame[GI]:
    return df.group_by("g").max()


@pa.check_types
def gb_min(df: DataFrame[Src]) -> DataFrame[GI]:
    return df.group_by("g").min()


@pa.check_types
def gb_first(df: DataFrame[Src]) -> DataFrame[GI]:
    return df.group_by("g").first()


@pa.check_types
def gb_last(df: DataFrame[Src]) -> DataFrame[GI]:
    return df.group_by(["g"]).last()


@pa.check_types
def gb_mean(df: DataFrame[Src]) -> DataFrame[GF]:
    return df.group_by("g").mean()


@pa.check_types
def gb_median(df: DataFrame[Src]) -> DataFrame[GF]:
    return df.group_by("g").median()


@pa.check_types
def gb_quantile(df: DataFrame[Src]) -> DataFrame[GF]:
    return df.group_by("g").quantile(0.5)


@pa.check_types
def gb_n_unique(df: DataFrame[Src]) -> DataFrame[GU]:
    return df.group_by("g").n_unique()


@pa.check_types
def gb_len(df: DataFrame[Src]) -> DataFrame[GLen]:
    return df.group_by("g").len()


@pa.check_types
def gb_len_named(df: DataFrame[Src]) -> DataFrame[GN]:
    return df.group_by("g").len(name="n")


@pa.check_types
def gb_all(df: DataFrame[Src]) -> DataFrame[GList]:
    return df.group_by("g").all()


@pa.check_types
def gb_head(df: DataFrame[Src]) -> DataFrame[GI]:
    return df.group_by("g").head(2)


@pa.check_types
def gb_tail_col_key(df: DataFrame[Src]) -> DataFrame[GI]:
    return df.group_by(pl.col("g")).tail(1)


@pa.check_types
def gb_sum_lazy(df: DataFrame[Src]) -> DataFrame[GI]:
    return df.lazy().group_by("g").sum().collect()


@pa.check_types
def gb_sum_lazy_return(lf: LazyFrame[Src]) -> LazyFrame[GI]:
    return lf.group_by("g").sum()
