"""Valid (polars 2.x): Struct arithmetic resolves each field's supertype.

Probed (polars 2.1.0): ``struct + 1.5`` widens an Int64 field to Float64 but
keeps a Float32 field Float32 (the literal adapts, as for a plain column).
polars 1.x picked one dtype for the whole struct; a non-numeric field now
raises — see ``invalid/struct_arith_non_numeric_field.py``.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class In(pa.DataFrameModel):
    st: pl.Struct({"i": pl.Int64, "f": pl.Float32})


class Out(pa.DataFrameModel):
    st: pl.Struct({"i": pl.Float64, "f": pl.Float32})

    class Config:
        strict = True


def shift_fields(df: DataFrame[In]) -> DataFrame[Out]:
    return df.select(pl.col("st") + 1.5)
