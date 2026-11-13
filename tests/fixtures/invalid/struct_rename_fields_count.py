"""Invalid (polars 2.x): struct.rename_fields needs exactly one name per field.

Probed (polars 2.1.0): a name count different from the struct's field count
raises SchemaError ("struct.rename_fields() argument has a different number
of fields than the struct it operates on"). polars 1.x truncated instead —
see ``tests/fixtures/polars1/valid/struct_rename_fields_truncate.py``.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class SX(pa.DataFrameModel):
    s: pl.Struct({"x": pl.Int64, "y": pl.Int64})

    class Config:
        coerce = True


class POnly(pa.DataFrameModel):
    p: int

    class Config:
        strict = True
        coerce = True


@pa.check_types
def fewer_names(df: DataFrame[SX]) -> DataFrame[POnly]:
    return df.select(pl.col("s").struct.rename_fields(["p"])).unnest("s")
