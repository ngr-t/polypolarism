"""struct.rename_fields applies new names positionally (issue #48).

Probed (polars 1.41.2): ``rename_fields(["p", "q"])`` zips the new names
onto the existing fields in order. A name count different from the field
count truncates on polars 1.x (``tests/fixtures/polars1/valid/``) and raises
on polars 2.x (``tests/fixtures/invalid/struct_rename_fields_count.py``).
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class SX(pa.DataFrameModel):
    s: pl.Struct({"x": pl.Int64, "y": pl.Int64})

    class Config:
        coerce = True


class PQ(pa.DataFrameModel):
    p: int
    q: int

    class Config:
        strict = True
        coerce = True


@pa.check_types
def ok_struct_rename_fields(df: DataFrame[SX]) -> DataFrame[PQ]:
    return df.select(pl.col("s").struct.rename_fields(["p", "q"])).unnest("s")
