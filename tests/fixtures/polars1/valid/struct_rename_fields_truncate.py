"""Valid (polars 1.x): struct.rename_fields with fewer names truncates (issue #48).

Probed (polars 1.41.2): fewer names truncate the struct to the renamed
prefix without error. polars 2.x raises SchemaError instead — see
``tests/fixtures/invalid/struct_rename_fields_count.py``.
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
def ok_fewer_names_truncate(df: DataFrame[SX]) -> DataFrame[POnly]:
    # Probed: polars drops the un-named trailing fields without error.
    return df.select(pl.col("s").struct.rename_fields(["p"])).unnest("s")
