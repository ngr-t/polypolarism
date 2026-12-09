"""Invalid (polars 2.x): Struct arithmetic rejects non-numeric fields.

Probed (polars 2.1.0): ``struct + 1`` raises InvalidOperationError ("cannot +
a struct with non-numeric field") when any field is non-numeric. polars 1.x
let the String field through — see
``tests/fixtures/polars1/valid/struct_arith_non_numeric_field.py``.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class In(pa.DataFrameModel):
    ss: pl.Struct({"i": pl.Int64, "s": pl.Utf8})


def bump(df: DataFrame[In]):
    return df.select(pl.col("ss") + 1)
