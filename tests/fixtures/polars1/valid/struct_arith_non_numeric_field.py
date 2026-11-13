"""Valid (polars 1.x): Struct arithmetic with a non-numeric field.

Probed (polars 1.44.2): ``struct + 1`` on a struct with a String field runs
(the field is stringified). polars 2.x raises — see
``tests/fixtures/invalid/struct_arith_non_numeric_field.py``.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class In(pa.DataFrameModel):
    ss: pl.Struct({"i": pl.Int64, "s": pl.Utf8})


def bump(df: DataFrame[In]):
    return df.select(pl.col("ss") + 1)
