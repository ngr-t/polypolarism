"""1.x twin of ``invalid/temporal_reductions_wrong::sum_on_datetime_grouped``.

On polars 1.x (and 2.0/2.1) grouped ``sum`` on Datetime never raises: it
silently yields an all-null column of the receiver dtype (probed 1.41.2,
1.44.2, 2.1.0; issue #91). The non-nullable declared output catches it at
validation time, and the analyzer adds the pplw-all-null-aggregation advisory.
polars 2.2.0 raises instead.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class Sessions(pa.DataFrameModel):
    device: str
    started_at: pl.Datetime("ms", time_zone="UTC")


class SumOut(pa.DataFrameModel):
    device: str
    total: pl.Datetime("ms", time_zone="UTC")


def sum_on_datetime_grouped(df: DataFrame[Sessions]) -> DataFrame[SumOut]:
    # ERROR: all-null at runtime; the declared non-nullable output fails.
    return df.group_by("device").agg(pl.col("started_at").sum().alias("total"))
