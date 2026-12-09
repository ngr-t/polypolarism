"""Invalid (polars 2.x): ``std`` / ``rolling_std`` on Duration were removed.

Probed (polars 2.1.0): both raise InvalidOperationError ("`std` operation
not supported for dtype `duration[ns]`"). polars 1.x accepted them — see
``tests/fixtures/polars1/valid/temporal_duration_std.py``.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class Sessions(pa.DataFrameModel):
    device: str
    duration: pl.Duration("ns")


def agg_std(df: DataFrame[Sessions]):
    return df.group_by("device").agg(pl.col("duration").std().alias("spread"))


def select_std(df: DataFrame[Sessions]):
    return df.select(pl.col("duration").std())


def rolling_std(df: DataFrame[Sessions]):
    return df.select(pl.col("duration").rolling_std(2))
