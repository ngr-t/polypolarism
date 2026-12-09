"""Valid (polars 1.x): ``std`` on Duration preserves the unit (issue #85).

Probed (polars 1.41.2): std is null on singleton groups (ddof=1, issue #60),
so it must be declared nullable. polars 2.x removed std on Duration — see
``tests/fixtures/invalid/duration_std.py``.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class Sessions(pa.DataFrameModel):
    device: str
    started_at: pl.Datetime("ms", time_zone="UTC")
    seen_on: pl.Date
    wake_at: pl.Time
    duration: pl.Duration("ns")


class DurationStats(pa.DataFrameModel):
    device: str
    total: pl.Duration("ns")
    spread: pl.Duration("ns") = pa.Field(nullable=True)

    class Config:
        strict = True


def agg_duration_sum_std(df: DataFrame[Sessions]) -> DataFrame[DurationStats]:
    # Duration is the only temporal accepted by sum/std (probed 1.41.2);
    # both preserve the unit. std keeps the ddof=1 singleton-group null
    # (issue #60), hence the nullable declaration.
    return df.group_by("device").agg(
        pl.col("duration").sum().alias("total"),
        pl.col("duration").std().alias("spread"),
    )
