"""Valid (polars 1.x): Decimal rounding keeps precision AND scale (issue #62).

Probed (polars 1.41.2): ``round(1)`` / ``floor()`` on ``Decimal(10, 2)`` stay
``Decimal(10, 2)``. polars 2.x widens the precision — see
``tests/fixtures/valid/decimal_rounding.py``.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class Ledger(pa.DataFrameModel):
    amount: pl.Decimal(10, 2)


class Rounded(pa.DataFrameModel):
    rounded: pl.Decimal(10, 2)
    floored: pl.Decimal(10, 2)

    class Config:
        strict = True


def decimal_rounding(df: DataFrame[Ledger]) -> DataFrame[Rounded]:
    return df.select(
        rounded=pl.col("amount").round(1),
        floored=pl.col("amount").floor(),
    )
