"""Valid (polars 2.x): Decimal rounding can carry into a new integer digit.

Probed (polars 2.1.0): ``round(n)`` with ``n`` below the scale and ``floor()``
/ ``ceil()`` with a non-zero scale widen the precision by one (capped at 38):
``Decimal(10, 2)`` -> ``Decimal(11, 2)``. ``round(n)`` at or above the scale
keeps the dtype. polars 1.x kept it always — see
``tests/fixtures/polars1/valid/decimal_rounding.py``.
"""

import pandera.polars as pa
import polars as pl
from pandera.typing.polars import DataFrame


class Ledger(pa.DataFrameModel):
    amount: pl.Decimal(10, 2)


class Rounded(pa.DataFrameModel):
    rounded: pl.Decimal(11, 2)
    floored: pl.Decimal(11, 2)
    kept: pl.Decimal(10, 2)

    class Config:
        strict = True


def decimal_rounding(df: DataFrame[Ledger]) -> DataFrame[Rounded]:
    return df.select(
        rounded=pl.col("amount").round(1),
        floored=pl.col("amount").floor(),
        kept=pl.col("amount").round(2),
    )
